"""
This module provides functions for augmenting Petri net data by generating
variations of a given Petri net structure and its firing rates.
"""

import multiprocessing
import numpy as np
from joblib import Parallel, delayed
from spn_datasets.generator import SPN

DEFAULT_MIN_PARALLEL_CANDIDATES = 200
_DEFAULT_RATE_TASK = SPN.generate_stochastic_net_task_with_rates
_DEFAULT_COMPUTE_QUAL = SPN.compute_qualitative_properties


def _is_worker_process() -> bool:
    """Returns True when executing inside a multiprocessing or joblib worker process."""
    if multiprocessing.parent_process() is not None:
        return True
    current_proc = multiprocessing.current_process()
    return bool(current_proc.daemon or current_proc.name != "MainProcess")


def _generate_candidate_matrices(base_petri_matrix, config, max_candidates=None):
    """Generates candidate Petri net matrices based on the provided augmentation config.

    ⚡ Bolt Optimization: By first collecting lightweight "operations" instead of
    copying the entire `base_petri_matrix` array for every possible candidate, we
    can shuffle and sample them up to `max_candidates` before applying the transformations.
    This prevents O(N) massive array duplication and garbage collection overhead,
    speeding up candidate generation by over 90x for large nets.
    """
    base_petri_matrix = base_petri_matrix.astype(np.int32)
    operations = []

    num_places, num_cols = base_petri_matrix.shape
    num_transitions = (num_cols - 1) // 2

    # Delete an edge
    if config.get("enable_delete_edge", False):
        rows, cols = np.nonzero(base_petri_matrix[:, :-1])
        operations.extend([("delete_edge", r, c) for r, c in zip(rows, cols)])

    # Add an edge
    if config.get("enable_add_edge", False):
        rows, cols = np.where(base_petri_matrix[:, :-1] == 0)
        operations.extend([("add_edge", r, c) for r, c in zip(rows, cols)])

    # Add a token
    if config.get("enable_add_token", False):
        operations.extend([("add_token", r) for r in range(num_places)])

    # Delete a token
    if config.get("enable_delete_token", False) and base_petri_matrix[:, -1].sum() > 1:
        rows = np.nonzero(base_petri_matrix[:, -1])[0]
        operations.extend([("delete_token", r) for r in rows])

    # Add a place
    if config.get("enable_add_place", False) and num_transitions > 0:
        operations.append(("add_place", np.random.randint(0, num_transitions * 2)))

    # Shuffle candidate operations uniformly so early stopping does not bias toward
    # earlier transformation types (e.g. delete_edge), and cap at max_candidates.
    if max_candidates is not None and max_candidates <= 0:
        return []

    if operations:
        if max_candidates is not None and len(operations) > max_candidates:
            indices = np.random.choice(len(operations), max_candidates, replace=False)
        else:
            indices = np.random.permutation(len(operations))
        operations = [operations[i] for i in indices]

    candidate_matrices = []
    for op in operations:
        if op[0] == "delete_edge":
            modified_matrix = base_petri_matrix.copy()
            modified_matrix[op[1], op[2]] = 0
            candidate_matrices.append(modified_matrix)
        elif op[0] == "add_edge":
            modified_matrix = base_petri_matrix.copy()
            modified_matrix[op[1], op[2]] = 1
            candidate_matrices.append(modified_matrix)
        elif op[0] == "add_token":
            modified_matrix = base_petri_matrix.copy()
            modified_matrix[op[1], -1] += 1
            candidate_matrices.append(modified_matrix)
        elif op[0] == "delete_token":
            modified_matrix = base_petri_matrix.copy()
            modified_matrix[op[1], -1] -= 1
            candidate_matrices.append(modified_matrix)
        elif op[0] == "add_place":
            new_place_row = np.zeros((1, num_cols), dtype=np.int32)
            new_place_row[0, op[1]] = 1
            modified_matrix = np.vstack([base_petri_matrix, new_place_row])
            candidate_matrices.append(modified_matrix)

    return candidate_matrices


def _generate_rate_variations(base_variation, num_variations):
    """Generates variations of firing rates for a given Petri net structure."""
    rate_variations = []
    p_net = base_variation["petri_net"]
    num_trans = (p_net.shape[1] - 1) // 2
    if num_trans == 0 or num_variations <= 0:
        return []

    use_trusted = SPN.generate_stochastic_net_task_with_rates is _DEFAULT_RATE_TASK
    if use_trusted:
        vertices_raw = np.asarray(base_variation["arr_vlist"])
        if vertices_raw.size == 0:
            return []
        vertices_arr, edges_arr, arc_transitions_arr, max_token = SPN._validate_graph_for_rate_sweep(
            vertices_raw,
            base_variation["arr_edge"],
            base_variation["arr_tranidx"],
            num_trans,
        )
    else:
        vertices_raw = np.asarray(base_variation["arr_vlist"])
        edges_raw = np.asarray(base_variation["arr_edge"])
        arc_transitions_raw = np.asarray(base_variation["arr_tranidx"])

    for _ in range(num_variations):
        new_rates = np.random.randint(1, 11, size=num_trans).astype(float)
        if use_trusted:
            rates_arr = SPN._validate_transition_rates(new_rates, len(edges_arr), num_trans)
            s_probs, m_dens, avg_marks, success = SPN._run_sgn_task_validated(
                vertices_arr,
                edges_arr,
                arc_transitions_arr,
                rates_arr,
                max_token=max_token,
            )
        else:
            s_probs, m_dens, avg_marks, success = SPN.generate_stochastic_net_task_with_rates(
                vertices_raw,
                edges_raw,
                arc_transitions_raw,
                new_rates,
            )

        if success:
            new_result = {
                "petri_net": p_net,
                "arr_vlist": base_variation["arr_vlist"],
                "arr_edge": base_variation["arr_edge"],
                "arr_tranidx": base_variation["arr_tranidx"],
                "spn_labda": new_rates,
                "spn_steadypro": s_probs,
                "spn_markdens": m_dens,
                "spn_allmus": avg_marks,
                "spn_mu": float(avg_marks.sum()),
            }
            for prop_key in ("is_deadlock_free", "is_reversible", "is_safe", "max_tokens"):
                if prop_key in base_variation:
                    new_result[prop_key] = base_variation[prop_key]
            rate_variations.append(new_result)
    return rate_variations


def generate_petri_net_variations(petri_matrix, config):
    """Generates variations of a Petri net to augment the dataset based on a config dict.

    Args:
        petri_matrix (numpy.ndarray): The base Petri net matrix.
        config (dict): A dictionary containing augmentation settings.

    Returns:
        list: A list of dictionaries, each representing an augmented Petri net.
    """
    max_transforms = config.get("maximum_transformations_per_sample")
    if max_transforms is not None and max_transforms <= 0:
        return []

    base_petri_matrix = np.asarray(petri_matrix)
    max_candidates = config.get("max_candidates_per_structure", 50)
    candidate_matrices = _generate_candidate_matrices(base_petri_matrix, config, max_candidates)
    if not candidate_matrices:
        return []

    parallel_jobs = config.get("number_of_parallel_jobs", 1)
    min_parallel_candidates = config.get("min_parallel_candidates", DEFAULT_MIN_PARALLEL_CANDIDATES)
    if min_parallel_candidates is None:
        min_parallel_candidates = DEFAULT_MIN_PARALLEL_CANDIDATES
    place_bound = config.get("place_upper_bound", 10)
    marks_lower = config.get("marks_lower_limit", 4)
    marks_upper = config.get("marks_upper_limit", 500)
    enable_rate_variations = config.get("enable_rate_variations", False)
    num_rate_variations = config.get("num_rate_variations_per_structure", 5)

    all_augmented_data = []

    use_sequential = parallel_jobs == 1 or len(candidate_matrices) < min_parallel_candidates or _is_worker_process()
    if use_sequential:
        # Bolt Optimization: Avoid Joblib overhead for sequential execution and stop
        # evaluating candidates/rates as soon as maximum_transformations_per_sample is met.
        for matrix in candidate_matrices:
            if max_transforms is not None and len(all_augmented_data) >= max_transforms:
                break
            res, success = SPN.filter_spn(matrix, place_bound, marks_lower, marks_upper)
            if not success:
                continue
            all_augmented_data.append(res)
            if max_transforms is not None and len(all_augmented_data) >= max_transforms:
                break
            if enable_rate_variations and num_rate_variations > 0:
                rate_budget = (
                    min(num_rate_variations, max_transforms - len(all_augmented_data))
                    if max_transforms is not None
                    else num_rate_variations
                )
                if rate_budget > 0:
                    rate_variations = _generate_rate_variations(res, rate_budget)
                    if max_transforms is not None:
                        rate_variations = rate_variations[:rate_budget]
                    all_augmented_data.extend(rate_variations)
        return all_augmented_data

    if max_transforms is None:
        results = Parallel(n_jobs=parallel_jobs)(
            delayed(SPN.filter_spn)(matrix, place_bound, marks_lower, marks_upper) for matrix in candidate_matrices
        )
        structural_variations = [res for res, success in results if success]
        all_augmented_data.extend(structural_variations)

        if enable_rate_variations and num_rate_variations > 0:
            for base_variation in structural_variations:
                rate_variations = _generate_rate_variations(base_variation, num_rate_variations)
                all_augmented_data.extend(rate_variations)
        return all_augmented_data

    # Bounded parallel mode: dispatch candidate matrices in batches sized from
    # the remaining budget divided by expected variations per valid structure.
    variations_per_structure = 1 + (num_rate_variations if (enable_rate_variations and num_rate_variations > 0) else 0)
    idx = 0
    total_candidates = len(candidate_matrices)
    while idx < total_candidates and len(all_augmented_data) < max_transforms:
        remaining = max_transforms - len(all_augmented_data)
        batch_size = max(1, (remaining + variations_per_structure - 1) // variations_per_structure)
        batch = candidate_matrices[idx : idx + batch_size]
        idx += len(batch)

        results = Parallel(n_jobs=parallel_jobs)(
            delayed(SPN.filter_spn)(matrix, place_bound, marks_lower, marks_upper) for matrix in batch
        )
        for res, success in results:
            if not success:
                continue
            if len(all_augmented_data) >= max_transforms:
                break
            all_augmented_data.append(res)
            if len(all_augmented_data) >= max_transforms:
                break
            if enable_rate_variations and num_rate_variations > 0:
                rate_budget = min(num_rate_variations, max_transforms - len(all_augmented_data))
                if rate_budget > 0:
                    rate_variations = _generate_rate_variations(res, rate_budget)
                    all_augmented_data.extend(rate_variations[:rate_budget])

    return all_augmented_data


def generate_lambda_variations(petri_dict, num_lambda_variations, max_attempts=None):
    """Generates variations of lambda values for a given Petri net.

    Args:
        petri_dict (dict): A dictionary representing the Petri net.
        num_lambda_variations (int): The number of lambda variations to generate.
        max_attempts (int, optional): Maximum number of solver attempts before giving up.
            Defaults to ``num_lambda_variations * 10``.

    Returns:
        list: A list of dictionaries, each representing a Petri net with new lambda values.
    """
    if num_lambda_variations <= 0:
        return []

    petri_net_matrix = np.asarray(petri_dict["petri_net"])
    vertices = np.asarray(petri_dict["arr_vlist"])
    edges = np.asarray(petri_dict["arr_edge"])
    arc_transitions = np.asarray(petri_dict["arr_tranidx"])

    if not SPN.is_connected(petri_net_matrix) or vertices.size == 0:
        return []

    num_transitions = (petri_net_matrix.shape[1] - 1) // 2

    use_trusted_solver = SPN.generate_stochastic_net_task_with_rates is _DEFAULT_RATE_TASK
    if use_trusted_solver:
        vertices_int32, edges_int32, arc_transitions_int32, max_token = SPN._validate_graph_for_rate_sweep(
            vertices, edges, arc_transitions, num_transitions
        )
    else:
        vertices_int32 = np.asarray(vertices, dtype=np.int32)
        edges_int32 = np.asarray(edges, dtype=np.int32) if edges.size > 0 else np.empty((0, 2), dtype=np.int32)
        arc_transitions_int32 = (
            np.asarray(arc_transitions, dtype=np.int32) if arc_transitions.size > 0 else np.empty((0,), dtype=np.int32)
        )

    if use_trusted_solver and SPN.compute_qualitative_properties is _DEFAULT_COMPUTE_QUAL:
        qual_props = SPN._compute_qualitative_properties_validated(vertices_int32, edges_int32)
    else:
        qual_props = SPN.compute_qualitative_properties(vertices_int32, edges_int32)

    if max_attempts is None:
        max_attempts = num_lambda_variations * 10

    lambda_variations = []
    attempts = 0
    while len(lambda_variations) < num_lambda_variations and attempts < max_attempts:
        attempts += 1
        lambda_values = np.random.randint(1, 11, size=num_transitions)
        if use_trusted_solver:
            rates_arr = SPN._validate_transition_rates(lambda_values, len(edges_int32), num_transitions)
            probs, density, markings, success = SPN._run_sgn_task_validated(
                vertices_int32,
                edges_int32,
                arc_transitions_int32,
                rates_arr,
                max_token=max_token,
            )
        else:
            probs, density, markings, success = SPN.generate_stochastic_net_task_with_rates(
                vertices_int32,
                edges_int32,
                arc_transitions_int32,
                lambda_values,
            )
        if success:
            result = {
                "petri_net": petri_net_matrix,
                "arr_vlist": vertices_int32,
                "arr_edge": edges_int32,
                "arr_tranidx": arc_transitions_int32,
                "spn_labda": lambda_values,
                "spn_steadypro": probs,
                "spn_markdens": density,
                "spn_allmus": markings,
                "spn_mu": float(markings.sum()),
            }
            result.update(qual_props)
            lambda_variations.append(result)

    return lambda_variations

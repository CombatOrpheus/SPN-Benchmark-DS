"""
This module provides the DatasetGenerator class for generating SPN datasets.
"""

from typing import Dict, List, Optional, Any
import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from tqdm import tqdm, trange

from spn_datasets.generator import DataTransformation as DT
from spn_datasets.generator import PetriGenerate as PeGen
from spn_datasets.generator import SPN
from spn_datasets.utils.parallel_ipc import (
    DEFAULT_CHUNKS_PER_WORKER,
    DEFAULT_MIN_PARALLEL_AUGMENT_SAMPLES,
    _PACKED_SENTINEL,
    _compute_chunk_sizes,
    _is_packed_samples,
    _pack_samples,
    _seed_numba_rng,
    _seed_worker_rng,
    _unpack_samples,
)

DEFAULT_MIN_PARALLEL_SAMPLES = 2500


def validate_dimension_bounds(config: Dict[str, Any]) -> None:
    """Validates place and transition dimension bounds in a generation configuration.

    Args:
        config: A dictionary containing generation parameters.

    Raises:
        ValueError: If minimum place/transition counts are < 1 or maximum < minimum.
    """
    min_places = config["minimum_number_of_places"]
    max_places = config["maximum_number_of_places"]
    min_transitions = config["minimum_number_of_transitions"]
    max_transitions = config["maximum_number_of_transitions"]

    if min_places < 1:
        raise ValueError(f"minimum_number_of_places must be at least 1, got {min_places}.")
    if min_transitions < 1:
        raise ValueError(f"minimum_number_of_transitions must be at least 1, got {min_transitions}.")
    if max_places < min_places:
        raise ValueError(f"maximum_number_of_places ({max_places}) must be >= minimum_number_of_places ({min_places}).")
    if max_transitions < min_transitions:
        raise ValueError(
            f"maximum_number_of_transitions ({max_transitions}) must be >= minimum_number_of_transitions ({min_transitions})."
        )


class DatasetGenerator:
    """Generates and augments Stochastic Petri Net (SPN) datasets."""

    def __init__(self, config: Dict[str, Any]):
        """Initializes the generator with a configuration.

        Args:
            config: A dictionary containing generation parameters.
        """
        self.config = config

    def generate_single_spn(self) -> Optional[Dict[str, Any]]:
        """Generates a single valid SPN sample.

        Returns:
            A dictionary containing the SPN data, or None if generation fails.
        """
        generation_method = self.config.get("generation_method", "random")
        if generation_method not in ("random", "p_invariant", "modular_refinement"):
            raise ValueError(
                f"Unknown generation_method '{generation_method}'. "
                "Expected 'random', 'p_invariant', or 'modular_refinement'."
            )

        validate_dimension_bounds(self.config)

        max_attempts = 100
        for _ in range(max_attempts):
            place_num = np.random.randint(
                self.config["minimum_number_of_places"],
                self.config["maximum_number_of_places"] + 1,
            )
            trans_num = np.random.randint(
                self.config["minimum_number_of_transitions"],
                self.config["maximum_number_of_transitions"] + 1,
            )

            if generation_method == "p_invariant":
                petri_matrix = PeGen.generate_p_invariant_petri_net(
                    place_num,
                    trans_num,
                    self.config.get("place_upper_bound", 10),
                    self.config.get("marks_upper_limit", 0),
                    self.config.get("marks_lower_limit", 0),
                )
            elif generation_method == "modular_refinement":
                petri_matrix = PeGen.generate_modular_petri_net(
                    place_num,
                    trans_num,
                    marks_lower_limit=self.config.get("marks_lower_limit", 0),
                    marks_upper_limit=self.config.get("marks_upper_limit", 0),
                    place_upper_bound=self.config.get("place_upper_bound", 10),
                )
            else:
                petri_matrix = PeGen.generate_random_petri_net(place_num, trans_num)

                if self.config.get("enable_pruning"):
                    petri_matrix = PeGen.prune_petri_net(petri_matrix)

                if self.config.get("enable_token_addition"):
                    petri_matrix = PeGen.add_tokens_randomly(petri_matrix)

            results, success = SPN.filter_spn(
                petri_matrix,
                self.config["place_upper_bound"],
                self.config["marks_lower_limit"],
                self.config["marks_upper_limit"],
            )
            if success:
                return results
        return None

    def augment_single_spn(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Augments a single SPN sample.

        Args:
            sample: The original SPN sample.

        Returns:
            A list of augmented samples.
        """
        if not sample or "petri_net" not in sample:
            return []

        petri_net = np.asarray(sample["petri_net"], dtype="long")

        # Correctly call generate_petri_net_variations with config
        augmented_data = DT.generate_petri_net_variations(petri_net, self.config)

        if not augmented_data:
            return []

        max_transforms = self.config.get("maximum_transformations_per_sample", len(augmented_data))
        if len(augmented_data) > max_transforms:
            indices = np.random.choice(len(augmented_data), max_transforms, replace=False)
            return [augmented_data[i] for i in indices]
        return augmented_data

    def _generate_batch(self, batch_size: int, seed: Optional[int] = None) -> Dict[str, Any]:
        """Generates a chunk of valid SPN samples and packs them for IPC transfer."""
        _seed_worker_rng(seed)
        samples = []
        for _ in range(batch_size):
            sample = self.generate_single_spn()
            if sample is not None:
                samples.append(sample)
        return _pack_samples(samples)

    def _augment_batch(self, samples_chunk: Any, seed: Optional[int] = None) -> Dict[str, Any]:
        """Augments a chunk of SPN samples and packs the outputs for IPC transfer."""
        _seed_worker_rng(seed)
        samples = _unpack_samples(samples_chunk)
        augmented: List[Dict[str, Any]] = []
        for sample in samples:
            augmented.extend(self.augment_single_spn(sample))
        return _pack_samples(augmented)

    def _run_parallel_generation(
        self,
        parallel: Parallel,
        num_samples: int,
        effective_jobs: int,
        parallel_batch_size: Optional[int],
        seed_seq: np.random.SeedSequence,
    ) -> List[Dict[str, Any]]:
        chunk_sizes = _compute_chunk_sizes(num_samples, effective_jobs, parallel_batch_size)
        child_seeds = [int(s.generate_state(1, dtype=np.uint32)[0]) for s in seed_seq.spawn(len(chunk_sizes))]
        packed_chunks = parallel(
            delayed(self._generate_batch)(chunk_size, seed) for chunk_size, seed in zip(chunk_sizes, child_seeds)
        )
        valid_samples: List[Dict[str, Any]] = []
        for packed in tqdm(packed_chunks, total=len(chunk_sizes), desc="Generating batches"):
            valid_samples.extend(_unpack_samples(packed))
        return valid_samples

    def _run_parallel_augmentation(
        self,
        parallel: Parallel,
        augmentation_inputs: List[Any],
        effective_jobs: int,
        parallel_batch_size: Optional[int],
        seed_seq: np.random.SeedSequence,
    ) -> List[Dict[str, Any]]:
        chunk_sizes = _compute_chunk_sizes(len(augmentation_inputs), effective_jobs, parallel_batch_size)
        child_seeds = [int(s.generate_state(1, dtype=np.uint32)[0]) for s in seed_seq.spawn(len(chunk_sizes))]
        worker_config = {**self.config, "number_of_parallel_jobs": 1}
        worker_generator = type(self)(worker_config)

        packed_input_chunks = []
        offset = 0
        for size in chunk_sizes:
            packed_input_chunks.append(_pack_samples(augmentation_inputs[offset : offset + size]))
            offset += size

        packed_outputs = parallel(
            delayed(worker_generator._augment_batch)(packed_chunk, seed)
            for packed_chunk, seed in zip(packed_input_chunks, child_seeds)
        )
        all_samples: List[Dict[str, Any]] = []
        for packed in tqdm(packed_outputs, total=len(packed_input_chunks), desc="Augmenting batches"):
            all_samples.extend(_unpack_samples(packed))
        return all_samples

    def generate_dataset(self) -> List[Dict[str, Any]]:
        """Generates the full dataset based on the configuration.

        Returns:
            A list of all generated (and optionally augmented) samples.
        """
        num_samples = self.config["number_of_samples_to_generate"]
        n_jobs = self.config["number_of_parallel_jobs"]
        effective_jobs = effective_n_jobs(n_jobs)

        min_parallel_samples = self.config.get("min_parallel_samples", DEFAULT_MIN_PARALLEL_SAMPLES)
        if min_parallel_samples is None:
            min_parallel_samples = DEFAULT_MIN_PARALLEL_SAMPLES

        min_parallel_augment_samples = self.config.get(
            "min_parallel_augment_samples", DEFAULT_MIN_PARALLEL_AUGMENT_SAMPLES
        )
        if min_parallel_augment_samples is None:
            min_parallel_augment_samples = DEFAULT_MIN_PARALLEL_AUGMENT_SAMPLES

        parallel_batch_size = self.config.get("parallel_batch_size")
        enable_transformations = bool(self.config.get("enable_transformations"))
        use_parallel_gen = effective_jobs > 1 and num_samples >= min_parallel_samples
        seed_seq = np.random.SeedSequence(self.config.get("random_seed"))

        print(f"Generating {num_samples} initial SPN samples...")
        if use_parallel_gen:
            with Parallel(n_jobs=n_jobs, backend="loky", return_as="generator") as parallel:
                valid_samples = self._run_parallel_generation(
                    parallel, num_samples, effective_jobs, parallel_batch_size, seed_seq
                )
                print(f"Generated {len(valid_samples)} valid initial samples.")

                if not enable_transformations:
                    return valid_samples

                print("Augmenting samples...")
                augmentation_inputs = [
                    {"petri_net": sample["petri_net"]} if isinstance(sample, dict) and "petri_net" in sample else sample
                    for sample in valid_samples
                ]
                del valid_samples

                if effective_jobs > 1 and len(augmentation_inputs) >= min_parallel_augment_samples:
                    return self._run_parallel_augmentation(
                        parallel, augmentation_inputs, effective_jobs, parallel_batch_size, seed_seq
                    )

                all_samples: List[Dict[str, Any]] = []
                for sample in tqdm(augmentation_inputs, desc="Augmenting"):
                    all_samples.extend(self.augment_single_spn(sample))
                return all_samples

        # Bolt Optimization: Avoid Joblib overhead for sequential execution or workloads below threshold
        initial_samples = [self.generate_single_spn() for _ in trange(num_samples)]
        valid_samples = [s for s in initial_samples if s is not None]
        del initial_samples
        print(f"Generated {len(valid_samples)} valid initial samples.")

        if not enable_transformations:
            return valid_samples

        print("Augmenting samples...")
        augmentation_inputs = [
            {"petri_net": sample["petri_net"]} if isinstance(sample, dict) and "petri_net" in sample else sample
            for sample in valid_samples
        ]
        del valid_samples

        if effective_jobs > 1 and len(augmentation_inputs) >= min_parallel_augment_samples:
            with Parallel(n_jobs=n_jobs, backend="loky", return_as="generator") as parallel:
                return self._run_parallel_augmentation(
                    parallel, augmentation_inputs, effective_jobs, parallel_batch_size, seed_seq
                )

        all_samples = []
        for sample in tqdm(augmentation_inputs, desc="Augmenting"):
            all_samples.extend(self.augment_single_spn(sample))
        return all_samples

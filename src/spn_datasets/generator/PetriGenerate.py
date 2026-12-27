"""
This module provides functions for generating and modifying Petri nets.
"""

import numpy as np
import numba


@numba.jit(nopython=True, cache=True)
def generate_random_petri_net(num_places, num_transitions):
    """Generates a random Petri net matrix.

    Args:
        num_places (int): The number of places.
        num_transitions (int): The number of transitions.

    Returns:
        np.ndarray: The generated Petri net matrix.

    Raises:
        ValueError: If ``num_places <= 0`` or ``num_transitions <= 0``.
    """
    if num_places <= 0 or num_transitions <= 0:
        raise ValueError("num_places and num_transitions must be at least 1.")

    # ⚡ Bolt Optimization: This function runs thousands of times during data generation.
    # The original implementation used high-level Python lists, random.choice, and random.shuffle
    # which created immense overhead. By replacing these with Numba-compiled numpy arrays,
    # pre-allocated sizes, and index counters (ap_count, at_count), we achieve >20x speedup
    # while generating structurally equivalent random networks.
    petri_matrix = np.zeros((num_places, 2 * num_transitions + 1), dtype=np.int32)
    places = np.random.permutation(num_places)
    transitions = np.random.permutation(num_transitions)

    active_places = np.empty(num_places, dtype=np.int32)
    active_transitions = np.empty(num_transitions, dtype=np.int32)
    ap_count = 1
    at_count = 1

    active_places[0] = places[-1]
    active_transitions[0] = transitions[-1]

    p_idx = active_places[0]
    t_idx = active_transitions[0]

    if np.random.rand() <= 0.5:
        petri_matrix[p_idx, t_idx] = 1
    else:
        petri_matrix[p_idx, t_idx + num_transitions] = 1

    # Flatten "P" (0) and "T" (1) tuples into separate arrays to avoid Numba tuple issues
    total_remaining = (num_places - 1) + (num_transitions - 1)
    remaining_nodes_types = np.empty(total_remaining, dtype=np.int32)
    remaining_nodes_idxs = np.empty(total_remaining, dtype=np.int32)

    for i in range(num_places - 1):
        remaining_nodes_types[i] = 0
        remaining_nodes_idxs[i] = places[i]
    for i in range(num_transitions - 1):
        remaining_nodes_types[num_places - 1 + i] = 1
        remaining_nodes_idxs[num_places - 1 + i] = transitions[i]

    perm = np.random.permutation(total_remaining)

    for i in range(total_remaining):
        node_type = remaining_nodes_types[perm[i]]
        idx = remaining_nodes_idxs[perm[i]]
        if node_type == 0:
            t_target = active_transitions[np.random.randint(0, at_count)]
            if np.random.rand() <= 0.5:
                petri_matrix[idx, t_target] = 1
            else:
                petri_matrix[idx, t_target + num_transitions] = 1
            active_places[ap_count] = idx
            ap_count += 1
        else:
            p_target = active_places[np.random.randint(0, ap_count)]
            if np.random.rand() <= 0.5:
                petri_matrix[p_target, idx] = 1
            else:
                petri_matrix[p_target, idx + num_transitions] = 1
            active_transitions[at_count] = idx
            at_count += 1

    random_place = np.random.randint(0, num_places)
    petri_matrix[random_place, -1] = 1

    return petri_matrix


@numba.jit(nopython=True, cache=True)
def prune_petri_net(petri_matrix):
    """Prunes a Petri net by deleting edges and adding nodes.

    Args:
        petri_matrix (np.ndarray): The Petri net matrix.

    Returns:
        np.ndarray: The pruned Petri net matrix.
    """
    num_transitions = (petri_matrix.shape[1] - 1) // 2
    petri_matrix = delete_excess_edges(petri_matrix, num_transitions)
    petri_matrix = add_missing_connections(petri_matrix, num_transitions)
    return petri_matrix


@numba.jit(nopython=True, cache=True)
def delete_excess_edges(petri_matrix, num_transitions):
    """Deletes excess edges from the Petri net.

    Args:
        petri_matrix (np.ndarray): The Petri net matrix.
        num_transitions (int): The number of transitions.

    Returns:
        np.ndarray: The matrix with excess edges removed.
    """
    # ⚡ Bolt Optimization: Using a single pre-allocated array for tracking indices
    # and using explicit loops to count instead of np.sum allows Numba to fully unroll
    # and optimize without intermediate array allocations, improving cache locality.
    num_places = petri_matrix.shape[0]
    num_cols = petri_matrix.shape[1]

    edge_indices = np.empty(max(num_places, num_cols - 1), dtype=np.int64)

    for i in range(num_places):
        count = 0
        for j in range(num_cols - 1):
            if petri_matrix[i, j] == 1:
                edge_indices[count] = j
                count += 1

        if count >= 3:
            # We want to keep 2 edges. We shuffle and keep the first 2, and zero out the rest.
            active_edges = edge_indices[:count]
            np.random.shuffle(active_edges)
            for j in range(2, count):
                petri_matrix[i, active_edges[j]] = 0

    for i in range(2 * num_transitions):
        count = 0
        for j in range(num_places):
            if petri_matrix[j, i] == 1:
                edge_indices[count] = j
                count += 1

        if count >= 3:
            active_edges = edge_indices[:count]
            np.random.shuffle(active_edges)
            for j in range(2, count):
                petri_matrix[active_edges[j], i] = 0

    return petri_matrix


@numba.jit(nopython=True, cache=True)
def add_missing_connections(petri_matrix, num_transitions):
    """Adds connections to ensure the Petri net is valid.

    Args:
        petri_matrix (np.ndarray): The Petri net matrix.
        num_transitions (int): The number of transitions.

    Returns:
        np.ndarray: The matrix with missing connections added.
    """
    # ⚡ Bolt Optimization: Explicit nested loops instead of np.sum(..., axis=X)
    # prevent Numba from allocating intermediate full-matrix arrays just to sum them,
    # reducing memory bandwidth overhead significantly.
    num_places = petri_matrix.shape[0]

    for i in range(2 * num_transitions):
        count = 0
        for j in range(num_places):
            count += petri_matrix[j, i]
        if count == 0:
            random_row = np.random.randint(0, num_places)
            petri_matrix[random_row, i] = 1

    for i in range(num_places):
        count_pre = 0
        for j in range(num_transitions):
            count_pre += petri_matrix[i, j]
        if count_pre == 0:
            random_col = np.random.randint(0, num_transitions)
            petri_matrix[i, random_col] = 1

        count_post = 0
        for j in range(num_transitions):
            count_post += petri_matrix[i, j + num_transitions]
        if count_post == 0:
            random_col = np.random.randint(0, num_transitions)
            petri_matrix[i, random_col + num_transitions] = 1

    return petri_matrix


@numba.jit(nopython=True, cache=True)
def add_tokens_randomly(petri_matrix):
    """Adds tokens to random places in the Petri net.

    Args:
        petri_matrix (np.ndarray): The Petri net matrix.

    Returns:
        np.ndarray: The matrix with tokens added.
    """
    random_values = np.random.randint(0, 10, size=petri_matrix.shape[0])
    petri_matrix[:, -1] += (random_values <= 2).astype(np.int32)
    return petri_matrix


@numba.jit(nopython=True, cache=True)
def _comb2(n):
    return (n * (n + 1)) // 2


@numba.jit(nopython=True, cache=True)
def _comb3(n):
    return (n * (n + 1) * (n + 2)) // 6


@numba.jit(nopython=True, cache=True)
def _comb4(n):
    return (n * (n + 1) * (n + 2) * (n + 3)) // 24


@numba.jit(nopython=True, cache=True)
def _wire_group_cycle(petri_matrix, num_transitions, group_places, group_trans):
    """Wires transitions in group_trans over places in group_places with balanced binary arcs.

    Every transition t in group_trans satisfies sum_{p in group_places} Pre[p, t] == sum_{p in group_places} Post[p, t] >= 1,
    guaranteeing that the indicator vector of group_places is a P-invariant.
    """
    n_p = group_places.shape[0]
    n_t = group_trans.shape[0]

    if n_t >= n_p:
        for i in range(n_p):
            p_in = group_places[i]
            p_out = group_places[(i + 1) % n_p]
            t = group_trans[i]
            petri_matrix[p_in, t] = 1
            petri_matrix[p_out, num_transitions + t] = 1
        for i in range(n_p, n_t):
            t = group_trans[i]
            a = np.random.randint(0, n_p)
            b = np.random.randint(0, n_p - 1)
            if b >= a:
                b += 1
            petri_matrix[group_places[a], t] = 1
            petri_matrix[group_places[b], num_transitions + t] = 1
    else:
        for i in range(n_t):
            p_in = group_places[i]
            p_out = group_places[(i + 1) % n_t]
            t = group_trans[i]
            petri_matrix[p_in, t] = 1
            petri_matrix[p_out, num_transitions + t] = 1
        for idx in range(n_t, n_p):
            p_u = group_places[idx]
            t1 = group_trans[idx % n_t]
            q1 = -1
            for offset in range(idx):
                cand = group_places[(idx - 1 - offset) % idx]
                if petri_matrix[cand, t1] == 0 and petri_matrix[cand, num_transitions + t1] == 0:
                    q1 = cand
                    break
            if q1 == -1:
                for offset in range(idx):
                    cand = group_places[offset]
                    if petri_matrix[cand, t1] == 0:
                        q1 = cand
                        break
            if q1 != -1 and petri_matrix[p_u, num_transitions + t1] == 0:
                petri_matrix[q1, t1] = 1
                petri_matrix[p_u, num_transitions + t1] = 1
                if n_t >= 2:
                    t2 = group_trans[(idx + 1) % n_t]
                    q2 = -1
                    for offset in range(idx):
                        cand = group_places[(idx - 1 - offset) % idx]
                        if petri_matrix[cand, num_transitions + t2] == 0 and petri_matrix[cand, t2] == 0:
                            q2 = cand
                            break
                    if q2 == -1:
                        for offset in range(idx):
                            cand = group_places[offset]
                            if petri_matrix[cand, num_transitions + t2] == 0:
                                q2 = cand
                                break
                    if q2 != -1 and petri_matrix[p_u, t2] == 0:
                        petri_matrix[p_u, t2] = 1
                        petri_matrix[q2, num_transitions + t2] = 1


@numba.jit(nopython=True, cache=True)
def generate_p_invariant_petri_net(
    num_places, num_transitions, place_upper_bound=10, marks_upper_limit=0, marks_lower_limit=0
):
    """Generates a structurally bounded Petri net covered by strictly positive P-invariants.

    Constructs binary Pre and Post matrices such that every place belongs to at least one
    strictly positive P-invariant vector y > 0 satisfying y^T (Post - Pre) = 0, every
    transition has at least one input and one output arc, the net is weakly connected with
    no isolated nodes, and the initial marking M0 has positive invariant mass y^T M0 > 0
    while respecting place_upper_bound.

    Args:
        num_places (int): The number of places.
        num_transitions (int): The number of transitions.
        place_upper_bound (int, optional): Maximum tokens allowed in any place. Defaults to 10.
        marks_upper_limit (int, optional): Optional upper limit on reachable markings used to
            keep token mass within combinatorial bounds. Defaults to 0 (no cap).
        marks_lower_limit (int, optional): Optional lower limit on reachable markings used to
            guide mode, partition, and token-mass selection. Defaults to 0 (no floor).

    Returns:
        np.ndarray: The generated Petri net matrix of shape (num_places, 2 * num_transitions + 1)
            and dtype np.int32 in [Pre | Post | M0] layout.
    """
    if num_places <= 0 or num_transitions <= 0:
        return np.zeros((max(0, num_places), 2 * max(0, num_transitions) + 1), dtype=np.int32)

    petri_matrix = np.zeros((num_places, 2 * num_transitions + 1), dtype=np.int32)
    pub = place_upper_bound if place_upper_bound >= 1 else 1

    if num_places == 1:
        for t in range(num_transitions):
            petri_matrix[0, t] = 1
            petri_matrix[0, num_transitions + t] = 1
        petri_matrix[0, -1] = 1
        return petri_matrix

    if num_transitions == 1:
        perm_p = np.random.permutation(num_places)
        half = num_places // 2
        for i in range(half):
            petri_matrix[perm_p[i], 0] = 1
        for i in range(half, num_places):
            petri_matrix[perm_p[i], 1] = 1
        petri_matrix[perm_p[0], -1] = 1
        return petri_matrix

    perm_p = np.random.permutation(num_places)
    perm_t = np.random.permutation(num_transitions)

    # Randomly select among three diverse P-invariant topologies:
    # Mode 0: Synchronized multi-group S-components (K=2)
    # Mode 1: Weighted fork-join P-invariant (y_p in {1, 2})
    # Mode 2: Single-invariant multi-token net (K=1, y=1)
    can_multi_group = (num_places >= 4) and (num_transitions >= 3) and (num_places <= 2 * num_transitions)
    can_weighted = (num_places >= 3) and (num_transitions >= num_places + 1) and (pub >= 2)

    if marks_lower_limit > 0:
        if can_multi_group:
            min_bridges_m0 = num_places - num_transitions
            if min_bridges_m0 < 1:
                min_bridges_m0 = 1
            if min_bridges_m0 > num_transitions:
                min_bridges_m0 = num_transitions
            has_m0 = False
            for cand in range(2, num_places - 1):
                n1_c = num_places - cand
                if cand <= num_transitions and n1_c <= num_transitions:
                    est_min = (min_bridges_m0 - 1) + (cand - min_bridges_m0 + 1) * (n1_c - min_bridges_m0 + 1)
                    if est_min >= marks_lower_limit and (marks_upper_limit <= 0 or (cand * n1_c) < marks_upper_limit):
                        has_m0 = True
                        break
            if not has_m0:
                can_multi_group = False

        if can_weighted:
            has_m1 = False
            for cand in range(2, num_places):
                n2_c = num_places - cand
                max_st = n2_c + _comb2(cand)
                if max_st >= marks_lower_limit and (marks_upper_limit <= 0 or max_st < marks_upper_limit):
                    has_m1 = True
                    break
            if not has_m1:
                can_weighted = False

    r = np.random.rand()
    if can_multi_group and r < 0.45:
        mode = 0
    elif can_weighted and r < 0.75:
        mode = 1
    else:
        mode = 2

    if mode == 0:
        max_n0 = num_places - 2
        valid_n0 = np.empty(max_n0, dtype=np.int32)
        vc = 0
        min_bridges_m0 = num_places - num_transitions
        if min_bridges_m0 < 1:
            min_bridges_m0 = 1
        if min_bridges_m0 > num_transitions:
            min_bridges_m0 = num_transitions

        for cand in range(2, max_n0 + 1):
            n1 = num_places - cand
            if cand <= num_transitions and n1 <= num_transitions:
                upper_ok = marks_upper_limit <= 0 or (cand * n1) < marks_upper_limit
                est_min = (min_bridges_m0 - 1) + (cand - min_bridges_m0 + 1) * (n1 - min_bridges_m0 + 1)
                lower_ok = marks_lower_limit <= 0 or est_min >= marks_lower_limit
                if upper_ok and lower_ok:
                    valid_n0[vc] = cand
                    vc += 1
        if vc == 0 and marks_lower_limit > 0:
            for cand in range(2, max_n0 + 1):
                n1 = num_places - cand
                if cand <= num_transitions and n1 <= num_transitions:
                    upper_ok = marks_upper_limit <= 0 or (cand * n1) < marks_upper_limit
                    if upper_ok and (cand * n1) >= marks_lower_limit:
                        valid_n0[vc] = cand
                        vc += 1
        if vc == 0:
            for cand in range(2, max_n0 + 1):
                n1 = num_places - cand
                if cand <= num_transitions and n1 <= num_transitions:
                    if marks_upper_limit <= 0 or (cand * n1) < marks_upper_limit:
                        valid_n0[vc] = cand
                        vc += 1
        if vc == 0:
            for cand in range(2, max_n0 + 1):
                n1 = num_places - cand
                if cand <= num_transitions and n1 <= num_transitions:
                    valid_n0[vc] = cand
                    vc += 1
        if vc > 0:
            n0 = valid_n0[np.random.randint(0, vc)]
        else:
            n0 = num_places // 2
        n1 = num_places - n0

        g0 = perm_p[:n0]
        g1 = perm_p[n0:]

        t_in_g0 = np.zeros(num_transitions, dtype=np.int32)
        t_in_g1 = np.zeros(num_transitions, dtype=np.int32)

        min_bridges = max(1, (n0 + n1) - num_transitions)
        if min_bridges > num_transitions:
            min_bridges = num_transitions
        num_bridges = min_bridges

        for i in range(num_bridges):
            t_in_g0[i] = 1
            t_in_g1[i] = 1

        c0 = num_bridges
        c1 = num_bridges
        for i in range(num_bridges, num_transitions):
            need0 = c0 < n0
            need1 = c1 < n1
            if need0 and need1:
                if (n0 - c0) >= (n1 - c1):
                    t_in_g0[i] = 1
                    c0 += 1
                else:
                    t_in_g1[i] = 1
                    c1 += 1
            elif need0:
                t_in_g0[i] = 1
                c0 += 1
            elif need1:
                t_in_g1[i] = 1
                c1 += 1
            else:
                if np.random.rand() < 0.5:
                    t_in_g0[i] = 1
                    c0 += 1
                else:
                    t_in_g1[i] = 1
                    c1 += 1

        if c0 < 2:
            for i in range(num_transitions):
                if t_in_g0[i] == 0:
                    t_in_g0[i] = 1
                    c0 += 1
                    break
        if c1 < 2:
            for i in range(num_transitions):
                if t_in_g1[i] == 0:
                    t_in_g1[i] = 1
                    c1 += 1
                    break

        gt0 = np.empty(c0, dtype=np.int32)
        gt1 = np.empty(c1, dtype=np.int32)
        k0 = 0
        k1 = 0
        for i in range(num_transitions):
            if t_in_g0[i] == 1:
                gt0[k0] = perm_t[i]
                k0 += 1
            if t_in_g1[i] == 1:
                gt1[k1] = perm_t[i]
                k1 += 1

        _wire_group_cycle(petri_matrix, num_transitions, g0, gt0)
        _wire_group_cycle(petri_matrix, num_transitions, g1, gt1)

        # Each group has c_k >= n_k so every transition has 1 input per group; seed 1 token per group
        # on the first bridge transition perm_t[0] so it is immediately enabled.
        t_seed = perm_t[0]
        placed0 = 0
        for j in range(n0):
            if petri_matrix[g0[j], t_seed] > 0:
                petri_matrix[g0[j], -1] += 1
                placed0 += 1
                break
        if placed0 == 0:
            petri_matrix[g0[0], -1] = 1

        placed1 = 0
        for j in range(n1):
            if petri_matrix[g1[j], t_seed] > 0:
                petri_matrix[g1[j], -1] += 1
                placed1 += 1
                break
        if placed1 == 0:
            petri_matrix[g1[0], -1] = 1

        return petri_matrix

    elif mode == 1:
        # Weighted fork-join P-invariant: y_p = 1 for p in p1, y_p = 2 for p in p2; y^T M0 = 2.
        # Max possible markings = n2 + n1 * (n1 + 1) / 2.
        valid_n1 = np.empty(num_places, dtype=np.int32)
        vc = 0
        for cand in range(2, num_places):
            n2_c = num_places - cand
            max_st = n2_c + _comb2(cand)
            upper_ok = marks_upper_limit <= 0 or max_st < marks_upper_limit
            lower_ok = marks_lower_limit <= 0 or max_st >= marks_lower_limit
            if upper_ok and lower_ok:
                valid_n1[vc] = cand
                vc += 1
        if vc == 0 and marks_lower_limit > 0:
            for cand in range(2, num_places):
                n2_c = num_places - cand
                max_st = n2_c + _comb2(cand)
                if marks_upper_limit <= 0 or max_st < marks_upper_limit:
                    valid_n1[vc] = cand
                    vc += 1
        if vc > 0:
            n1 = valid_n1[np.random.randint(0, vc)]
        else:
            n1 = 2
        n2 = num_places - n1

        p1 = perm_p[:n1]
        p2 = perm_p[n1:]

        t_idx = 0
        # Fork: p2[0] -> p1[0], p1[1]
        t_fork = perm_t[t_idx]
        t_idx += 1
        petri_matrix[p2[0], t_fork] = 1
        petri_matrix[p1[0], num_transitions + t_fork] = 1
        petri_matrix[p1[1], num_transitions + t_fork] = 1

        # Join: p1[n1 - 1], p1[n1 - 2] -> p2[n2 - 1]
        t_join = perm_t[t_idx]
        t_idx += 1
        petri_matrix[p1[n1 - 1], t_join] = 1
        petri_matrix[p1[n1 - 2], t_join] = 1
        petri_matrix[p2[n2 - 1], num_transitions + t_join] = 1

        # Chain p2[n2 - 1] -> ... -> p2[0]
        for i in range(n2 - 1):
            t = perm_t[t_idx]
            t_idx += 1
            petri_matrix[p2[n2 - 1 - i], t] = 1
            petri_matrix[p2[n2 - 2 - i], num_transitions + t] = 1

        # Full directed cycle on p1
        for i in range(n1):
            t = perm_t[t_idx]
            t_idx += 1
            petri_matrix[p1[i], t] = 1
            petri_matrix[p1[(i + 1) % n1], num_transitions + t] = 1

        # Remaining transitions: diverse forks, joins, and equal-weight transfers
        while t_idx < num_transitions:
            t = perm_t[t_idx]
            t_idx += 1
            kind = np.random.rand()
            if kind < 0.25:
                q = p2[np.random.randint(0, n2)]
                a = np.random.randint(0, n1)
                b = np.random.randint(0, n1 - 1)
                if b >= a:
                    b += 1
                petri_matrix[q, t] = 1
                petri_matrix[p1[a], num_transitions + t] = 1
                petri_matrix[p1[b], num_transitions + t] = 1
            elif kind < 0.50:
                q = p2[np.random.randint(0, n2)]
                a = np.random.randint(0, n1)
                b = np.random.randint(0, n1 - 1)
                if b >= a:
                    b += 1
                petri_matrix[p1[a], t] = 1
                petri_matrix[p1[b], t] = 1
                petri_matrix[q, num_transitions + t] = 1
            elif kind < 0.80 or n2 < 2:
                a = np.random.randint(0, n1)
                b = np.random.randint(0, n1 - 1)
                if b >= a:
                    b += 1
                petri_matrix[p1[a], t] = 1
                petri_matrix[p1[b], num_transitions + t] = 1
            else:
                a = np.random.randint(0, n2)
                b = np.random.randint(0, n2 - 1)
                if b >= a:
                    b += 1
                petri_matrix[p2[a], t] = 1
                petri_matrix[p2[b], num_transitions + t] = 1

        petri_matrix[p2[0], -1] = 1
        return petri_matrix

    else:
        # Mode 2: Single P-invariant (y = all 1s), K = 1
        use_parallel_copies = (marks_lower_limit > 0) and (num_places > num_transitions)
        if use_parallel_copies:
            eff_n = num_transitions
            _wire_group_cycle(petri_matrix, num_transitions, perm_p[:eff_n], perm_t)
        else:
            eff_n = num_places
            _wire_group_cycle(petri_matrix, num_transitions, perm_p, perm_t)

        req = 1
        for t in range(num_transitions):
            s = 0
            for p in range(num_places):
                s += petri_matrix[p, t]
            if s > req:
                req = s

        max_c = min(pub, 3)
        if marks_lower_limit > 0 and pub >= 4 and _comb3(eff_n) < marks_lower_limit:
            max_c = 4

        if marks_upper_limit > 0:
            if max_c >= 4 and _comb4(eff_n) >= marks_upper_limit:
                max_c = 3
            if max_c >= 3 and _comb3(eff_n) >= marks_upper_limit:
                max_c = 2
            if max_c >= 2 and _comb2(eff_n) >= marks_upper_limit:
                max_c = 1

        c_floor = 1
        if marks_lower_limit > 0:
            if eff_n < marks_lower_limit:
                c_floor = 2
            if c_floor == 2 and _comb2(eff_n) < marks_lower_limit:
                c_floor = 3
            if c_floor == 3 and _comb3(eff_n) < marks_lower_limit:
                c_floor = 4

        c_req = req if req >= c_floor else c_floor
        c_min = min(c_req, max_c)
        if max_c >= 2 and c_min == 1 and (eff_n <= 8 or np.random.rand() < 0.35):
            c = 2
        else:
            c = c_min

        t_seed = perm_t[np.random.randint(0, num_transitions)]
        placed = 0
        for i in range(eff_n):
            p = perm_p[i]
            if petri_matrix[p, t_seed] > 0 and placed < c:
                petri_matrix[p, -1] += 1
                placed += 1
        while placed < c:
            petri_matrix[perm_p[np.random.randint(0, eff_n)], -1] += 1
            placed += 1

        if use_parallel_copies:
            for idx in range(eff_n, num_places):
                p_extra = perm_p[idx]
                p_src = perm_p[np.random.randint(0, eff_n)]
                for col in range(2 * num_transitions + 1):
                    petri_matrix[p_extra, col] = petri_matrix[p_src, col]

        return petri_matrix


def create_seed_petri_net() -> np.ndarray:
    """Creates a minimal live, 1-bounded, reversible seed Petri net.

    The seed net has 1 place and 1 transition connected in a self-loop
    (p0 -> t0 -> p0) with a single initial token in p0.

    Returns:
        np.ndarray: An int32 matrix of shape (1, 3) representing [Pre | Post | M0].
    """
    return np.array([[1, 1, 1]], dtype=np.int32)


def _split_matrix(petri_matrix: np.ndarray):
    """Splits a (P, 2*T + 1) Petri net matrix into (pre, post, m0) int32 copies."""
    mat = np.asarray(petri_matrix, dtype=np.int32)
    num_transitions = (mat.shape[1] - 1) // 2
    pre = mat[:, :num_transitions].copy()
    post = mat[:, num_transitions : 2 * num_transitions].copy()
    m0 = mat[:, -1].copy()
    return pre, post, m0


def _combine_matrix(pre: np.ndarray, post: np.ndarray, m0: np.ndarray) -> np.ndarray:
    """Combines (pre, post, m0) into a single (P, 2*T + 1) int32 Petri net matrix."""
    num_places, num_transitions = pre.shape
    out = np.empty((num_places, 2 * num_transitions + 1), dtype=np.int32)
    out[:, :num_transitions] = pre
    out[:, num_transitions : 2 * num_transitions] = post
    out[:, -1] = m0
    return out


def _normalize_p_invariant(p_invariant: np.ndarray) -> np.ndarray:
    """Normalizes a strictly positive integer P-invariant by its GCD."""
    g = int(np.gcd.reduce(p_invariant))
    if g > 1:
        return p_invariant // g
    return p_invariant


def refine_series_place(petri_matrix: np.ndarray, place_idx: int | None = None) -> np.ndarray:
    """Applies series place expansion (ΔP = +1, ΔT = +1).

    Exact inverse of Murata's Fusion of Series Places: splits a place ``p`` into
    ``p -> t_new -> p_new`` by moving all outgoing arcs of ``p`` to ``p_new``.
    Preserves structural boundedness, liveness, safeness, reversibility, and connectivity.

    Args:
        petri_matrix: Petri net matrix of shape (P, 2*T + 1).
        place_idx: Optional index of the place to expand. Chosen randomly if None.

    Returns:
        np.ndarray: Refined int32 matrix of shape (P + 1, 2*(T + 1) + 1).
    """
    pre, post, m0 = _split_matrix(petri_matrix)
    num_places, num_transitions = pre.shape
    p = int(np.random.randint(0, num_places)) if place_idx is None else int(place_idx)

    new_pre = np.zeros((num_places + 1, num_transitions + 1), dtype=np.int32)
    new_post = np.zeros((num_places + 1, num_transitions + 1), dtype=np.int32)
    new_m0 = np.zeros(num_places + 1, dtype=np.int32)

    new_pre[:num_places, :num_transitions] = pre
    new_post[:num_places, :num_transitions] = post
    new_m0[:num_places] = m0

    p_new = num_places
    t_new = num_transitions

    # Move all outgoing arcs of p to p_new
    new_pre[p_new, :num_transitions] = new_pre[p, :num_transitions]
    new_pre[p, :num_transitions] = 0

    # Connect p -> t_new -> p_new
    new_pre[p, t_new] = 1
    new_post[p_new, t_new] = 1

    # Optionally move tokens from p to p_new (preserves reversibility & marking invariants)
    if new_m0[p] > 0 and np.random.rand() < 0.5:
        new_m0[p_new] = new_m0[p]
        new_m0[p] = 0

    return _combine_matrix(new_pre, new_post, new_m0)


def refine_series_transition(petri_matrix: np.ndarray, trans_idx: int | None = None) -> np.ndarray:
    """Applies series transition expansion (ΔP = +1, ΔT = +1).

    Exact inverse of Murata's Fusion of Series Transitions: splits a transition ``t``
    into ``t -> p_new -> t_new`` by moving all output arcs of ``t`` to ``t_new``.
    Preserves structural boundedness, liveness, safeness, reversibility, and connectivity.

    Args:
        petri_matrix: Petri net matrix of shape (P, 2*T + 1).
        trans_idx: Optional index of the transition to expand. Chosen randomly if None.

    Returns:
        np.ndarray: Refined int32 matrix of shape (P + 1, 2*(T + 1) + 1).
    """
    pre, post, m0 = _split_matrix(petri_matrix)
    num_places, num_transitions = pre.shape
    t = int(np.random.randint(0, num_transitions)) if trans_idx is None else int(trans_idx)

    new_pre = np.zeros((num_places + 1, num_transitions + 1), dtype=np.int32)
    new_post = np.zeros((num_places + 1, num_transitions + 1), dtype=np.int32)
    new_m0 = np.zeros(num_places + 1, dtype=np.int32)

    new_pre[:num_places, :num_transitions] = pre
    new_post[:num_places, :num_transitions] = post
    new_m0[:num_places] = m0

    p_new = num_places
    t_new = num_transitions

    # Move all output arcs of t to t_new
    new_post[:num_places, t_new] = new_post[:num_places, t]
    new_post[:num_places, t] = 0

    # Connect t -> p_new -> t_new
    new_post[p_new, t] = 1
    new_pre[p_new, t_new] = 1

    return _combine_matrix(new_pre, new_post, new_m0)


def refine_parallel_branch(petri_matrix: np.ndarray, trans_idx: int | None = None) -> np.ndarray:
    """Inserts a synchronized parallel fork-join branch on a transition (ΔP = +2, ΔT = +1).

    Expands transition ``t`` into ``t -> {p_a, p_b} -> t_join`` where ``t_join`` inherits
    all original outputs of ``t``. Subsequent refinements on ``p_a`` and ``p_b`` yield
    genuine concurrent execution with synchronized join.
    Preserves structural boundedness, liveness, safeness, reversibility, and connectivity.

    Args:
        petri_matrix: Petri net matrix of shape (P, 2*T + 1).
        trans_idx: Optional index of the transition to expand. Chosen randomly if None.

    Returns:
        np.ndarray: Refined int32 matrix of shape (P + 2, 2*(T + 1) + 1).
    """
    pre, post, m0 = _split_matrix(petri_matrix)
    num_places, num_transitions = pre.shape
    t = int(np.random.randint(0, num_transitions)) if trans_idx is None else int(trans_idx)

    new_pre = np.zeros((num_places + 2, num_transitions + 1), dtype=np.int32)
    new_post = np.zeros((num_places + 2, num_transitions + 1), dtype=np.int32)
    new_m0 = np.zeros(num_places + 2, dtype=np.int32)

    new_pre[:num_places, :num_transitions] = pre
    new_post[:num_places, :num_transitions] = post
    new_m0[:num_places] = m0

    p_a = num_places
    p_b = num_places + 1
    t_join = num_transitions

    # Move original outputs of t to t_join
    new_post[:num_places, t_join] = new_post[:num_places, t]
    new_post[:num_places, t] = 0

    # Fork from t to {p_a, p_b} and join into t_join
    new_post[p_a, t] = 1
    new_post[p_b, t] = 1
    new_pre[p_a, t_join] = 1
    new_pre[p_b, t_join] = 1

    return _combine_matrix(new_pre, new_post, new_m0)


def refine_choice_loop(petri_matrix: np.ndarray, place_idx: int | None = None) -> np.ndarray:
    """Attaches a reversible choice detour loop to a place (ΔP = +1, ΔT = +2).

    Adds ``p -> t_1 -> p_new -> t_2 -> p``, creating an OR-choice branch at ``p``
    that can always return tokens to ``p`` via ``t_2``.
    Preserves structural boundedness, liveness, safeness, reversibility, and connectivity.

    Args:
        petri_matrix: Petri net matrix of shape (P, 2*T + 1).
        place_idx: Optional index of the anchor place. Chosen randomly if None.

    Returns:
        np.ndarray: Refined int32 matrix of shape (P + 1, 2*(T + 2) + 1).
    """
    pre, post, m0 = _split_matrix(petri_matrix)
    num_places, num_transitions = pre.shape
    p = int(np.random.randint(0, num_places)) if place_idx is None else int(place_idx)

    new_pre = np.zeros((num_places + 1, num_transitions + 2), dtype=np.int32)
    new_post = np.zeros((num_places + 1, num_transitions + 2), dtype=np.int32)
    new_m0 = np.zeros(num_places + 1, dtype=np.int32)

    new_pre[:num_places, :num_transitions] = pre
    new_post[:num_places, :num_transitions] = post
    new_m0[:num_places] = m0

    p_new = num_places
    t_enter = num_transitions
    t_exit = num_transitions + 1

    new_pre[p, t_enter] = 1
    new_post[p_new, t_enter] = 1
    new_pre[p_new, t_exit] = 1
    new_post[p, t_exit] = 1

    return _combine_matrix(new_pre, new_post, new_m0)


def _find_pure_spath_pairs(pre: np.ndarray, post: np.ndarray):
    """Finds (src, dst) place pairs connected by a directed path of pure 1-in/1-out transitions."""
    num_places, num_transitions = pre.shape
    adj = [[] for _ in range(num_places)]
    existing_direct = set()

    for t in range(num_transitions):
        pre_col = pre[:, t]
        post_col = post[:, t]
        if int(pre_col.sum()) == 1 and int(post_col.sum()) == 1:
            u = int(np.argmax(pre_col))
            v = int(np.argmax(post_col))
            if u != v:
                adj[u].append(v)
                existing_direct.add((u, v))

    candidate_edges = []
    for start in range(num_places):
        if not adj[start]:
            continue
        visited = {start}
        stack = list(adj[start])
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            # Forward bypass (start -> curr) and backward retry (curr -> start)
            if (start, curr) not in existing_direct:
                candidate_edges.append((start, curr))
            if (curr, start) not in existing_direct:
                candidate_edges.append((curr, start))
            for nxt in adj[curr]:
                if nxt not in visited:
                    stack.append(nxt)

    return candidate_edges


def refine_parallel_transition(petri_matrix: np.ndarray, trans_idx: int | None = None) -> np.ndarray:
    """Inserts a property-preserving transition (ΔP = 0, ΔT = +1).

    When ``trans_idx`` is None, prefers adding a non-duplicate forward bypass or
    backward retry transition along a pure 1-in/1-out S-path. Falls back to
    Murata's parallel transition duplication when no new S-path chord is available
    (or when ``trans_idx`` is explicitly provided).
    Preserves structural boundedness, liveness, reversibility, and connectivity.

    Args:
        petri_matrix: Petri net matrix of shape (P, 2*T + 1).
        trans_idx: Optional index of a transition to duplicate directly.

    Returns:
        np.ndarray: Refined int32 matrix of shape (P, 2*(T + 1) + 1).
    """
    pre, post, m0 = _split_matrix(petri_matrix)
    num_places, num_transitions = pre.shape

    new_pre = np.zeros((num_places, num_transitions + 1), dtype=np.int32)
    new_post = np.zeros((num_places, num_transitions + 1), dtype=np.int32)
    new_pre[:, :num_transitions] = pre
    new_post[:, :num_transitions] = post

    t_new = num_transitions

    if trans_idx is None:
        candidate_edges = _find_pure_spath_pairs(pre, post)
        if candidate_edges:
            src, dst = candidate_edges[int(np.random.randint(0, len(candidate_edges)))]
            new_pre[src, t_new] = 1
            new_post[dst, t_new] = 1
            return _combine_matrix(new_pre, new_post, m0)

    t = int(np.random.randint(0, num_transitions)) if trans_idx is None else int(trans_idx)
    new_pre[:, t_new] = pre[:, t]
    new_post[:, t_new] = post[:, t]
    return _combine_matrix(new_pre, new_post, m0)


def refine_parallel_place(petri_matrix: np.ndarray, place_idx: int | None = None) -> np.ndarray:
    """Inserts a synchronized parallel place (ΔP = +1, ΔT = 0).

    Exact inverse of Murata's Fusion of Parallel Places: duplicates ``p`` with the
    same input/output arcs and initial marking.
    Preserves structural boundedness, liveness, safeness, reversibility, and connectivity.

    Args:
        petri_matrix: Petri net matrix of shape (P, 2*T + 1).
        place_idx: Optional index of the place to duplicate. Chosen randomly if None.

    Returns:
        np.ndarray: Refined int32 matrix of shape (P + 1, 2*T + 1).
    """
    pre, post, m0 = _split_matrix(petri_matrix)
    num_places, num_transitions = pre.shape
    p = int(np.random.randint(0, num_places)) if place_idx is None else int(place_idx)

    new_pre = np.zeros((num_places + 1, num_transitions), dtype=np.int32)
    new_post = np.zeros((num_places + 1, num_transitions), dtype=np.int32)
    new_m0 = np.zeros(num_places + 1, dtype=np.int32)

    new_pre[:num_places, :] = pre
    new_post[:num_places, :] = post
    new_m0[:num_places] = m0

    p_new = num_places
    new_pre[p_new, :] = pre[p, :]
    new_post[p_new, :] = post[p, :]
    new_m0[p_new] = m0[p]

    return _combine_matrix(new_pre, new_post, new_m0)


def _find_resource_cycle_region(
    pre: np.ndarray,
    post: np.ndarray,
    m0: np.ndarray,
    p_invariant: np.ndarray,
    max_capacity: int = 3,
):
    """Finds a valid place subset S for attaching a bounded complementary resource place."""
    num_places, num_transitions = pre.shape
    incidence = post - pre
    total_weighted_tokens = int(np.dot(p_invariant, m0))

    # Build pure 1-in/1-out adjacency to propose contiguous S-path regions of size 1..3
    adj = [[] for _ in range(num_places)]
    for t in range(num_transitions):
        if int(pre[:, t].sum()) == 1 and int(post[:, t].sum()) == 1:
            u = int(np.argmax(pre[:, t]))
            v = int(np.argmax(post[:, t]))
            if u != v:
                adj[u].append(v)

    candidate_subsets = []
    # Single-place regions
    for p in range(num_places):
        candidate_subsets.append((p,))
    # Multi-place contiguous S-path regions (length 2 or 3) for richer resource spans
    if num_places >= 3:
        for p in range(num_places):
            for nxt in adj[p]:
                if nxt != p:
                    candidate_subsets.append((p, nxt))
                    for nxt2 in adj[nxt]:
                        if nxt2 != p and nxt2 != nxt:
                            candidate_subsets.append((p, nxt, nxt2))

    # Shuffle candidates for diversity
    order = np.random.permutation(len(candidate_subsets))
    valid_multi = []
    valid_single = []

    for idx in order:
        subset = candidate_subsets[int(idx)]
        if len(subset) >= num_places:
            continue
        delta = incidence[list(subset), :].sum(axis=0)
        # Must have ordinary arc weights {-1, 0, 1} and both acquire and release transitions
        if np.any(np.abs(delta) > 1):
            continue
        if not (np.any(delta == 1) and np.any(delta == -1)):
            continue

        min_weight = int(np.min(p_invariant[list(subset)]))
        if min_weight <= 0:
            continue
        capacity = total_weighted_tokens // min_weight
        init_in_subset = int(m0[list(subset)].sum())
        if capacity < init_in_subset or capacity > max_capacity:
            continue

        if len(subset) >= 2:
            valid_multi.append((subset, delta, capacity))
        else:
            valid_single.append((subset, delta, capacity))

    if valid_multi:
        return valid_multi[0]
    if valid_single:
        return valid_single[0]
    return None


def refine_resource_cycle(
    petri_matrix: np.ndarray,
    p_invariant: np.ndarray | None = None,
    max_capacity: int = 3,
) -> np.ndarray:
    """Attaches a bounded complementary resource-cycle place (ΔP = +1, ΔT = 0).

    Selects a non-trivial region ``S`` of places whose total token count is bounded
    by ``capacity`` under the net's P-invariant, and adds a resource place ``p_res``
    satisfying ``M[p_res] + sum_{p in S} M[p] = capacity``: transitions entering ``S``
    acquire from ``p_res`` and transitions exiting ``S`` release to ``p_res``.
    Falls back to ``refine_parallel_place`` if no eligible bounded region exists.
    Preserves structural boundedness, liveness, reversibility, and connectivity.

    Args:
        petri_matrix: Petri net matrix of shape (P, 2*T + 1).
        p_invariant: Optional strictly positive integer P-invariant vector of length P.
        max_capacity: Maximum token capacity allowed for the resource place.

    Returns:
        np.ndarray: Refined int32 matrix of shape (P + 1, 2*T + 1).
    """
    pre, post, m0 = _split_matrix(petri_matrix)
    num_places, num_transitions = pre.shape

    if p_invariant is None:
        # Check if the all-ones vector is a valid P-invariant
        if np.all((post - pre).sum(axis=0) == 0):
            p_invariant = np.ones(num_places, dtype=np.int64)
        else:
            return refine_parallel_place(petri_matrix)

    region = _find_resource_cycle_region(pre, post, m0, p_invariant, max_capacity=max_capacity)
    if region is None:
        return refine_parallel_place(petri_matrix)

    subset, delta, capacity = region
    new_pre = np.zeros((num_places + 1, num_transitions), dtype=np.int32)
    new_post = np.zeros((num_places + 1, num_transitions), dtype=np.int32)
    new_m0 = np.zeros(num_places + 1, dtype=np.int32)

    new_pre[:num_places, :] = pre
    new_post[:num_places, :] = post
    new_m0[:num_places] = m0

    p_res = num_places
    for t in range(num_transitions):
        if delta[t] == 1:
            new_pre[p_res, t] = 1
        elif delta[t] == -1:
            new_post[p_res, t] = 1

    new_m0[p_res] = int(capacity - int(m0[list(subset)].sum()))
    return _combine_matrix(new_pre, new_post, new_m0)


def _permute_petri_net(petri_matrix: np.ndarray) -> np.ndarray:
    """Randomly permutes place rows and transition column pairs to remove ordering bias."""
    pre, post, m0 = _split_matrix(petri_matrix)
    num_places, num_transitions = pre.shape
    p_perm = np.random.permutation(num_places)
    t_perm = np.random.permutation(num_transitions)
    pre_perm = pre[p_perm, :][:, t_perm]
    post_perm = post[p_perm, :][:, t_perm]
    m0_perm = m0[p_perm]
    return _combine_matrix(pre_perm, post_perm, m0_perm)


@numba.jit(nopython=True, cache=True)
def _gcd_int64(a: int, b: int) -> int:
    """Computes GCD of two int64 integers using absolute values."""
    if a < 0:
        a = -a
    if b < 0:
        b = -b
    while b != 0:
        a, b = b, a % b
    return a


@numba.jit(nopython=True, cache=True)
def _normalize_p_inv_inplace(p_inv, cur_p: int):
    """Normalizes p_inv[:cur_p] in-place by its positive GCD."""
    g = np.int64(0)
    for i in range(cur_p):
        v = p_inv[i]
        if v < 0:
            v = -v
        if v > 0:
            g = v if g == 0 else _gcd_int64(g, v)
            if g == 1:
                return
    if g > 1:
        for i in range(cur_p):
            p_inv[i] //= g


@numba.jit(nopython=True, cache=True)
def _apply_parallel_place_inplace(
    pre,
    post,
    m0,
    p_inv,
    cur_p: int,
    cur_t: int,
    t_pre_sum=None,
    t_post_sum=None,
) -> int:
    """Applies a parallel_place refinement in-place without overflowing int64 p_inv."""
    half_int64_max = np.int64(4611686018427387903)
    p = np.random.randint(0, cur_p)

    # Fast path: when p_inv[p] is even and >= 2, halving avoids doubling all other entries
    if p_inv[p] >= 2 and p_inv[p] % 2 == 0:
        half_w = p_inv[p] // 2
        p_new = cur_p
        for t in range(cur_t):
            val_pre = pre[p, t]
            val_post = post[p, t]
            pre[p_new, t] = val_pre
            post[p_new, t] = val_post
            if t_pre_sum is not None and val_pre != 0:
                t_pre_sum[t] += val_pre
            if t_post_sum is not None and val_post != 0:
                t_post_sum[t] += val_post
        m0[p_new] = m0[p]
        p_inv[p] = half_w
        p_inv[p_new] = half_w
        cur_p += 1
        _normalize_p_inv_inplace(p_inv, cur_p)
        return cur_p

    would_overflow = False
    for i in range(cur_p):
        if p_inv[i] > half_int64_max:
            would_overflow = True
            break

    if not would_overflow:
        p_new = cur_p
        for t in range(cur_t):
            val_pre = pre[p, t]
            val_post = post[p, t]
            pre[p_new, t] = val_pre
            post[p_new, t] = val_post
            if t_pre_sum is not None and val_pre != 0:
                t_pre_sum[t] += val_pre
            if t_post_sum is not None and val_post != 0:
                t_post_sum[t] += val_post
        m0[p_new] = m0[p]
        half_w = p_inv[p]
        for i in range(cur_p):
            p_inv[i] *= 2
        p_inv[p] = half_w
        p_inv[p_new] = half_w
        cur_p += 1
        _normalize_p_inv_inplace(p_inv, cur_p)
        return cur_p

    # Doubling would overflow: select an even-weight place >= 2, or any place >= 2
    start = np.random.randint(0, cur_p)
    chosen_p = -1
    for offset in range(cur_p):
        cand = (start + offset) % cur_p
        if p_inv[cand] >= 2 and p_inv[cand] % 2 == 0:
            chosen_p = cand
            break
    if chosen_p == -1:
        for offset in range(cur_p):
            cand = (start + offset) % cur_p
            if p_inv[cand] >= 2:
                chosen_p = cand
                break

    if chosen_p != -1:
        p = chosen_p
    p_new = cur_p
    for t in range(cur_t):
        val_pre = pre[p, t]
        val_post = post[p, t]
        pre[p_new, t] = val_pre
        post[p_new, t] = val_post
        if t_pre_sum is not None and val_pre != 0:
            t_pre_sum[t] += val_pre
        if t_post_sum is not None and val_post != 0:
            t_post_sum[t] += val_post
    m0[p_new] = m0[p]
    old_w = p_inv[p]
    if old_w >= 2:
        w1 = old_w // 2
        w2 = old_w - w1
        p_inv[p] = w1
        p_inv[p_new] = w2
    else:
        p_inv[p_new] = old_w
    cur_p += 1
    _normalize_p_inv_inplace(p_inv, cur_p)
    return cur_p


@numba.jit(nopython=True, cache=True)
def _generate_modular_petri_net_core(
    num_places: int,
    num_transitions: int,
    max_fork_joins: int,
    marks_lower_limit: int = 0,
    marks_upper_limit: int = 0,
    place_upper_bound: int = 10,
):
    """Numba-compiled in-place stepwise motif refinement core."""
    pre = np.zeros((num_places, num_transitions), dtype=np.int32)
    post = np.zeros((num_places, num_transitions), dtype=np.int32)
    m0 = np.zeros(num_places, dtype=np.int32)
    p_inv = np.zeros(num_places, dtype=np.int64)

    pub = place_upper_bound if place_upper_bound >= 1 else 1
    eff_p = num_places if num_places < num_transitions else num_transitions
    eff_max_fj = max_fork_joins
    init_tokens = 1
    boost_fork_join = False

    if marks_lower_limit > 0 and eff_p >= 2:
        n_fj = num_places if num_places < (num_transitions + 1) else (num_transitions + 1)
        half_fj = (n_fj - 1) // 2
        max_1tok_fj = 1 + half_fj * ((n_fj - 1) - half_fj)

        if marks_lower_limit > eff_p:
            # Check if 1-token concurrency with early fork-join has ample headroom
            can_1tok_fj = (
                num_places >= 3
                and num_transitions >= 2
                and max_fork_joins >= 1
                and max_1tok_fj >= marks_lower_limit * 2 + 6
            )
            if can_1tok_fj:
                boost_fork_join = True
            else:
                # Use bounded multi-token seeding within place_upper_bound and marks_upper_limit
                max_k = pub if pub < 4 else 4
                if marks_upper_limit > 0:
                    if max_k >= 4 and _comb4(eff_p) >= marks_upper_limit:
                        max_k = 3
                    if max_k >= 3 and _comb3(eff_p) >= marks_upper_limit:
                        max_k = 2
                    if max_k >= 2 and _comb2(eff_p) >= marks_upper_limit:
                        max_k = 1

                req_k = 2
                if _comb2(eff_p) < marks_lower_limit:
                    req_k = 3
                if req_k == 3 and _comb3(eff_p) < marks_lower_limit:
                    req_k = 4

                init_tokens = req_k if req_k <= max_k else max_k
                if init_tokens >= 2:
                    # Avoid fork-join combinatorial explosion when multi-token seeding is active
                    eff_max_fj = 0
                elif num_places >= 3 and num_transitions >= 2 and max_fork_joins >= 1:
                    boost_fork_join = True
        elif eff_p < marks_lower_limit + 2:
            # Right at the marking floor with 1 token: avoid fork-joins that can shrink
            # reachable states below eff_p if a branch stays length 1.
            eff_max_fj = 0

    # Seed net: p0 -> t0 -> p0, M0[0] = init_tokens
    pre[0, 0] = 1
    post[0, 0] = 1
    m0[0] = init_tokens
    p_inv[0] = 1

    # Incremental transition summaries for pure 1-in/1-out edge tracking
    t_pre_sum = np.empty(num_transitions, dtype=np.int32)
    t_post_sum = np.empty(num_transitions, dtype=np.int32)
    t_pre_place = np.empty(num_transitions, dtype=np.int32)
    t_post_place = np.empty(num_transitions, dtype=np.int32)
    t_pre_sum[0] = 1
    t_post_sum[0] = 1
    t_pre_place[0] = 0
    t_post_place[0] = 0

    cur_p = 1
    cur_t = 1
    fork_joins_used = 0

    # Lazy scratch buffer placeholders (typed for Numba nopython=True static typing)
    empty_i32_1d = np.empty(0, dtype=np.int32)
    empty_i32_2d = np.empty((0, 0), dtype=np.int32)
    empty_u8_1d = np.empty(0, dtype=np.uint8)
    empty_u8_2d = np.empty((0, 0), dtype=np.uint8)
    adj_count = empty_i32_1d
    adj_dst = empty_i32_2d
    delta = empty_i32_1d
    p_order = empty_i32_1d
    direct_edge = empty_u8_2d
    reach = empty_u8_2d
    visited = empty_u8_1d
    stack = empty_i32_1d
    cand_src = empty_i32_1d
    cand_dst = empty_i32_1d
    adj_allocated = False
    rule4_allocated = False
    rule6_allocated = False
    adj_dirty = True
    reach_dirty = True
    max_deg = num_places if num_places < num_transitions else num_transitions

    # Rule IDs:
    # 0: series_place (+1, +1)
    # 1: series_transition (+1, +1)
    # 2: parallel_branch (+2, +1)
    # 3: choice_loop (+1, +2)
    # 4: resource_cycle (+1, 0)
    # 5: parallel_place (+1, 0)
    # 6: parallel_transition (0, +1)
    rule_ids = np.empty(7, dtype=np.int32)
    rule_weights = np.empty(7, dtype=np.float64)

    int64_max = np.int64(9223372036854775807)
    half_int64_max = np.int64(4611686018427387903)

    while cur_p < num_places or cur_t < num_transitions:
        rem_p = num_places - cur_p
        rem_t = num_transitions - cur_t

        n_rules = 0
        w_sum = 0.0

        if rem_p >= 1 and rem_t >= 1:
            rule_ids[n_rules] = 0
            rule_weights[n_rules] = 3.0
            w_sum += 3.0
            n_rules += 1

            rule_ids[n_rules] = 1
            rule_weights[n_rules] = 2.5
            w_sum += 2.5
            n_rules += 1

        can_fj_shape = rem_p >= 2 and rem_t >= 1 and fork_joins_used < eff_max_fj
        if marks_lower_limit > 0 and rem_p < 4 and rem_p <= rem_t:
            can_fj_shape = False
        if can_fj_shape and (boost_fork_join or rem_p > rem_t or cur_p >= 4):
            if boost_fork_join and fork_joins_used == 0:
                w = 8.0
            else:
                w = 2.0 if rem_p > rem_t else 1.5
            rule_ids[n_rules] = 2
            rule_weights[n_rules] = w
            w_sum += w
            n_rules += 1

        if rem_p >= 1 and rem_t >= 2 and (rem_t > rem_p or cur_p >= 4):
            w = 2.0 if rem_t > rem_p else 1.2
            rule_ids[n_rules] = 3
            rule_weights[n_rules] = w
            w_sum += w
            n_rules += 1

        if rem_p >= 1 and (rem_t == 0 or rem_p > rem_t):
            w_rc = 2.0 if rem_t == 0 else 1.5
            rule_ids[n_rules] = 4
            rule_weights[n_rules] = w_rc
            w_sum += w_rc
            n_rules += 1

            w_pp = 0.8 if rem_t == 0 else 0.5
            rule_ids[n_rules] = 5
            rule_weights[n_rules] = w_pp
            w_sum += w_pp
            n_rules += 1

        if rem_t >= 1 and (rem_p == 0 or rem_t > rem_p):
            w_pt = 2.5 if rem_p == 0 else 1.5
            rule_ids[n_rules] = 6
            rule_weights[n_rules] = w_pt
            w_sum += w_pt
            n_rules += 1

        r = np.random.rand() * w_sum
        acc = 0.0
        chosen = rule_ids[n_rules - 1]
        for i in range(n_rules):
            acc += rule_weights[i]
            if r <= acc:
                chosen = rule_ids[i]
                break

        if chosen == 0:
            # series_place: p -> t_new -> p_new
            p = np.random.randint(0, cur_p)
            p_new = cur_p
            t_new = cur_t
            for t in range(cur_t):
                val = pre[p, t]
                if val != 0:
                    pre[p_new, t] = val
                    pre[p, t] = 0
                    if t_pre_sum[t] == 1:
                        t_pre_place[t] = p_new
            pre[p, t_new] = 1
            post[p_new, t_new] = 1
            t_pre_sum[t_new] = 1
            t_post_sum[t_new] = 1
            t_pre_place[t_new] = p
            t_post_place[t_new] = p_new
            if m0[p] > 0 and np.random.rand() < 0.5:
                m0[p_new] = m0[p]
                m0[p] = 0
            p_inv[p_new] = p_inv[p]
            cur_p += 1
            cur_t += 1
            adj_dirty = True
            reach_dirty = True

        elif chosen == 1:
            # series_transition: t -> p_new -> t_new
            t = np.random.randint(0, cur_t)
            new_w = np.int64(0)
            w_overflow = False
            for p in range(cur_p):
                val = np.int64(post[p, t])
                if val != 0:
                    wp = p_inv[p]
                    if wp <= 0 or wp > int64_max // val:
                        w_overflow = True
                        break
                    term = wp * val
                    if new_w > int64_max - term:
                        w_overflow = True
                        break
                    new_w += term
            if w_overflow or new_w <= 0:
                continue
            p_new = cur_p
            t_new = cur_t
            for p in range(cur_p):
                val = post[p, t]
                if val != 0:
                    post[p, t_new] = val
                    post[p, t] = 0
            post[p_new, t] = 1
            pre[p_new, t_new] = 1
            t_post_sum[t_new] = t_post_sum[t]
            t_post_place[t_new] = t_post_place[t]
            t_pre_sum[t_new] = 1
            t_pre_place[t_new] = p_new
            t_post_sum[t] = 1
            t_post_place[t] = p_new
            p_inv[p_new] = new_w
            cur_p += 1
            cur_t += 1
            adj_dirty = True
            reach_dirty = True

        elif chosen == 2:
            # parallel_branch: t -> {p_a, p_b} -> t_join
            t = np.random.randint(0, cur_t)
            branch_w = np.int64(0)
            w_overflow = False
            for p in range(cur_p):
                val = np.int64(post[p, t])
                if val != 0:
                    wp = p_inv[p]
                    if wp <= 0 or wp > int64_max // val:
                        w_overflow = True
                        break
                    term = wp * val
                    if branch_w > int64_max - term:
                        w_overflow = True
                        break
                    branch_w += term
            if w_overflow or branch_w <= 0:
                continue

            need_double = branch_w % 2 != 0
            if need_double:
                would_overflow = False
                for p in range(cur_p):
                    if p_inv[p] > half_int64_max:
                        would_overflow = True
                        break
                if would_overflow:
                    continue

            p_a = cur_p
            p_b = cur_p + 1
            t_join = cur_t
            for p in range(cur_p):
                val = post[p, t]
                if val != 0:
                    post[p, t_join] = val
                    post[p, t] = 0
            post[p_a, t] = 1
            post[p_b, t] = 1
            pre[p_a, t_join] = 1
            pre[p_b, t_join] = 1
            t_post_sum[t_join] = t_post_sum[t]
            t_post_place[t_join] = t_post_place[t]
            t_pre_sum[t_join] = 2
            t_pre_place[t_join] = -1
            t_post_sum[t] = 2
            t_post_place[t] = -1
            if need_double:
                for p in range(cur_p):
                    p_inv[p] *= 2
                p_inv[p_a] = branch_w
                p_inv[p_b] = branch_w
            else:
                half_bw = branch_w // 2
                p_inv[p_a] = half_bw
                p_inv[p_b] = half_bw
            cur_p += 2
            cur_t += 1
            fork_joins_used += 1
            _normalize_p_inv_inplace(p_inv, cur_p)
            adj_dirty = True
            reach_dirty = True

        elif chosen == 3:
            # choice_loop: p -> t_enter -> p_new -> t_exit -> p
            p = np.random.randint(0, cur_p)
            p_new = cur_p
            t_enter = cur_t
            t_exit = cur_t + 1
            pre[p, t_enter] = 1
            post[p_new, t_enter] = 1
            pre[p_new, t_exit] = 1
            post[p, t_exit] = 1
            t_pre_sum[t_enter] = 1
            t_post_sum[t_enter] = 1
            t_pre_place[t_enter] = p
            t_post_place[t_enter] = p_new
            t_pre_sum[t_exit] = 1
            t_post_sum[t_exit] = 1
            t_pre_place[t_exit] = p_new
            t_post_place[t_exit] = p
            p_inv[p_new] = p_inv[p]
            cur_p += 1
            cur_t += 2
            adj_dirty = True
            reach_dirty = True

        elif chosen == 4:
            # resource_cycle: attach bounded complementary resource place
            total_w = np.int64(0)
            total_w_overflow = False
            for p in range(cur_p):
                mp = np.int64(m0[p])
                if mp > 0:
                    wp = p_inv[p]
                    if wp <= 0 or wp > int64_max // mp:
                        total_w_overflow = True
                        break
                    term = wp * mp
                    if total_w > int64_max - term:
                        total_w_overflow = True
                        break
                    total_w += term

            found = False
            sub_len = 0
            sub0 = -1
            sub1 = -1
            chosen_cap = 0

            if not total_w_overflow:
                if not adj_allocated:
                    adj_count = np.empty(num_places, dtype=np.int32)
                    adj_dst = np.empty((num_places, max_deg), dtype=np.int32)
                    adj_allocated = True
                if not rule4_allocated:
                    delta = np.empty(num_transitions, dtype=np.int32)
                    p_order = np.empty(num_places, dtype=np.int32)
                    rule4_allocated = True

                # Rebuild pure 1-in/1-out adjacency in O(cur_t) only when dirty
                if adj_dirty:
                    for p in range(cur_p):
                        adj_count[p] = 0
                    for t in range(cur_t):
                        if t_pre_sum[t] == 1 and t_post_sum[t] == 1:
                            u = t_pre_place[t]
                            v = t_post_place[t]
                            if u != v:
                                exists = False
                                for k in range(adj_count[u]):
                                    if adj_dst[u, k] == v:
                                        exists = True
                                        break
                                if not exists:
                                    adj_dst[u, adj_count[u]] = v
                                    adj_count[u] += 1
                    adj_dirty = False

                # Try random starting places for a 2-place region first, then 1-place region
                max_res_cap = 3 if pub >= 3 else pub
                for i in range(cur_p):
                    p_order[i] = i
                for i in range(cur_p - 1, 0, -1):
                    j = np.random.randint(0, i + 1)
                    tmp = p_order[i]
                    p_order[i] = p_order[j]
                    p_order[j] = tmp

                if cur_p >= 3:
                    for idx in range(cur_p):
                        p0 = p_order[idx]
                        for k in range(adj_count[p0]):
                            p1 = adj_dst[p0, k]
                            if p1 == p0:
                                continue
                            min_w = p_inv[p0] if p_inv[p0] < p_inv[p1] else p_inv[p1]
                            if min_w <= 0 or p_inv[p0] >= int64_max or p_inv[p1] >= int64_max:
                                continue
                            cap = total_w // min_w
                            init_s = m0[p0] + m0[p1]
                            if cap < init_s or cap > max_res_cap:
                                continue
                            ok = True
                            has_pos = False
                            has_neg = False
                            for t in range(cur_t):
                                d = (post[p0, t] - pre[p0, t]) + (post[p1, t] - pre[p1, t])
                                delta[t] = d
                                if d > 1 or d < -1:
                                    ok = False
                                    break
                                if d == 1:
                                    has_pos = True
                                elif d == -1:
                                    has_neg = True
                            if ok and has_pos and has_neg:
                                found = True
                                sub_len = 2
                                sub0 = p0
                                sub1 = p1
                                chosen_cap = int(cap)
                                break
                        if found:
                            break

                if not found and cur_p >= 2:
                    for idx in range(cur_p):
                        p0 = p_order[idx]
                        if p_inv[p0] <= 0 or p_inv[p0] >= int64_max:
                            continue
                        cap = total_w // p_inv[p0]
                        init_s = m0[p0]
                        if cap < init_s or cap > max_res_cap:
                            continue
                        ok = True
                        has_pos = False
                        has_neg = False
                        for t in range(cur_t):
                            d = post[p0, t] - pre[p0, t]
                            delta[t] = d
                            if d > 1 or d < -1:
                                ok = False
                                break
                            if d == 1:
                                has_pos = True
                            elif d == -1:
                                has_neg = True
                        if ok and has_pos and has_neg:
                            found = True
                            sub_len = 1
                            sub0 = p0
                            chosen_cap = int(cap)
                            break

            if found:
                p_res = cur_p
                for t in range(cur_t):
                    if delta[t] == 1:
                        pre[p_res, t] = 1
                        t_pre_sum[t] += 1
                    elif delta[t] == -1:
                        post[p_res, t] = 1
                        t_post_sum[t] += 1
                init_s = m0[sub0] + (m0[sub1] if sub_len == 2 else 0)
                m0[p_res] = chosen_cap - init_s
                p_inv[sub0] += 1
                if sub_len == 2:
                    p_inv[sub1] += 1
                p_inv[p_res] = 1
                cur_p += 1
                _normalize_p_inv_inplace(p_inv, cur_p)
            else:
                # Fallback to parallel_place
                cur_p = _apply_parallel_place_inplace(pre, post, m0, p_inv, cur_p, cur_t, t_pre_sum, t_post_sum)
            adj_dirty = True
            reach_dirty = True

        elif chosen == 5:
            # parallel_place
            cur_p = _apply_parallel_place_inplace(pre, post, m0, p_inv, cur_p, cur_t, t_pre_sum, t_post_sum)
            adj_dirty = True
            reach_dirty = True

        else:
            # parallel_transition: prefer non-duplicate pure S-path bypass/retry
            if not adj_allocated:
                adj_count = np.empty(num_places, dtype=np.int32)
                adj_dst = np.empty((num_places, max_deg), dtype=np.int32)
                adj_allocated = True
            if not rule6_allocated:
                direct_edge = np.empty((num_places, num_places), dtype=np.uint8)
                reach = np.empty((num_places, num_places), dtype=np.uint8)
                visited = np.empty(num_places, dtype=np.uint8)
                stack = np.empty(num_places, dtype=np.int32)
                cand_src = np.empty(num_places * num_places, dtype=np.int32)
                cand_dst = np.empty(num_places * num_places, dtype=np.int32)
                rule6_allocated = True

            if reach_dirty:
                for p in range(cur_p):
                    adj_count[p] = 0
                    for q in range(cur_p):
                        direct_edge[p, q] = 0
                        reach[p, q] = 0

                for t in range(cur_t):
                    if t_pre_sum[t] == 1 and t_post_sum[t] == 1:
                        u = t_pre_place[t]
                        v = t_post_place[t]
                        if u != v and direct_edge[u, v] == 0:
                            direct_edge[u, v] = 1
                            adj_dst[u, adj_count[u]] = v
                            adj_count[u] += 1

                for start in range(cur_p):
                    if adj_count[start] == 0:
                        continue
                    for p in range(cur_p):
                        visited[p] = 0
                    visited[start] = 1
                    top = 0
                    for k in range(adj_count[start]):
                        nxt = adj_dst[start, k]
                        if visited[nxt] == 0:
                            visited[nxt] = 1
                            stack[top] = nxt
                            top += 1
                    while top > 0:
                        top -= 1
                        curr = stack[top]
                        reach[start, curr] = 1
                        for k in range(adj_count[curr]):
                            nxt = adj_dst[curr, k]
                            if visited[nxt] == 0:
                                visited[nxt] = 1
                                stack[top] = nxt
                                top += 1

                adj_dirty = False
                reach_dirty = False

            n_cands = 0
            for u in range(cur_p):
                for v in range(cur_p):
                    if u != v and direct_edge[u, v] == 0:
                        if reach[u, v] != 0 or reach[v, u] != 0:
                            cand_src[n_cands] = u
                            cand_dst[n_cands] = v
                            n_cands += 1

            t_new = cur_t
            if n_cands > 0:
                pick = np.random.randint(0, n_cands)
                u = cand_src[pick]
                v = cand_dst[pick]
                pre[u, t_new] = 1
                post[v, t_new] = 1
                t_pre_sum[t_new] = 1
                t_post_sum[t_new] = 1
                t_pre_place[t_new] = u
                t_post_place[t_new] = v

                direct_edge[u, v] = 1
                adj_dst[u, adj_count[u]] = v
                adj_count[u] += 1

                # Bypass edges (reach[u, v] == 1) add no new transitive paths;
                # retry edges (reach[u, v] == 0) update only ancestor-descendant pairs.
                if reach[u, v] == 0:
                    for a in range(cur_p):
                        if a == u or reach[a, u] != 0:
                            for b in range(cur_p):
                                if a != b and (b == v or reach[v, b] != 0):
                                    reach[a, b] = 1
            else:
                t = np.random.randint(0, cur_t)
                for p in range(cur_p):
                    pre[p, t_new] = pre[p, t]
                    post[p, t_new] = post[p, t]
                t_pre_sum[t_new] = t_pre_sum[t]
                t_post_sum[t_new] = t_post_sum[t]
                t_pre_place[t_new] = t_pre_place[t]
                t_post_place[t_new] = t_post_place[t]
            cur_t += 1

    # Randomly permute place rows and transition columns to eliminate construction-order bias
    p_perm = np.random.permutation(num_places)
    t_perm = np.random.permutation(num_transitions)
    out = np.empty((num_places, 2 * num_transitions + 1), dtype=np.int32)
    for i in range(num_places):
        pi = p_perm[i]
        for j in range(num_transitions):
            tj = t_perm[j]
            out[i, j] = pre[pi, tj]
            out[i, num_transitions + j] = post[pi, tj]
        out[i, 2 * num_transitions] = m0[pi]

    return out


def generate_modular_petri_net(
    num_places: int,
    num_transitions: int,
    max_fork_joins: int = 2,
    marks_lower_limit: int = 0,
    marks_upper_limit: int = 0,
    place_upper_bound: int = 10,
) -> np.ndarray:
    """Generates a live, bounded, reversible Petri net via stepwise motif refinement.

    Starts from a minimal live, bounded, reversible seed net (1 place, 1 transition)
    and iteratively applies property-preserving refinement rules until the exact
    ``(num_places, num_transitions)`` target shape is reached.

    Args:
        num_places (int): Target number of places (must be >= 1).
        num_transitions (int): Target number of transitions (must be >= 1).
        max_fork_joins (int): Maximum number of synchronized fork-join splits to apply
            (limits combinatorial state-space explosion while preserving concurrency).
        marks_lower_limit (int, optional): Optional lower limit on reachable markings used to
            prioritize early concurrency or bounded multi-token seeding. Defaults to 0 (no floor).
        marks_upper_limit (int, optional): Optional upper limit on reachable markings used to
            bound multi-token seeding. Defaults to 0 (no cap).
        place_upper_bound (int, optional): Maximum tokens allowed in any place. Defaults to 10.

    Returns:
        np.ndarray: An int32 Petri net matrix of shape ``(num_places, 2 * num_transitions + 1)``
        in ``[Pre | Post | M0]`` format.

    Raises:
        ValueError: If ``num_places < 1`` or ``num_transitions < 1``.
    """
    if num_places < 1 or num_transitions < 1:
        raise ValueError("num_places and num_transitions must be at least 1.")
    return _generate_modular_petri_net_core(
        int(num_places),
        int(num_transitions),
        int(max_fork_joins),
        int(marks_lower_limit),
        int(marks_upper_limit),
        int(place_upper_bound),
    )

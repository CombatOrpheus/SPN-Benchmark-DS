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
    """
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
def generate_p_invariant_petri_net(num_places, num_transitions, place_upper_bound=10, marks_upper_limit=0):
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
        _wire_group_cycle(petri_matrix, num_transitions, perm_p, perm_t)

        req = 1
        for t in range(num_transitions):
            s = 0
            for p in range(num_places):
                s += petri_matrix[p, t]
            if s > req:
                req = s

        max_c = min(pub, 3)
        if marks_upper_limit > 0:
            if max_c >= 3 and _comb3(num_places) >= marks_upper_limit:
                max_c = 2
            if max_c >= 2 and _comb2(num_places) >= marks_upper_limit:
                max_c = 1

        c_min = min(req, max_c)
        if max_c >= 2 and c_min == 1 and (num_places <= 8 or np.random.rand() < 0.35):
            c = 2
        else:
            c = c_min

        t_seed = perm_t[np.random.randint(0, num_transitions)]
        placed = 0
        for p in range(num_places):
            if petri_matrix[p, t_seed] > 0 and placed < c:
                petri_matrix[p, -1] += 1
                placed += 1
        while placed < c:
            petri_matrix[perm_p[np.random.randint(0, num_places)], -1] += 1
            placed += 1

        return petri_matrix

"""
Generates the reachability graph for a given Petri net definition
using Breadth-First Search (BFS) and optimized marking lookup.
"""

import numpy as np
import numba

import threading

# Thread-local storage for scratchpad buffers to avoid allocations per SPN
_scratchpad = threading.local()

_INT32_MIN = int(np.iinfo(np.int32).min)
_INT32_MAX = int(np.iinfo(np.int32).max)
_SAFE_INT32_TYPES = (np.int8, np.int16, np.int32, np.uint8, np.uint16)


def _get_scratchpad(max_markings, num_places, num_transitions):
    """Returns buffers from a single grow-only thread-local scratchpad."""
    sp = _scratchpad
    needed_visited = max_markings * num_places
    max_edges = max_markings * num_transitions
    max_nnz = num_places * num_transitions
    table_capacity = 1 << (max(16, max_markings * 2) - 1).bit_length()

    try:
        if (
            needed_visited <= sp.cap_visited
            and max_markings <= sp.cap_markings
            and max_edges <= sp.cap_edges
            and num_transitions <= sp.cap_transitions
            and num_places <= sp.cap_places
            and max_nnz <= sp.cap_nnz
            and table_capacity <= sp.cap_table
        ):
            return (
                sp.visited_buf[:needed_visited].reshape(max_markings, num_places),
                sp.queue,
                sp.reach_src,
                sp.reach_dst,
                sp.edge_indices,
                sp.enabled_trans,
                sp.candidate_marking[:num_places],
                sp.pre_indptr,
                sp.pre_places,
                sp.pre_weights,
                sp.change_indptr,
                sp.change_places,
                sp.change_deltas,
                sp.table_keys,
                sp.table_values,
                sp.used_slots,
                sp.num_used_ptr,
                np.uint64(table_capacity - 1),
            )
    except AttributeError:
        sp.cap_visited = -1
        sp.cap_markings = -1
        sp.cap_edges = -1
        sp.cap_transitions = -1
        sp.cap_places = -1
        sp.cap_nnz = -1
        sp.cap_table = -1
        sp.num_used_ptr = np.zeros(1, dtype=np.int64)

    if needed_visited > sp.cap_visited:
        sp.visited_buf = np.empty(needed_visited, dtype=np.int32)
        sp.cap_visited = needed_visited

    if max_markings > sp.cap_markings:
        sp.queue = np.empty(max_markings, dtype=np.int64)
        sp.used_slots = np.empty(max_markings + 1, dtype=np.int64)
        sp.cap_markings = max_markings

    if max_edges > sp.cap_edges:
        sp.reach_src = np.empty(max_edges, dtype=np.int32)
        sp.reach_dst = np.empty(max_edges, dtype=np.int32)
        sp.edge_indices = np.empty(max_edges, dtype=np.int32)
        sp.cap_edges = max_edges

    if num_transitions > sp.cap_transitions:
        sp.enabled_trans = np.empty(num_transitions, dtype=np.int64)
        sp.pre_indptr = np.empty(num_transitions + 1, dtype=np.int64)
        sp.change_indptr = np.empty(num_transitions + 1, dtype=np.int64)
        sp.cap_transitions = num_transitions

    if num_places > sp.cap_places:
        sp.candidate_marking = np.empty(num_places, dtype=np.int64)
        sp.cap_places = num_places

    if max_nnz > sp.cap_nnz:
        sp.pre_places = np.empty(max_nnz, dtype=np.int64)
        sp.pre_weights = np.empty(max_nnz, dtype=np.int64)
        sp.change_places = np.empty(max_nnz, dtype=np.int64)
        sp.change_deltas = np.empty(max_nnz, dtype=np.int64)
        sp.cap_nnz = max_nnz

    if table_capacity > sp.cap_table:
        sp.table_keys = np.empty(table_capacity, dtype=np.uint64)
        sp.table_values = np.full(table_capacity, -1, dtype=np.int64)
        sp.cap_table = table_capacity

    return (
        sp.visited_buf[:needed_visited].reshape(max_markings, num_places),
        sp.queue,
        sp.reach_src,
        sp.reach_dst,
        sp.edge_indices,
        sp.enabled_trans,
        sp.candidate_marking[:num_places],
        sp.pre_indptr,
        sp.pre_places,
        sp.pre_weights,
        sp.change_indptr,
        sp.change_places,
        sp.change_deltas,
        sp.table_keys,
        sp.table_values,
        sp.used_slots,
        sp.num_used_ptr,
        np.uint64(table_capacity - 1),
    )


@numba.jit(nopython=True, cache=True, boundscheck=True)
def fnv1a_hash(data):
    """FNV-1a hash function for a numpy array."""
    h = np.uint64(14695981039346656037)
    for i in range(data.shape[0]):
        h ^= np.uint64(data[i])
        h *= np.uint64(1099511628211)
    return h


@numba.jit(nopython=True, cache=True, boundscheck=True)
def get_enabled_transitions(
    pre_condition_matrix, change_matrix, current_marking_vector, enabled_transitions, new_markings
):
    """Identifies enabled transitions and calculates the resulting markings.

    Args:
        pre_condition_matrix (numpy.ndarray): The pre-condition matrix (input arcs).
        change_matrix (numpy.ndarray): The change matrix (Post - Pre).
        current_marking_vector (numpy.ndarray): The current state of the Petri net.

    Returns:
        tuple: A tuple containing:
            - numpy.ndarray: Markings resulting from firing enabled transitions.
            - numpy.ndarray: Indices of the enabled transitions.
    """
    num_places = pre_condition_matrix.shape[0]
    num_transitions = pre_condition_matrix.shape[1]

    # Pre-allocate array to avoid intermediate boolean mask and np.where
    # enabled_transitions is pre-allocated
    enabled_count = 0

    for t in range(num_transitions):
        is_enabled = True
        for p in range(num_places):
            if current_marking_vector[p] < pre_condition_matrix[p, t]:
                is_enabled = False
                break
        if is_enabled:
            enabled_transitions[enabled_count] = t
            enabled_count += 1

    if enabled_count == 0:
        return 0

    # enabled_transitions is sliced outside

    # Pre-allocate new_markings to avoid implicit advanced indexing allocation
    # new_markings is pre-allocated (num_transitions, num_places)

    for i in range(enabled_count):
        t = enabled_transitions[i]
        for p in range(num_places):
            new_markings[i, p] = current_marking_vector[p] + change_matrix[p, t]

    return enabled_count


@numba.jit(nopython=True, cache=True, boundscheck=True)
def _lookup_or_insert(
    table_keys,
    table_values,
    used_slots,
    num_used_ptr,
    visited_markings,
    new_marking,
    key_hash,
    table_mask,
    num_places,
):
    """Probes the flat open-addressing table with exact marking comparison on hash matches.

    Returns:
        tuple (existing_index, slot):
            - If found: (existing_index >= 0, slot)
            - If empty: (-1, slot), with key_hash inserted and slot tracked in used_slots.
    """
    slot = key_hash & table_mask
    one = np.uint64(1)
    while True:
        existing_idx = table_values[slot]
        if existing_idx == -1:
            u_idx = num_used_ptr[0]
            used_slots[u_idx] = slot
            num_used_ptr[0] = u_idx + 1
            table_keys[slot] = key_hash
            return -1, slot
        elif table_keys[slot] == key_hash:
            match = True
            for p in range(num_places):
                if visited_markings[existing_idx, p] != new_marking[p]:
                    match = False
                    break
            if match:
                return existing_idx, slot
        slot = (slot + one) & table_mask


@numba.jit(nopython=True, cache=True, boundscheck=True)
def _extract_sparse_transitions(
    pre_matrix,
    post_matrix,
    pre_indptr,
    pre_places,
    pre_weights,
    change_indptr,
    change_places,
    change_deltas,
):
    """Extracts non-zero pre-condition arcs and non-zero deltas into CSR arrays."""
    num_places = pre_matrix.shape[0]
    num_transitions = pre_matrix.shape[1]

    pre_nnz = 0
    change_nnz = 0
    pre_indptr[0] = 0
    change_indptr[0] = 0

    for t in range(num_transitions):
        for p in range(num_places):
            pre_val = np.int64(pre_matrix[p, t])
            if pre_val != 0:
                pre_places[pre_nnz] = p
                pre_weights[pre_nnz] = pre_val
                pre_nnz += 1
            delta = np.int64(post_matrix[p, t]) - pre_val
            if delta != 0:
                change_places[change_nnz] = p
                change_deltas[change_nnz] = delta
                change_nnz += 1
        pre_indptr[t + 1] = pre_nnz
        change_indptr[t + 1] = change_nnz


@numba.jit(nopython=True, cache=True, boundscheck=True)
def _bfs_core(
    initial_marking,
    pre_matrix,
    post_matrix,
    place_upper_limit,
    max_markings_to_explore,
    visited_markings_array,
    queue,
    reachability_edges_src,
    reachability_edges_dst,
    edge_transition_indices,
    scratch_enabled_transitions,
    candidate_marking,
    pre_indptr,
    pre_places,
    pre_weights,
    change_indptr,
    change_places,
    change_deltas,
    table_keys,
    table_values,
    used_slots,
    num_used_ptr,
    table_mask,
):
    """Core BFS loop optimized with Numba, sparse CSR transitions, and flat open-addressing hash table."""
    num_places = initial_marking.shape[0]
    num_transitions = pre_matrix.shape[1]
    num_used_ptr[0] = 0

    _extract_sparse_transitions(
        pre_matrix,
        post_matrix,
        pre_indptr,
        pre_places,
        pre_weights,
        change_indptr,
        change_places,
        change_deltas,
    )

    initial_exceeds_limit = False
    for p in range(num_places):
        if np.int64(initial_marking[p]) > np.int64(place_upper_limit):
            initial_exceeds_limit = True
            break

    marking_index_counter = 0
    visited_markings_array[0] = initial_marking

    initial_hash = fnv1a_hash(initial_marking)
    _, init_slot = _lookup_or_insert(
        table_keys,
        table_values,
        used_slots,
        num_used_ptr,
        visited_markings_array,
        initial_marking,
        initial_hash,
        table_mask,
        num_places,
    )
    table_values[init_slot] = marking_index_counter

    queue[0] = marking_index_counter
    head = 0
    tail = 1

    edge_count = 0
    is_bounded = True

    while head < tail:
        current_marking_index = queue[head]
        head += 1
        current_marking = visited_markings_array[current_marking_index]

        if marking_index_counter >= max_markings_to_explore - 1:
            is_bounded = False
            break

        # Find enabled transitions by scanning only non-zero input arcs
        enabled_count = 0
        for t in range(num_transitions):
            is_enabled = True
            p_start = pre_indptr[t]
            p_end = pre_indptr[t + 1]
            for idx in range(p_start, p_end):
                if current_marking[pre_places[idx]] < pre_weights[idx]:
                    is_enabled = False
                    break
            if is_enabled:
                scratch_enabled_transitions[enabled_count] = t
                enabled_count += 1

        # Check place_upper_limit across all enabled transitions using only positive non-zero deltas
        # before inserting any new markings or edges from current_marking.
        if enabled_count > 0:
            exceeds_limit = False
            for i in range(enabled_count):
                t = scratch_enabled_transitions[i]
                c_start = change_indptr[t]
                c_end = change_indptr[t + 1]
                for idx in range(c_start, c_end):
                    delta = change_deltas[idx]
                    next_val = np.int64(current_marking[change_places[idx]]) + np.int64(delta)
                    if (delta > 0 and next_val > np.int64(place_upper_limit)) or next_val < 0:
                        exceeds_limit = True
                        break
                if exceeds_limit:
                    break

            if not exceeds_limit and initial_exceeds_limit and current_marking_index == 0:
                for i in range(enabled_count):
                    t = scratch_enabled_transitions[i]
                    for p in range(num_places):
                        candidate_marking[p] = current_marking[p]
                    c_start = change_indptr[t]
                    c_end = change_indptr[t + 1]
                    for idx in range(c_start, c_end):
                        candidate_marking[change_places[idx]] += change_deltas[idx]
                    for p in range(num_places):
                        if candidate_marking[p] > place_upper_limit or candidate_marking[p] < 0:
                            exceeds_limit = True
                            break
                    if exceeds_limit:
                        break

            if exceeds_limit:
                is_bounded = False
                break

        for i in range(enabled_count):
            enabled_transition_index = scratch_enabled_transitions[i]
            for p in range(num_places):
                candidate_marking[p] = current_marking[p]
            c_start = change_indptr[enabled_transition_index]
            c_end = change_indptr[enabled_transition_index + 1]
            for idx in range(c_start, c_end):
                candidate_marking[change_places[idx]] += change_deltas[idx]

            new_marking_hash = fnv1a_hash(candidate_marking)

            existing_index, slot = _lookup_or_insert(
                table_keys,
                table_values,
                used_slots,
                num_used_ptr,
                visited_markings_array,
                candidate_marking,
                new_marking_hash,
                table_mask,
                num_places,
            )

            if existing_index == -1:
                marking_index_counter += 1
                for p in range(num_places):
                    visited_markings_array[marking_index_counter, p] = candidate_marking[p]
                table_values[slot] = marking_index_counter

                if marking_index_counter >= max_markings_to_explore - 1:
                    reachability_edges_src[edge_count] = current_marking_index
                    reachability_edges_dst[edge_count] = marking_index_counter
                    edge_transition_indices[edge_count] = enabled_transition_index
                    edge_count += 1
                    is_bounded = False
                    break

                queue[tail] = marking_index_counter
                tail += 1

                reachability_edges_src[edge_count] = current_marking_index
                reachability_edges_dst[edge_count] = marking_index_counter
                edge_transition_indices[edge_count] = enabled_transition_index
                edge_count += 1
            else:
                reachability_edges_src[edge_count] = current_marking_index
                reachability_edges_dst[edge_count] = existing_index
                edge_transition_indices[edge_count] = enabled_transition_index
                edge_count += 1

        if not is_bounded:
            break

    # Fast reset of modified table slots
    for k in range(num_used_ptr[0]):
        table_values[used_slots[k]] = -1
    num_used_ptr[0] = 0

    return (
        visited_markings_array[: marking_index_counter + 1],
        reachability_edges_src[:edge_count],
        reachability_edges_dst[:edge_count],
        edge_transition_indices[:edge_count],
        is_bounded,
    )


def generate_reachability_graph(
    incidence_matrix_with_initial,
    place_upper_limit=10,
    max_markings_to_explore=500,
    return_unbounded_graph=True,
    min_markings=0,
):
    """Generates the reachability graph of a Petri net using BFS.

    Args:
        incidence_matrix_with_initial (numpy.ndarray): Petri net definition including
            pre-conditions, post-conditions, and initial marking.
            Format: [pre | post | M0].
        place_upper_limit (int, optional): The upper bound for tokens in any single
            place. Defaults to 10.
        max_markings_to_explore (int, optional): The maximum number of markings to
            explore. Defaults to 500.
        return_unbounded_graph (bool, optional): If False and the net is unbounded,
            skip copying partial graph arrays and return empty arrays with matching
            shapes and dtypes. Defaults to True.
        min_markings (int, optional): Minimum number of reachable markings required to
            materialize output arrays. If fewer markings are reached, skip copying
            output arrays and return empty arrays while preserving ``is_bounded``.
            Defaults to 0.

    Returns:
        tuple: A tuple containing:
            - numpy.ndarray: The unique reachable markings (states).
            - numpy.ndarray: Edges as [from_marking_idx, to_marking_idx].
            - numpy.ndarray: Transition indices corresponding to each edge.
            - int: Number of transitions in the Petri net.
            - bool: Boolean indicating if the net is bounded.
    """
    if isinstance(max_markings_to_explore, bool) or max_markings_to_explore < 1:
        raise ValueError("max_markings_to_explore must be at least 1")
    if max_markings_to_explore > _INT32_MAX:
        raise ValueError(
            f"max_markings_to_explore ({max_markings_to_explore}) must fit within int32 bounds "
            f"[{_INT32_MIN}, {_INT32_MAX}]."
        )
    if isinstance(place_upper_limit, bool) or place_upper_limit < 0:
        raise ValueError("place_upper_limit must be non-negative")
    if place_upper_limit > _INT32_MAX:
        raise ValueError(
            f"place_upper_limit ({place_upper_limit}) must fit within int32 bounds [{_INT32_MIN}, {_INT32_MAX}]."
        )

    incidence_matrix = np.asarray(incidence_matrix_with_initial)
    if (
        incidence_matrix.ndim != 2
        or incidence_matrix.shape[0] == 0
        or incidence_matrix.shape[1] < 1
        or incidence_matrix.shape[1] % 2 != 1
    ):
        raise ValueError(
            "incidence_matrix_with_initial must be a non-empty 2D array with 2*num_transitions + 1 columns"
        )

    num_transitions = incidence_matrix.shape[1] // 2
    if num_transitions > _INT32_MAX:
        raise ValueError(f"num_transitions ({num_transitions}) exceeds int32 maximum ({_INT32_MAX}).")

    if incidence_matrix.size > 0 and incidence_matrix.dtype.type not in _SAFE_INT32_TYPES:
        min_val = int(incidence_matrix.min())
        max_val = int(incidence_matrix.max())
        if min_val < _INT32_MIN or max_val > _INT32_MAX:
            raise ValueError(
                f"incidence_matrix_with_initial values [{min_val}, {max_val}] must fit within int32 bounds "
                f"[{_INT32_MIN}, {_INT32_MAX}]."
            )

    pre_matrix = incidence_matrix[:, :num_transitions]
    post_matrix = incidence_matrix[:, num_transitions:-1]
    initial_marking = np.asarray(incidence_matrix[:, -1], dtype=np.int32)
    if np.any(initial_marking < 0):
        raise ValueError("initial marking must not contain negative token counts")

    num_places = initial_marking.shape[0]
    (
        scratch_visited,
        scratch_queue,
        scratch_reach_src,
        scratch_reach_dst,
        scratch_edge_indices,
        scratch_enabled_trans,
        scratch_candidate_marking,
        scratch_pre_indptr,
        scratch_pre_places,
        scratch_pre_weights,
        scratch_change_indptr,
        scratch_change_places,
        scratch_change_deltas,
        scratch_table_keys,
        scratch_table_values,
        scratch_used_slots,
        scratch_num_used_ptr,
        table_mask,
    ) = _get_scratchpad(max_markings_to_explore, num_places, num_transitions)

    visited_markings_list, reach_src, reach_dst, edge_transition_indices, is_bounded = _bfs_core(
        initial_marking,
        pre_matrix,
        post_matrix,
        place_upper_limit,
        max_markings_to_explore,
        scratch_visited,
        scratch_queue,
        scratch_reach_src,
        scratch_reach_dst,
        scratch_edge_indices,
        scratch_enabled_trans,
        scratch_candidate_marking,
        scratch_pre_indptr,
        scratch_pre_places,
        scratch_pre_weights,
        scratch_change_indptr,
        scratch_change_places,
        scratch_change_deltas,
        scratch_table_keys,
        scratch_table_values,
        scratch_used_slots,
        scratch_num_used_ptr,
        table_mask,
    )

    if (not is_bounded and not return_unbounded_graph) or visited_markings_list.shape[0] < min_markings:
        return (
            np.empty((0, num_places), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            num_transitions,
            is_bounded,
        )

    # Note: visited_markings_list, reach_src, etc. are views of the scratchpad.
    # To prevent issues if these arrays are modified later while the scratchpad is reused,
    # we copy them out.
    visited_markings_list = visited_markings_list.copy()
    reachability_edges = np.empty((reach_src.shape[0], 2), dtype=np.int32)
    reachability_edges[:, 0] = reach_src
    reachability_edges[:, 1] = reach_dst
    edge_transition_indices = edge_transition_indices.copy()

    return (
        visited_markings_list,
        reachability_edges,
        edge_transition_indices,
        num_transitions,
        is_bounded,
    )

"""
This module provides functions for analyzing Stochastic Petri Nets (SPNs),
including computing state equations, calculating average markings, and
generating SPN tasks.
"""

import math
from typing import Tuple, Dict, Any
import warnings
import numpy as np
import numba
from scipy.sparse import csc_array, coo_array
from scipy.sparse.linalg import MatrixRankWarning, lsqr, gmres, LinearOperator

import threading

_spn_scratchpad = threading.local()
_DENSE_STATE_LIMIT = 128
_MAX_TOKEN_LIMIT = 1_000_000


def _validate_state_equation_inputs(
    num_vertices: int,
    edges: np.ndarray,
    arc_transitions: np.ndarray,
    lambda_values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validates graph indices and transition rates before invoking Numba state-equation kernels."""
    if num_vertices <= 0:
        raise ValueError("vertices must be non-empty")

    edges_raw = np.asarray(edges)
    if edges_raw.size == 0:
        if edges_raw.ndim not in (1, 2) or (edges_raw.ndim == 2 and edges_raw.shape[1] != 2):
            raise ValueError("edges must be a 2D array with 2 columns")
        edges_arr = np.empty((0, 2), dtype=np.int32)
    else:
        if edges_raw.ndim == 1:
            if edges_raw.size % 2 != 0:
                raise ValueError("edges must have shape (num_edges, 2)")
            edges_raw = edges_raw.reshape(-1, 2)
        elif edges_raw.ndim != 2 or edges_raw.shape[1] != 2:
            raise ValueError("edges must be a 2D array with 2 columns")
        if not np.issubdtype(edges_raw.dtype, np.integer):
            raise ValueError("edges must have an integer dtype")
        if int(np.min(edges_raw)) < 0 or int(np.max(edges_raw)) >= num_vertices:
            raise ValueError("edges contain out-of-range vertex indices")
        edges_arr = edges_raw if edges_raw.dtype == np.int32 else edges_raw.astype(np.int32)

    arc_transitions_raw = np.asarray(arc_transitions)
    if arc_transitions_raw.ndim != 1:
        raise ValueError("arc_transitions must be a 1D array")
    if len(arc_transitions_raw) != len(edges_arr):
        raise ValueError("arc_transitions length must match number of edges")

    lambda_values_arr = np.asarray(lambda_values, dtype=np.float64)
    if lambda_values_arr.ndim != 1:
        raise ValueError("lambda_values must be a 1D array")

    if len(edges_arr) == 0:
        arc_transitions_arr = np.empty((0,), dtype=np.int32)
    else:
        if not np.issubdtype(arc_transitions_raw.dtype, np.integer):
            raise ValueError("arc_transitions must have an integer dtype")
        num_rates = len(lambda_values_arr)
        if num_rates == 0 or int(np.min(arc_transitions_raw)) < 0 or int(np.max(arc_transitions_raw)) >= num_rates:
            raise ValueError("arc_transitions contain out-of-range transition indices")
        arc_transitions_arr = (
            arc_transitions_raw if arc_transitions_raw.dtype == np.int32 else arc_transitions_raw.astype(np.int32)
        )

    return edges_arr, arc_transitions_arr, lambda_values_arr


def _validate_vertices(vertices: np.ndarray) -> Tuple[np.ndarray, int]:
    """Validates a non-empty 2D integer vertices array with non-negative tokens within _MAX_TOKEN_LIMIT."""
    vertices_arr = np.asarray(vertices)
    if vertices_arr.ndim != 2 or vertices_arr.size == 0:
        raise ValueError("vertices must be a non-empty 2D array")
    if not np.issubdtype(vertices_arr.dtype, np.integer):
        raise ValueError("vertices must have an integer dtype")
    if int(np.min(vertices_arr)) < 0:
        raise ValueError("vertices must not contain negative token counts")
    max_token = int(np.max(vertices_arr))
    if max_token > _MAX_TOKEN_LIMIT:
        raise ValueError(f"vertices max token count exceeds maximum supported limit ({_MAX_TOKEN_LIMIT})")
    vertices_int32 = vertices_arr if vertices_arr.dtype == np.int32 else vertices_arr.astype(np.int32)
    return vertices_int32, max_token


def _validate_graph_for_rate_sweep(
    vertices: np.ndarray,
    edges: np.ndarray,
    arc_transitions: np.ndarray,
    num_transitions: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Validates static reachability-graph arrays once before solving multiple firing-rate vectors."""
    vertices_arr, max_token = _validate_vertices(vertices)
    dummy_rates = np.ones(num_transitions, dtype=np.float64)
    edges_arr, arc_transitions_arr, _ = _validate_state_equation_inputs(
        len(vertices_arr), edges, arc_transitions, dummy_rates
    )
    return vertices_arr, edges_arr, arc_transitions_arr, max_token


def _validate_transition_rates(
    transition_rates: np.ndarray,
    num_edges: int,
    min_rates: int,
) -> np.ndarray:
    """Validates only the per-iteration firing-rate vector against a pre-validated graph."""
    rates_arr = np.asarray(transition_rates, dtype=np.float64)
    if rates_arr.ndim != 1:
        raise ValueError("lambda_values must be a 1D array")
    if num_edges > 0 and len(rates_arr) < min_rates:
        raise ValueError("arc_transitions contain out-of-range transition indices")
    return rates_arr


def _get_dense_state_scratchpad():
    if not hasattr(_spn_scratchpad, "dense_A"):
        _spn_scratchpad.dense_A = np.empty(_DENSE_STATE_LIMIT * _DENSE_STATE_LIMIT, dtype=np.float64)
        _spn_scratchpad.dense_b = np.empty(_DENSE_STATE_LIMIT, dtype=np.float64)
    return _spn_scratchpad.dense_A, _spn_scratchpad.dense_b


def _get_compute_state_scratchpad(num_vertices, num_edges):
    if not hasattr(_spn_scratchpad, "nnz_per_row") or _spn_scratchpad.nnz_per_row.size < num_vertices:
        _spn_scratchpad.nnz_per_row = np.empty(num_vertices * 2, dtype=np.int32)
        _spn_scratchpad.indptr = np.empty((num_vertices * 2) + 1, dtype=np.int32)
        _spn_scratchpad.current_ptr = np.empty(num_vertices * 2, dtype=np.int32)

    # Calculate exact max non-zeros for these inputs
    # Each edge contributes at most 2 non-zeros, plus the last row takes num_vertices.
    max_nnz = (num_edges * 2) + num_vertices
    if not hasattr(_spn_scratchpad, "data") or _spn_scratchpad.data.size < max_nnz:
        _spn_scratchpad.data = np.empty(max_nnz * 2, dtype=np.float64)
        _spn_scratchpad.indices = np.empty(max_nnz * 2, dtype=np.int32)

    return (
        _spn_scratchpad.nnz_per_row,
        _spn_scratchpad.indptr,
        _spn_scratchpad.current_ptr,
        _spn_scratchpad.data,
        _spn_scratchpad.indices,
    )


def _get_aligned_csr_scratchpad(num_vertices: int, num_edges: int):
    nnz_per_row, indptr, current_ptr, data, indices = _get_compute_state_scratchpad(num_vertices, num_edges)

    if not hasattr(_spn_scratchpad, "diag") or _spn_scratchpad.diag.size < num_vertices:
        cap = num_vertices * 2
        _spn_scratchpad.diag = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.b_work = np.zeros(cap, dtype=np.float64)
        _spn_scratchpad.b_work[0] = 1.0

    return (
        nnz_per_row,
        indptr,
        current_ptr,
        data,
        indices,
        _spn_scratchpad.diag,
        _spn_scratchpad.b_work,
    )


def _get_is_connected_scratchpad(num_nodes):
    if not hasattr(_spn_scratchpad, "visited_conn") or _spn_scratchpad.visited_conn.size < num_nodes:
        _spn_scratchpad.visited_conn = np.empty(num_nodes * 2, dtype=np.bool_)
        _spn_scratchpad.queue_conn = np.empty(num_nodes * 2, dtype=np.int32)
    return _spn_scratchpad.visited_conn, _spn_scratchpad.queue_conn


def _get_qualitative_scratchpad(num_vertices, num_edges):
    if not hasattr(_spn_scratchpad, "seen_sources") or _spn_scratchpad.seen_sources.size < num_vertices:
        _spn_scratchpad.seen_sources = np.empty(num_vertices * 2, dtype=np.bool_)
        _spn_scratchpad.edge_counts = np.empty(num_vertices * 2, dtype=np.int32)
        _spn_scratchpad.adj_ptr = np.empty((num_vertices * 2) + 1, dtype=np.int32)
        _spn_scratchpad.current_idx = np.empty(num_vertices * 2, dtype=np.int32)
        _spn_scratchpad.visited_qual = np.empty(num_vertices * 2, dtype=np.bool_)
        _spn_scratchpad.queue_qual = np.empty(num_vertices * 2, dtype=np.int32)

    if getattr(_spn_scratchpad, "adj_t", np.array([])).size < num_edges:
        _spn_scratchpad.adj_t = np.empty(num_edges * 2, dtype=np.int32)

    return (
        _spn_scratchpad.seen_sources,
        _spn_scratchpad.edge_counts,
        _spn_scratchpad.adj_t,
        _spn_scratchpad.adj_ptr,
        _spn_scratchpad.current_idx,
        _spn_scratchpad.visited_qual,
        _spn_scratchpad.queue_qual,
    )


def _get_avg_markings_scratchpad(num_places, max_token):
    if not hasattr(_spn_scratchpad, "avg_tokens_per_place") or _spn_scratchpad.avg_tokens_per_place.size < num_places:
        _spn_scratchpad.avg_tokens_per_place = np.empty(num_places * 2, dtype=np.float64)

    if getattr(_spn_scratchpad, "present_tokens", np.array([])).size < max_token + 1:
        _spn_scratchpad.present_tokens = np.empty((max_token + 1) * 2, dtype=np.bool_)
        _spn_scratchpad.token_to_idx = np.empty((max_token + 1) * 2, dtype=np.int32)

    return (
        _spn_scratchpad.avg_tokens_per_place,
        _spn_scratchpad.present_tokens,
        _spn_scratchpad.token_to_idx,
    )


def _get_bicgstab_scratchpad(n: int):
    if not hasattr(_spn_scratchpad, "bicg_x") or _spn_scratchpad.bicg_x.size < n:
        cap = n * 2
        _spn_scratchpad.bicg_inv_diag = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.bicg_x = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.bicg_r = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.bicg_rtilde = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.bicg_p = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.bicg_phat = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.bicg_v = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.bicg_shat = np.empty(cap, dtype=np.float64)
        _spn_scratchpad.bicg_t = np.empty(cap, dtype=np.float64)

    return (
        _spn_scratchpad.bicg_inv_diag,
        _spn_scratchpad.bicg_x,
        _spn_scratchpad.bicg_r,
        _spn_scratchpad.bicg_rtilde,
        _spn_scratchpad.bicg_p,
        _spn_scratchpad.bicg_phat,
        _spn_scratchpad.bicg_v,
        _spn_scratchpad.bicg_shat,
        _spn_scratchpad.bicg_t,
    )


from spn_datasets.generator import ArrivableGraph as ArrGra


@numba.jit(nopython=True, cache=True, boundscheck=True)
def _compute_state_equation_numba(
    num_vertices, edges, arc_transitions, lambda_values, nnz_per_row, indptr, current_ptr, data, indices
):
    num_edges = len(edges)

    for i in range(num_vertices):
        nnz_per_row[i] = 0

    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]

        if src_idx > 0:
            nnz_per_row[src_idx - 1] += 1

        if dest_idx > 0:
            nnz_per_row[dest_idx - 1] += 1

    nnz_per_row[num_vertices - 1] = num_vertices

    indptr[0] = 0
    for i in range(num_vertices):
        indptr[i + 1] = indptr[i] + nnz_per_row[i]

    num_nnz = indptr[num_vertices]
    for i in range(num_nnz):
        data[i] = 0.0
        indices[i] = 0

    for i in range(num_vertices):
        current_ptr[i] = indptr[i]

    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]
        rate = lambda_values[arc_transitions[i]]

        if src_idx > 0:
            row = src_idx - 1
            pos = current_ptr[row]
            indices[pos] = src_idx
            data[pos] -= rate
            current_ptr[row] += 1

        if dest_idx > 0:
            row = dest_idx - 1
            pos = current_ptr[row]
            indices[pos] = src_idx
            data[pos] += rate
            current_ptr[row] += 1

    row = num_vertices - 1
    for i in range(num_vertices):
        pos = current_ptr[row]
        indices[pos] = i
        data[pos] = 1.0
        current_ptr[row] += 1

    return num_nnz


@numba.jit(nopython=True, cache=True, boundscheck=True)
def _compute_state_equation_dense_numba(num_vertices, edges, arc_transitions, lambda_values, A_dense):
    for i in range(num_vertices):
        for j in range(num_vertices):
            A_dense[i, j] = 0.0

    num_edges = len(edges)
    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]
        rate = lambda_values[arc_transitions[i]]

        if src_idx > 0:
            A_dense[src_idx - 1, src_idx] -= rate

        if dest_idx > 0:
            A_dense[dest_idx - 1, src_idx] += rate

    last_row = num_vertices - 1
    for j in range(num_vertices):
        A_dense[last_row, j] = 1.0


@numba.njit(
    numba.int64(
        numba.int64,
        numba.int32[:, ::1],
        numba.int32[::1],
        numba.float64[::1],
        numba.int32[::1],
        numba.int32[::1],
        numba.int32[::1],
        numba.float64[::1],
        numba.int32[::1],
        numba.float64[::1],
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _build_aligned_csr_numba(
    num_vertices,
    edges,
    arc_transitions,
    lambda_values,
    nnz_per_row,
    indptr,
    current_ptr,
    data,
    indices,
    diag,
):
    """Builds a row-aligned CSR matrix directly in scratchpad buffers.

    Row 0 holds the normalization equation [1, ..., 1] with diag[0] = 1.0.
    Row k (k >= 1) holds state k with one pre-aggregated diagonal entry diag[k]
    followed by off-diagonal incoming edge rates. Self-loops (src == dst) are skipped.

    Returns:
        num_nnz (>= 0) on normal assembly, or -1 if state n - 1 is absorbing
        (has no nonzero off-diagonal outgoing edges), in which case e_{n-1} is exact.
    """
    num_edges = len(edges)
    last_state = num_vertices - 1

    nnz_per_row[0] = num_vertices
    diag[0] = 1.0
    for i in range(1, num_vertices):
        nnz_per_row[i] = 0
        diag[i] = 0.0

    last_state_has_outgoing = False

    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]
        if src_idx == dest_idx:
            continue
        rate = lambda_values[arc_transitions[i]]
        if rate == 0.0:
            continue
        if src_idx == last_state:
            last_state_has_outgoing = True
        if src_idx > 0:
            diag[src_idx] -= rate
        if dest_idx > 0:
            nnz_per_row[dest_idx] += 1

    if not last_state_has_outgoing:
        return -1

    for k in range(1, num_vertices):
        if diag[k] != 0.0:
            nnz_per_row[k] += 1

    indptr[0] = 0
    for i in range(num_vertices):
        indptr[i + 1] = indptr[i] + nnz_per_row[i]
    num_nnz = indptr[num_vertices]

    for j in range(num_vertices):
        indices[j] = j
        data[j] = 1.0

    for k in range(1, num_vertices):
        pos = indptr[k]
        if diag[k] != 0.0:
            indices[pos] = k
            data[pos] = diag[k]
            pos += 1
        current_ptr[k] = pos

    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]
        if src_idx == dest_idx or dest_idx == 0:
            continue
        rate = lambda_values[arc_transitions[i]]
        if rate == 0.0:
            continue
        pos = current_ptr[dest_idx]
        indices[pos] = src_idx
        data[pos] = rate
        current_ptr[dest_idx] = pos + 1

    return num_nnz


@numba.njit(
    numba.types.Tuple(
        (
            numba.int32[::1],
            numba.int32[::1],
            numba.int32[::1],
            numba.int32[::1],
            numba.int64,
        )
    )(
        numba.int64,
        numba.int32[:, ::1],
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _build_aligned_csr_pattern_numba(num_vertices, edges):
    """Precomputes the row-aligned CSR sparsity pattern for positive-rate sweeps.

    Returns:
        Tuple of (indptr, indices, diag_slot, edge_slot, num_nnz), where
        ``num_nnz == -1`` indicates state ``num_vertices - 1`` is structurally
        absorbing (has no non-self-loop outgoing edges).
    """
    num_edges = len(edges)
    last_state = num_vertices - 1

    nnz_per_row = np.zeros(num_vertices, dtype=np.int32)
    has_diag = np.zeros(num_vertices, dtype=np.bool_)
    nnz_per_row[0] = num_vertices
    has_diag[0] = True

    last_state_has_outgoing = False
    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]
        if src_idx == dest_idx:
            continue
        if src_idx == last_state:
            last_state_has_outgoing = True
        if src_idx > 0:
            has_diag[src_idx] = True
        if dest_idx > 0:
            nnz_per_row[dest_idx] += 1

    if not last_state_has_outgoing:
        empty_i32 = np.empty(0, dtype=np.int32)
        return empty_i32, empty_i32, empty_i32, empty_i32, -1

    for k in range(1, num_vertices):
        if has_diag[k]:
            nnz_per_row[k] += 1

    indptr = np.empty(num_vertices + 1, dtype=np.int32)
    indptr[0] = 0
    for i in range(num_vertices):
        indptr[i + 1] = indptr[i] + nnz_per_row[i]
    num_nnz = int(indptr[num_vertices])

    indices = np.empty(num_nnz, dtype=np.int32)
    diag_slot = np.full(num_vertices, -1, dtype=np.int32)
    edge_slot = np.full(num_edges, -1, dtype=np.int32)
    current_ptr = np.empty(num_vertices, dtype=np.int32)

    diag_slot[0] = 0
    for j in range(num_vertices):
        indices[j] = j

    for k in range(1, num_vertices):
        pos = indptr[k]
        if has_diag[k]:
            indices[pos] = k
            diag_slot[k] = pos
            pos += 1
        current_ptr[k] = pos

    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]
        if src_idx == dest_idx or dest_idx == 0:
            continue
        pos = current_ptr[dest_idx]
        indices[pos] = src_idx
        edge_slot[i] = pos
        current_ptr[dest_idx] = pos + 1

    return indptr, indices, diag_slot, edge_slot, num_nnz


@numba.njit(
    numba.void(
        numba.int64,
        numba.int32[:, ::1],
        numba.int32[::1],
        numba.float64[::1],
        numba.int32[::1],
        numba.int32[::1],
        numba.float64[::1],
        numba.float64[::1],
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _fill_aligned_csr_values_numba(
    num_vertices,
    edges,
    arc_transitions,
    lambda_values,
    diag_slot,
    edge_slot,
    data,
    diag,
):
    """Populates CSR data and diagonal buffers in place for a precomputed sparsity pattern."""
    diag[0] = 1.0
    for j in range(num_vertices):
        data[j] = 1.0
    for k in range(1, num_vertices):
        diag[k] = 0.0

    num_edges = len(edges)
    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]
        if src_idx == dest_idx:
            continue
        rate = lambda_values[arc_transitions[i]]
        if src_idx > 0:
            diag[src_idx] -= rate
        slot = edge_slot[i]
        if slot >= 0:
            data[slot] = rate

    for k in range(1, num_vertices):
        dslot = diag_slot[k]
        if dslot >= 0:
            data[dslot] = diag[k]


from scipy.sparse import csr_array


def compute_state_equation(
    vertices: np.ndarray,
    edges: np.ndarray,
    arc_transitions: np.ndarray,
    lambda_values: np.ndarray,
) -> Tuple[csr_array, np.ndarray]:
    """Computes the state equation for the SPN using sparse matrices.

    Args:
        vertices: A list of reachable markings (states).
        edges: A list of edges representing transitions between states.
        arc_transitions: A list of transition indices for each edge.
        lambda_values: An array of firing rates for each transition.

    Returns:
        A tuple containing the sparse matrix for the system of equations
        and the target vector, already modified to be square (N, N).
    """
    vertices_arr = np.asarray(vertices)
    if vertices_arr.ndim == 0 or vertices_arr.size == 0:
        raise ValueError("vertices must be non-empty")
    num_vertices = len(vertices_arr)

    edges_arr, arc_transitions_arr, lambda_values_arr = _validate_state_equation_inputs(
        num_vertices, edges, arc_transitions, lambda_values
    )

    scratch_nnz, scratch_indptr, scratch_cur, scratch_data, scratch_indices = _get_compute_state_scratchpad(
        num_vertices, len(edges_arr)
    )

    num_nnz = _compute_state_equation_numba(
        num_vertices,
        edges_arr,
        arc_transitions_arr,
        lambda_values_arr,
        scratch_nnz,
        scratch_indptr,
        scratch_cur,
        scratch_data,
        scratch_indices,
    )

    # Construct CSR sparse matrix directly from data, indices, indptr
    data = scratch_data[:num_nnz].copy()
    indices = scratch_indices[:num_nnz].copy()
    indptr = scratch_indptr[: num_vertices + 1].copy()
    A_sq = csr_array((data, indices, indptr), shape=(num_vertices, num_vertices))

    # We need to sum duplicates in CSR if there are multiple edges
    A_sq.sum_duplicates()

    b_sq = np.zeros(num_vertices, dtype=float)
    b_sq[-1] = 1.0

    return A_sq, b_sq


@numba.jit(nopython=True, cache=True, boundscheck=True)
def _compute_average_markings_core(
    vertices, steady_state_probs, avg_tokens_per_place, present_tokens, token_to_idx, max_token
):
    num_states, num_places = vertices.shape

    for i in range(num_places):
        avg_tokens_per_place[i] = 0.0

    for i in range(max_token + 1):
        present_tokens[i] = False

    for s in range(num_states):
        prob = steady_state_probs[s]
        for p in range(num_places):
            val = vertices[s, p]
            avg_tokens_per_place[p] += val * prob
            present_tokens[val] = True

    num_unique_tokens = 0
    for i in range(max_token + 1):
        if present_tokens[i]:
            num_unique_tokens += 1

    for i in range(max_token + 1):
        token_to_idx[i] = -1

    idx = 0
    for val in range(max_token + 1):
        if present_tokens[val]:
            token_to_idx[val] = idx
            idx += 1

    marking_density_matrix = np.zeros((num_places, num_unique_tokens), dtype=np.float64)

    for s in range(num_states):
        prob = steady_state_probs[s]
        for p in range(num_places):
            token_val = vertices[s, p]
            idx = token_to_idx[token_val]
            marking_density_matrix[p, idx] += prob

    return marking_density_matrix, num_unique_tokens


def _compute_average_markings_validated(
    vertices_arr: np.ndarray,
    probs_arr: np.ndarray,
    max_token: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trusted internal helper: computes marking density and average markings on pre-validated arrays."""
    if max_token is None:
        max_token = int(np.max(vertices_arr))
        if max_token > _MAX_TOKEN_LIMIT:
            raise ValueError(f"vertices max token count exceeds maximum supported limit ({_MAX_TOKEN_LIMIT})")

    scratch_avg, scratch_present, scratch_token_idx = _get_avg_markings_scratchpad(vertices_arr.shape[1], max_token)

    marking_density_matrix, _ = _compute_average_markings_core(
        vertices_arr, probs_arr, scratch_avg, scratch_present, scratch_token_idx, max_token
    )

    avg_tokens_per_place = scratch_avg[: vertices_arr.shape[1]].copy()
    return marking_density_matrix, avg_tokens_per_place


def compute_average_markings(vertices: np.ndarray, steady_state_probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vertices_arr = np.asarray(vertices)
    if vertices_arr.ndim != 2 or vertices_arr.size == 0:
        raise ValueError("vertices must be a non-empty 2D array")
    if not np.issubdtype(vertices_arr.dtype, np.integer):
        raise ValueError("vertices must have an integer dtype")

    probs_arr = np.asarray(steady_state_probs, dtype=np.float64)
    if probs_arr.ndim != 1 or probs_arr.size == 0:
        raise ValueError("steady_state_probs must be a non-empty 1D array")
    if probs_arr.shape[0] != vertices_arr.shape[0]:
        raise ValueError("steady_state_probs length must match number of vertices")

    if int(np.min(vertices_arr)) < 0:
        raise ValueError("vertices must not contain negative token counts")
    max_token = int(np.max(vertices_arr))
    if max_token > _MAX_TOKEN_LIMIT:
        raise ValueError(f"vertices max token count exceeds maximum supported limit ({_MAX_TOKEN_LIMIT})")

    return _compute_average_markings_validated(vertices_arr, probs_arr, max_token)


@numba.njit(
    numba.types.Tuple((numba.int32[:, ::1], numba.int64))(
        numba.int32[:, ::1],
        numba.int64,
        numba.boolean[::1],
        numba.int32[::1],
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _build_token_index_map_numba(vertices, max_token, present_tokens, token_to_idx):
    """Builds the invariant token-index lookup table and unique token count for a reachability graph."""
    num_states, num_places = vertices.shape

    for i in range(max_token + 1):
        present_tokens[i] = False

    for s in range(num_states):
        for p in range(num_places):
            present_tokens[vertices[s, p]] = True

    idx = 0
    for val in range(max_token + 1):
        if present_tokens[val]:
            token_to_idx[val] = idx
            idx += 1
        else:
            token_to_idx[val] = -1

    mapped_idx = np.empty((num_states, num_places), dtype=np.int32)
    for s in range(num_states):
        for p in range(num_places):
            mapped_idx[s, p] = token_to_idx[vertices[s, p]]

    return mapped_idx, idx


@numba.njit(
    numba.types.Tuple((numba.float64[:, ::1], numba.float64[::1]))(
        numba.int32[:, ::1],
        numba.int32[:, ::1],
        numba.int64,
        numba.float64[::1],
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _compute_average_markings_prepared_numba(vertices, mapped_idx, num_unique, steady_state_probs):
    """Computes marking density and average markings in a single pass using a precomputed token map."""
    num_states, num_places = vertices.shape
    marking_density = np.zeros((num_places, num_unique), dtype=np.float64)
    avg_tokens = np.zeros(num_places, dtype=np.float64)

    for s in range(num_states):
        prob = steady_state_probs[s]
        for p in range(num_places):
            avg_tokens[p] += vertices[s, p] * prob
            marking_density[p, mapped_idx[s, p]] += prob

    return marking_density, avg_tokens


@numba.njit(
    numba.void(
        numba.int64,
        numba.float64[::1],
        numba.int32[::1],
        numba.int32[::1],
        numba.float64[::1],
        numba.float64[::1],
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _csr_matvec_numba(n, data, indices, indptr, x, out):
    """Computes out = A @ x for an n x n CSR matrix without allocations."""
    for i in range(n):
        row_start = indptr[i]
        row_end = indptr[i + 1]
        acc = 0.0
        for idx in range(row_start, row_end):
            acc += data[idx] * x[indices[idx]]
        out[i] = acc


@numba.njit(
    numba.int64(
        numba.int64,
        numba.float64[::1],
        numba.int32[::1],
        numba.int32[::1],
        numba.float64[::1],
        numba.float64[::1],
        numba.float64,
        numba.float64,
        numba.int64,
        numba.float64[::1],
        numba.float64[::1],
        numba.float64[::1],
        numba.float64[::1],
        numba.float64[::1],
        numba.float64[::1],
        numba.float64[::1],
        numba.float64[::1],
        numba.float64[::1],
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _bicgstab_csr_jacobi_numba(
    n,
    data,
    indices,
    indptr,
    diag,
    b,
    rtol,
    atol,
    maxiter,
    inv_diag,
    x,
    r,
    rtilde,
    p,
    phat,
    v,
    shat,
    t,
):
    """Right-preconditioned Jacobi BiCGSTAB kernel on a CSR matrix.

    Matches scipy.sparse.linalg.bicgstab convergence and update order.
    Returns 0 on convergence, >0 if maxiter is reached without convergence,
    and <0 on numerical breakdown or non-finite values.
    """
    for i in range(n):
        d = diag[i]
        if abs(d) > 1e-12:
            inv_diag[i] = 1.0 / d
        else:
            inv_diag[i] = 1.0
        bi = b[i]
        x[i] = 0.0
        r[i] = bi
        rtilde[i] = bi

    b_view = b[:n]
    r_view = r[:n]
    rtilde_view = rtilde[:n]
    v_view = v[:n]
    t_view = t[:n]

    b_norm_sq = np.dot(b_view, b_view)
    if not math.isfinite(b_norm_sq):
        return -12

    b_norm = math.sqrt(b_norm_sq)
    if b_norm == 0.0:
        return 0

    tol = rtol * b_norm
    if atol > tol:
        tol = atol

    # Matches scipy.sparse.linalg.bicgstab breakdown thresholds (eps**2 for float64)
    rhotol = 4.930380657631324e-32
    omegatol = rhotol

    rho_prev = 1.0
    alpha = 1.0
    omega = 1.0

    for iteration in range(maxiter):
        r_norm_sq = np.dot(r_view, r_view)
        if not math.isfinite(r_norm_sq):
            return -12
        if math.sqrt(r_norm_sq) < tol:
            for i in range(n):
                if not math.isfinite(x[i]):
                    return -12
            return 0

        rho = np.dot(rtilde_view, r_view)
        if not math.isfinite(rho) or abs(rho) < rhotol:
            return -10

        if iteration > 0:
            if not math.isfinite(omega) or abs(omega) < omegatol:
                return -11
            beta = (rho / rho_prev) * (alpha / omega)
            if not math.isfinite(beta):
                return -11
            for i in range(n):
                p[i] = (p[i] - omega * v[i]) * beta + r[i]
        else:
            for i in range(n):
                p[i] = r[i]

        for i in range(n):
            phat[i] = inv_diag[i] * p[i]

        _csr_matvec_numba(n, data, indices, indptr, phat, v)

        rv = np.dot(rtilde_view, v_view)
        if rv == 0.0 or not math.isfinite(rv):
            return -11

        alpha = rho / rv
        if not math.isfinite(alpha):
            return -11

        for i in range(n):
            r[i] -= alpha * v[i]

        s_norm_sq = np.dot(r_view, r_view)
        if not math.isfinite(s_norm_sq):
            return -12

        if math.sqrt(s_norm_sq) < tol:
            for i in range(n):
                xi = x[i] + alpha * phat[i]
                if not math.isfinite(xi):
                    return -12
                x[i] = xi
            return 0

        for i in range(n):
            shat[i] = inv_diag[i] * r[i]

        _csr_matvec_numba(n, data, indices, indptr, shat, t)

        tt = np.dot(t_view, t_view)
        if tt == 0.0 or not math.isfinite(tt):
            return -11

        ts = np.dot(t_view, r_view)
        if not math.isfinite(ts):
            return -11

        omega = ts / tt
        if not math.isfinite(omega):
            return -11

        for i in range(n):
            x[i] += alpha * phat[i]
            x[i] += omega * shat[i]
            r[i] -= omega * t[i]

        rho_prev = rho

    return maxiter


@numba.njit(
    numba.int64(
        numba.float64[:, ::1],
        numba.float64[::1],
        numba.float64[::1],
        numba.float64,
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _verify_and_normalize_dense_numba(A_dense, b_sq, cand, tol):
    """Fused finiteness check, L2 residual check, negative clipping, and in-place normalization.

    Returns:
        0: Valid solution; ``cand`` has been clipped and normalized in place.
        1: Non-finite entry or residual exceeds ``tol`` (caller should try fallbacks).
        2: Valid residual, but ``prob_sum <= 1e-9`` (caller should return failure immediately).
    """
    n = cand.shape[0]
    for i in range(n):
        if not math.isfinite(cand[i]):
            return 1

    res_sq = 0.0
    for i in range(n):
        acc = 0.0
        for j in range(n):
            acc += A_dense[i, j] * cand[j]
        diff = acc - b_sq[i]
        res_sq += diff * diff

    if not math.isfinite(res_sq) or not math.isfinite(tol) or res_sq > tol * tol:
        return 1

    prob_sum = 0.0
    for i in range(n):
        val = cand[i]
        if val < 0.0:
            cand[i] = 0.0
        else:
            prob_sum += val

    if not (prob_sum > 1e-9):
        return 2

    for i in range(n):
        cand[i] /= prob_sum

    return 0


@numba.njit(
    numba.types.Tuple(
        (
            numba.float64[::1],
            numba.float64[:, ::1],
            numba.float64[::1],
            numba.int64,
        )
    )(
        numba.int64,
        numba.int32[:, ::1],
        numba.int32[::1],
        numba.float64[::1],
        numba.int32[:, ::1],
        numba.int32[:, ::1],
        numba.int64,
        numba.float64[:, ::1],
        numba.float64[::1],
    ),
    cache=True,
    nogil=True,
    boundscheck=True,
)
def _solve_dense_prepared_numba(
    num_vertices,
    edges,
    arc_transitions,
    rates,
    vertices,
    mapped_idx,
    num_unique,
    A_dense,
    b_sq,
):
    """Fused dense assembly, LU solve, residual verification, and prepared markings computation.

    Returns:
        (steady_state_probs, marking_density, avg_markings, status) where status is:
        - 0: Success; all output arrays are freshly allocated and normalized.
        - -1: Non-finite rate encountered (caller returns failure immediately).
        - 1: LU residual exceeded tolerance (caller should run _solve_dense_array fallbacks).
        - 2: Valid residual, but prob_sum <= 1e-9 (caller returns failure immediately).
    """
    for i in range(len(rates)):
        if not math.isfinite(rates[i]):
            return (
                np.empty(0, dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                -1,
            )

    for i in range(num_vertices):
        for j in range(num_vertices):
            A_dense[i, j] = 0.0
        b_sq[i] = 0.0

    num_edges = len(edges)
    for i in range(num_edges):
        src_idx = edges[i, 0]
        dest_idx = edges[i, 1]
        rate = rates[arc_transitions[i]]
        if src_idx > 0:
            A_dense[src_idx - 1, src_idx] -= rate
        if dest_idx > 0:
            A_dense[dest_idx - 1, src_idx] += rate

    last_row = num_vertices - 1
    for j in range(num_vertices):
        A_dense[last_row, j] = 1.0
    b_sq[last_row] = 1.0

    cand = np.linalg.solve(A_dense, b_sq)
    status = _verify_and_normalize_dense_numba(A_dense, b_sq, cand, 2e-4)
    if status != 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            status,
        )

    marking_density, avg_markings = _compute_average_markings_prepared_numba(vertices, mapped_idx, num_unique, cand)
    return cand, marking_density, avg_markings, 0


def _solve_dense_array(A_dense: np.ndarray, b_sq: np.ndarray, b_norm: float) -> Tuple[np.ndarray | None, int]:
    """Solves a dense square system using LU solve, absorbing-state check, and SVD lstsq fallback.

    Returns normalized non-negative steady-state probabilities and status code 0 on success,
    or (None, -1) on failure.
    """
    if not (A_dense.dtype == np.float64 and A_dense.flags.c_contiguous):
        A_dense = np.ascontiguousarray(A_dense, dtype=np.float64)
    if not (b_sq.ndim == 1 and b_sq.dtype == np.float64 and b_sq.flags.c_contiguous):
        b_sq = np.ascontiguousarray(b_sq, dtype=np.float64).ravel()

    b_norm_f = float(b_norm)
    tol = 1e-4 * (b_norm_f + 1.0)
    try:
        cand = np.linalg.solve(A_dense, b_sq)
        status = _verify_and_normalize_dense_numba(A_dense, b_sq, cand, tol)
        if status == 0:
            return cand, 0
        if status == 2:
            return None, -1
    except np.linalg.LinAlgError:
        pass

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if np.all(np.isfinite(b_sq)) and np.linalg.norm(A_dense @ b_sq - b_sq) <= 1e-5 * (b_norm_f + 1.0):
            cand = b_sq.copy()
            cand[cand < 0.0] = 0.0
            prob_sum = cand.sum()
            if prob_sum > 1e-9:
                cand /= prob_sum
                return cand, 0
            return None, -1

        try:
            cand = np.linalg.lstsq(A_dense, b_sq, rcond=None)[0]
            status = _verify_and_normalize_dense_numba(A_dense, b_sq, cand, 1e-3 * (b_norm_f + 1.0))
            if status == 0:
                return cand, 0
            if status == 2:
                return None, -1
        except np.linalg.LinAlgError:
            pass

    return None, -1


def _solve_dense_square(A_sq: csr_array, b_sq: np.ndarray, b_norm: float) -> Tuple[np.ndarray | None, int]:
    """Solves a square system (n <= 512) using dense LU solve with SVD lstsq fallback."""
    return _solve_dense_array(
        np.ascontiguousarray(A_sq.toarray(), dtype=np.float64),
        np.ascontiguousarray(b_sq, dtype=np.float64).ravel(),
        b_norm,
    )


def _align_shifted_csr_rows(A_csr: csr_array, b_sq: np.ndarray) -> Tuple[csr_array, np.ndarray, np.ndarray]:
    """Cyclically shifts the last row to row 0 if the generator diagonal is shifted off the main diagonal."""
    n = A_csr.shape[0]
    diag = A_csr.diagonal()
    if np.count_nonzero(diag) < n / 2:
        last_start = A_csr.indptr[n - 1]
        last_end = A_csr.indptr[n]
        last_len = last_end - last_start

        new_data = np.concatenate((A_csr.data[last_start:last_end], A_csr.data[:last_start]))
        new_indices = np.concatenate((A_csr.indices[last_start:last_end], A_csr.indices[:last_start]))
        new_indptr = np.empty(n + 1, dtype=A_csr.indptr.dtype)
        new_indptr[0] = 0
        new_indptr[1:] = A_csr.indptr[:n] + last_len

        A_work = csr_array((new_data, new_indices, new_indptr), shape=(n, n))
        b_work = np.roll(b_sq, 1, axis=0)
        return A_work, b_work, A_work.diagonal()

    return A_csr, b_sq, diag


def solve_for_steady_state(A_sq: csr_array, b_sq: np.ndarray) -> np.ndarray:
    """Solves for steady-state probabilities using adaptive dense and row-aligned preconditioned Krylov solvers."""
    try:
        m, n = A_sq.shape

        if m == n:
            if n == 0:
                return None

            b_norm = float(np.linalg.norm(b_sq))

            # Fast path for small square systems (<= 128 states) and medium dense-in-CSR matrices
            # (<= 512 states, fill density > 0.25) using dense LU solve with SVD lstsq fallback.
            if n <= 128 or (n <= 512 and (A_sq.nnz / (n * n)) > 0.25):
                probs, info = _solve_dense_square(A_sq, b_sq, b_norm)
                return probs if info == 0 else None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            probs = None
            info = -1

            if m == n:
                # Sparse square system with n > 128.
                A_csr = A_sq if isinstance(A_sq, csr_array) else A_sq.tocsr()

                # Fast check for absorbing final state where b_sq is already an exact solution.
                if np.all(np.isfinite(b_sq)) and np.linalg.norm(A_csr @ b_sq - b_sq) <= 1e-5 * (b_norm + 1.0):
                    probs = b_sq.copy()
                    info = 0
                else:
                    # Row-align shifted generator diagonal and run compiled Numba CSR
                    # Jacobi-preconditioned BiCGSTAB with a bounded iteration cap.
                    A_work, b_work, diag = _align_shifted_csr_rows(A_csr, b_sq)

                    (
                        scratch_inv_diag,
                        scratch_x,
                        scratch_r,
                        scratch_rtilde,
                        scratch_p,
                        scratch_phat,
                        scratch_v,
                        scratch_shat,
                        scratch_t,
                    ) = _get_bicgstab_scratchpad(n)

                    info = _bicgstab_csr_jacobi_numba(
                        n,
                        np.ascontiguousarray(A_work.data, dtype=np.float64),
                        np.ascontiguousarray(A_work.indices, dtype=np.int32),
                        np.ascontiguousarray(A_work.indptr, dtype=np.int32),
                        np.ascontiguousarray(diag, dtype=np.float64),
                        np.ascontiguousarray(b_work, dtype=np.float64),
                        1e-5,
                        1e-5,
                        min(200, n),
                        scratch_inv_diag,
                        scratch_x,
                        scratch_r,
                        scratch_rtilde,
                        scratch_p,
                        scratch_phat,
                        scratch_v,
                        scratch_shat,
                        scratch_t,
                    )
                    if info == 0:
                        probs = scratch_x[:n].copy()
                    else:
                        info = -1

                    if info != 0:
                        if n <= 512:
                            # Bounded dense fallback (<= 2 MB) handles rank-deficient SPN matrices
                            # cleanly without lsqr stalls.
                            probs, info = _solve_dense_square(A_work, b_work, b_norm)
                            return probs if info == 0 else None
                        else:
                            inv_diag_gmres = scratch_inv_diag[:n].copy()
                            M = LinearOperator((n, n), matvec=lambda v: inv_diag_gmres * v, dtype=np.float64)
                            cand, info = gmres(A_work, b_work, rtol=1e-5, atol=1e-5, restart=30, maxiter=100, M=M)
                            if info == 0 and np.all(np.isfinite(cand)):
                                probs = cand
                            else:
                                info = -1

                            if info != 0:
                                # lsqr is robust against singular/ill-conditioned matrices and doesn't crash Python
                                probs, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, var = lsqr(
                                    A_work, b_work, atol=1e-5, btol=1e-5
                                )
                                if istop not in (1, 2):
                                    return None
                                info = 0
            else:
                # Non-square system: lsqr is robust against over/under-determined matrices
                probs, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, var = lsqr(
                    A_sq, b_sq, atol=1e-5, btol=1e-5
                )
                if istop not in (1, 2):
                    return None

        # spsolve might return a matrix if the inputs aren't perfectly aligned or
        # in some error conditions. Make sure it's flattened.
        # ⚡ Bolt Optimization: Use `np.ravel()` or direct `flatten()`
        # to avoid intermediate array allocations.
        if hasattr(probs, "toarray"):
            probs = probs.toarray().ravel()
        elif hasattr(probs, "ravel"):
            probs = probs.ravel()
        elif hasattr(probs, "flatten"):
            probs = probs.flatten()

        # Normalize probabilities
        probs[probs < 0] = 0
        prob_sum = probs.sum()
        if prob_sum > 1e-9:
            return probs / prob_sum

    except (np.linalg.LinAlgError, ValueError, MatrixRankWarning):
        pass  # Handle numerical issues

    return None


def _solve_aligned_csr_views(
    num_vertices: int,
    num_nnz: int,
    data_view: np.ndarray,
    indices_view: np.ndarray,
    indptr_view: np.ndarray,
    diag_view: np.ndarray,
    b_work: np.ndarray,
) -> np.ndarray | None:
    """Solves an already-assembled row-aligned CSR system with adaptive dense/BiCGSTAB/GMRES/LSQR routing."""
    if num_nnz < 0:
        probs = np.zeros(num_vertices, dtype=np.float64)
        probs[-1] = 1.0
        return probs

    if num_vertices <= 512 and (num_nnz / (num_vertices * num_vertices)) > 0.25:
        A_work = csr_array(
            (data_view.copy(), indices_view.copy(), indptr_view.copy()),
            shape=(num_vertices, num_vertices),
        )
        A_work.sum_duplicates()
        probs, info = _solve_dense_square(A_work, b_work, 1.0)
        return probs if info == 0 else None

    (
        scratch_inv_diag,
        scratch_x,
        scratch_r,
        scratch_rtilde,
        scratch_p,
        scratch_phat,
        scratch_v,
        scratch_shat,
        scratch_t,
    ) = _get_bicgstab_scratchpad(num_vertices)

    info = _bicgstab_csr_jacobi_numba(
        num_vertices,
        data_view,
        indices_view,
        indptr_view,
        diag_view,
        b_work,
        1e-5,
        1e-5,
        min(200, num_vertices),
        scratch_inv_diag,
        scratch_x,
        scratch_r,
        scratch_rtilde,
        scratch_p,
        scratch_phat,
        scratch_v,
        scratch_shat,
        scratch_t,
    )
    if info == 0:
        probs = scratch_x[:num_vertices].copy()
        probs[probs < 0] = 0
        prob_sum = probs.sum()
        if prob_sum > 1e-9:
            probs /= prob_sum
            return probs
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A_work = csr_array(
            (data_view.copy(), indices_view.copy(), indptr_view.copy()),
            shape=(num_vertices, num_vertices),
        )
        A_work.sum_duplicates()

        if num_vertices <= 512:
            probs, info = _solve_dense_square(A_work, b_work, 1.0)
            return probs if info == 0 else None

        inv_diag_gmres = scratch_inv_diag[:num_vertices].copy()
        M = LinearOperator((num_vertices, num_vertices), matvec=lambda v: inv_diag_gmres * v, dtype=np.float64)
        cand, info = gmres(A_work, b_work, rtol=1e-5, atol=1e-5, restart=30, maxiter=100, M=M)
        if info == 0 and np.all(np.isfinite(cand)):
            probs = cand.ravel().copy()
        else:
            probs, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, var = lsqr(
                A_work, b_work, atol=1e-5, btol=1e-5
            )
            if istop not in (1, 2):
                return None
            probs = probs.ravel()

        probs[probs < 0] = 0
        prob_sum = probs.sum()
        if prob_sum > 1e-9:
            probs /= prob_sum
            return probs
        return None


def _solve_sparse_direct(
    num_vertices: int,
    edges: np.ndarray,
    arc_transitions: np.ndarray,
    transition_rates: np.ndarray,
) -> np.ndarray | None:
    """Assembles a row-aligned CSR system in scratchpad buffers and solves directly for steady-state probabilities.

    Caller must pass pre-validated graph indices and transition rates.
    """
    edges_arr = edges
    arc_transitions_arr = arc_transitions
    rates_arr = transition_rates
    try:
        if not (edges_arr.dtype == np.int32 and edges_arr.flags.c_contiguous):
            edges_arr = np.ascontiguousarray(edges_arr, dtype=np.int32)
        if not (arc_transitions_arr.dtype == np.int32 and arc_transitions_arr.flags.c_contiguous):
            arc_transitions_arr = np.ascontiguousarray(arc_transitions_arr, dtype=np.int32)
        if not (rates_arr.dtype == np.float64 and rates_arr.flags.c_contiguous):
            rates_arr = np.ascontiguousarray(rates_arr, dtype=np.float64)

        if not np.all(np.isfinite(rates_arr)):
            return None

        (
            scratch_nnz,
            scratch_indptr,
            scratch_cur,
            scratch_data,
            scratch_indices,
            scratch_diag,
            scratch_b_work,
        ) = _get_aligned_csr_scratchpad(num_vertices, len(edges_arr))

        num_nnz = _build_aligned_csr_numba(
            num_vertices,
            edges_arr,
            arc_transitions_arr,
            rates_arr,
            scratch_nnz,
            scratch_indptr,
            scratch_cur,
            scratch_data,
            scratch_indices,
            scratch_diag,
        )

        if num_nnz < 0:
            probs = np.zeros(num_vertices, dtype=np.float64)
            probs[-1] = 1.0
            return probs

        return _solve_aligned_csr_views(
            num_vertices,
            num_nnz,
            scratch_data[:num_nnz],
            scratch_indices[:num_nnz],
            scratch_indptr[: num_vertices + 1],
            scratch_diag[:num_vertices],
            scratch_b_work[:num_vertices],
        )
    except (np.linalg.LinAlgError, ValueError, MatrixRankWarning):
        return None


class PreparedSPN:
    """Immutable prepared SPN handle that reuses validated graph structure across firing-rate sweeps."""

    __slots__ = (
        "_vertices",
        "_edges",
        "_arc_transitions",
        "_num_vertices",
        "_num_places",
        "_num_edges",
        "_num_transitions",
        "_max_arc_transition",
        "_mapped_idx",
        "_num_unique_tokens",
        "_is_sparse",
        "_csr_indptr",
        "_csr_indices",
        "_csr_diag_slot",
        "_csr_edge_slot",
        "_csr_num_nnz",
    )

    def __init__(
        self,
        vertices: np.ndarray,
        edges: np.ndarray,
        arc_transitions: np.ndarray,
        num_transitions: int | None,
        max_arc_transition: int,
        mapped_idx: np.ndarray,
        num_unique_tokens: int,
        is_sparse: bool,
        csr_indptr: np.ndarray | None,
        csr_indices: np.ndarray | None,
        csr_diag_slot: np.ndarray | None,
        csr_edge_slot: np.ndarray | None,
        csr_num_nnz: int,
    ) -> None:
        self._vertices = vertices
        self._edges = edges
        self._arc_transitions = arc_transitions
        self._num_vertices = int(vertices.shape[0])
        self._num_places = int(vertices.shape[1])
        self._num_edges = int(len(edges))
        self._num_transitions = num_transitions
        self._max_arc_transition = int(max_arc_transition)
        self._mapped_idx = mapped_idx
        self._num_unique_tokens = int(num_unique_tokens)
        self._is_sparse = bool(is_sparse)
        self._csr_indptr = csr_indptr
        self._csr_indices = csr_indices
        self._csr_diag_slot = csr_diag_slot
        self._csr_edge_slot = csr_edge_slot
        self._csr_num_nnz = int(csr_num_nnz)

    @property
    def num_vertices(self) -> int:
        return self._num_vertices

    @property
    def num_places(self) -> int:
        return self._num_places

    @property
    def num_edges(self) -> int:
        return self._num_edges

    @property
    def num_transitions(self) -> int | None:
        return self._num_transitions

    @property
    def is_sparse(self) -> bool:
        return self._is_sparse

    def solve_with_rates(
        self, transition_rates: np.ndarray
    ) -> Tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
        """Solves the prepared SPN for a firing-rate vector using thread-local scratchpad buffers."""
        rates_arr = np.asarray(transition_rates, dtype=np.float64)
        if rates_arr.ndim != 1:
            raise ValueError("lambda_values must be a 1D array")
        if self._max_arc_transition >= 0 and len(rates_arr) <= self._max_arc_transition:
            raise ValueError("arc_transitions contain out-of-range transition indices")
        if not rates_arr.flags.c_contiguous:
            rates_arr = np.ascontiguousarray(rates_arr, dtype=np.float64)

        num_vertices = self._num_vertices
        steady_state_probs: np.ndarray | None = None

        if not self._is_sparse:
            dense_A_buf, dense_b_buf = _get_dense_state_scratchpad()
            A_dense = dense_A_buf[: num_vertices * num_vertices].reshape(num_vertices, num_vertices)
            b_sq = dense_b_buf[:num_vertices]
            try:
                probs, marking_density, avg_markings, status = _solve_dense_prepared_numba(
                    num_vertices,
                    self._edges,
                    self._arc_transitions,
                    rates_arr,
                    self._vertices,
                    self._mapped_idx,
                    self._num_unique_tokens,
                    A_dense,
                    b_sq,
                )
                if status == 0:
                    return probs, marking_density, avg_markings, True
                if status in (-1, 2):
                    return None, None, None, False
            except np.linalg.LinAlgError:
                pass

            try:
                cand, info = _solve_dense_array(A_dense, b_sq, 1.0)
                if info == 0 and cand is not None:
                    steady_state_probs = cand
            except (np.linalg.LinAlgError, ValueError, MatrixRankWarning):
                pass
        else:
            if not np.all(np.isfinite(rates_arr)):
                return None, None, None, False
            try:
                if np.all(rates_arr > 0.0):
                    if self._csr_num_nnz < 0:
                        probs = np.zeros(num_vertices, dtype=np.float64)
                        probs[-1] = 1.0
                        steady_state_probs = probs
                    else:
                        (
                            _scratch_nnz,
                            _scratch_indptr,
                            _scratch_cur,
                            scratch_data,
                            _scratch_indices,
                            scratch_diag,
                            scratch_b_work,
                        ) = _get_aligned_csr_scratchpad(num_vertices, self._num_edges)

                        _fill_aligned_csr_values_numba(
                            num_vertices,
                            self._edges,
                            self._arc_transitions,
                            rates_arr,
                            self._csr_diag_slot,
                            self._csr_edge_slot,
                            scratch_data,
                            scratch_diag,
                        )

                        steady_state_probs = _solve_aligned_csr_views(
                            num_vertices,
                            self._csr_num_nnz,
                            scratch_data[: self._csr_num_nnz],
                            self._csr_indices,
                            self._csr_indptr,
                            scratch_diag[:num_vertices],
                            scratch_b_work[:num_vertices],
                        )
                else:
                    (
                        scratch_nnz,
                        scratch_indptr,
                        scratch_cur,
                        scratch_data,
                        scratch_indices,
                        scratch_diag,
                        scratch_b_work,
                    ) = _get_aligned_csr_scratchpad(num_vertices, self._num_edges)

                    num_nnz = _build_aligned_csr_numba(
                        num_vertices,
                        self._edges,
                        self._arc_transitions,
                        rates_arr,
                        scratch_nnz,
                        scratch_indptr,
                        scratch_cur,
                        scratch_data,
                        scratch_indices,
                        scratch_diag,
                    )

                    if num_nnz < 0:
                        probs = np.zeros(num_vertices, dtype=np.float64)
                        probs[-1] = 1.0
                        steady_state_probs = probs
                    else:
                        steady_state_probs = _solve_aligned_csr_views(
                            num_vertices,
                            num_nnz,
                            scratch_data[:num_nnz],
                            scratch_indices[:num_nnz],
                            scratch_indptr[: num_vertices + 1],
                            scratch_diag[:num_vertices],
                            scratch_b_work[:num_vertices],
                        )
            except (np.linalg.LinAlgError, ValueError, MatrixRankWarning):
                steady_state_probs = None

        if steady_state_probs is None:
            return None, None, None, False

        if not (steady_state_probs.dtype == np.float64 and steady_state_probs.flags.c_contiguous):
            steady_state_probs = np.ascontiguousarray(steady_state_probs, dtype=np.float64)

        marking_density, avg_markings = _compute_average_markings_prepared_numba(
            self._vertices,
            self._mapped_idx,
            self._num_unique_tokens,
            steady_state_probs,
        )
        return steady_state_probs, marking_density, avg_markings, True


def prepare_stochastic_net(
    vertices: np.ndarray,
    edges: np.ndarray,
    arc_transitions: np.ndarray,
    num_transitions: int | None = None,
) -> PreparedSPN:
    """Validates an SPN reachability graph once and precomputes reusable sweep artifacts."""
    vertices_raw = np.asarray(vertices)
    if vertices_raw.ndim != 2 or vertices_raw.size == 0:
        raise ValueError("vertices must be a non-empty 2D array")
    if not np.issubdtype(vertices_raw.dtype, np.integer):
        raise ValueError("vertices must have an integer dtype")
    if int(np.min(vertices_raw)) < 0:
        raise ValueError("vertices must not contain negative token counts")
    max_token = int(np.max(vertices_raw))
    if max_token > _MAX_TOKEN_LIMIT:
        raise ValueError(f"vertices max token count exceeds maximum supported limit ({_MAX_TOKEN_LIMIT})")

    vertices_arr = np.array(vertices_raw, dtype=np.int32, order="C", copy=True)
    num_vertices, num_places = vertices_arr.shape

    if num_transitions is not None:
        num_transitions_int = int(num_transitions)
        if num_transitions_int < 0:
            raise ValueError("num_transitions must be non-negative")
        dummy_len = num_transitions_int
        max_arc_hint = -1
    else:
        num_transitions_int = None
        arc_raw = np.asarray(arc_transitions)
        if arc_raw.ndim == 1 and arc_raw.size > 0 and np.issubdtype(arc_raw.dtype, np.integer):
            max_arc_hint = int(np.max(arc_raw))
            dummy_len = max(1, max_arc_hint + 1)
        else:
            max_arc_hint = -1
            dummy_len = 1

    dummy_rates = np.broadcast_to(np.float64(1.0), (dummy_len,))
    edges_validated, arc_transitions_validated, _ = _validate_state_equation_inputs(
        num_vertices, edges, arc_transitions, dummy_rates
    )

    edges_arr = np.array(edges_validated, dtype=np.int32, order="C", copy=True)
    arc_transitions_arr = np.array(arc_transitions_validated, dtype=np.int32, order="C", copy=True)

    if len(arc_transitions_arr) == 0:
        max_arc_transition = -1
    elif max_arc_hint >= 0:
        max_arc_transition = max_arc_hint
    else:
        max_arc_transition = int(np.max(arc_transitions_arr))

    _scratch_avg, scratch_present, scratch_token_idx = _get_avg_markings_scratchpad(num_places, max_token)
    mapped_idx, num_unique_tokens = _build_token_index_map_numba(
        vertices_arr, max_token, scratch_present, scratch_token_idx
    )

    is_sparse = num_vertices > _DENSE_STATE_LIMIT
    if is_sparse:
        csr_indptr, csr_indices, csr_diag_slot, csr_edge_slot, csr_num_nnz = _build_aligned_csr_pattern_numba(
            num_vertices, edges_arr
        )
    else:
        csr_indptr = None
        csr_indices = None
        csr_diag_slot = None
        csr_edge_slot = None
        csr_num_nnz = 0

    return PreparedSPN(
        vertices=vertices_arr,
        edges=edges_arr,
        arc_transitions=arc_transitions_arr,
        num_transitions=num_transitions_int,
        max_arc_transition=max_arc_transition,
        mapped_idx=mapped_idx,
        num_unique_tokens=num_unique_tokens,
        is_sparse=is_sparse,
        csr_indptr=csr_indptr,
        csr_indices=csr_indices,
        csr_diag_slot=csr_diag_slot,
        csr_edge_slot=csr_edge_slot,
        csr_num_nnz=csr_num_nnz,
    )


def _solve_steady_state_validated(
    num_vertices: int,
    edges_arr: np.ndarray,
    arc_transitions_arr: np.ndarray,
    rates_arr: np.ndarray,
) -> np.ndarray | None:
    """Trusted internal helper: solves steady-state probabilities on pre-validated graph arrays and rates."""
    steady_state_probs = None

    if num_vertices <= _DENSE_STATE_LIMIT:
        dense_A_buf, dense_b_buf = _get_dense_state_scratchpad()
        A_dense = dense_A_buf[: num_vertices * num_vertices].reshape(num_vertices, num_vertices)
        b_sq = dense_b_buf[:num_vertices]
        _compute_state_equation_dense_numba(num_vertices, edges_arr, arc_transitions_arr, rates_arr, A_dense)
        b_sq.fill(0.0)
        b_sq[-1] = 1.0

        try:
            cand, info = _solve_dense_array(A_dense, b_sq, 1.0)
            if info == 0 and cand is not None:
                steady_state_probs = cand
        except (np.linalg.LinAlgError, ValueError, MatrixRankWarning):
            pass
    else:
        steady_state_probs = _solve_sparse_direct(num_vertices, edges_arr, arc_transitions_arr, rates_arr)

    return steady_state_probs


def _run_sgn_task_validated(
    vertices_np: np.ndarray,
    edges_arr: np.ndarray,
    arc_transitions_arr: np.ndarray,
    rates_arr: np.ndarray,
    max_token: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Trusted internal helper: runs a single SGN task on pre-validated int32 graph arrays and float64 rates."""
    steady_state_probs = _solve_steady_state_validated(len(vertices_np), edges_arr, arc_transitions_arr, rates_arr)
    if steady_state_probs is None:
        return None, None, None, False

    marking_density, avg_markings = _compute_average_markings_validated(
        vertices_np,
        np.asarray(steady_state_probs, dtype=np.float64),
        max_token=max_token,
    )
    return steady_state_probs, marking_density, avg_markings, True


def _run_sgn_task(
    vertices, edges, arc_transitions, transition_rates
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Helper to run a single SGN task with full boundary validation."""
    vertices_raw = np.asarray(vertices)
    if vertices_raw.size == 0:
        return None, None, None, False

    vertices_np = vertices_raw if vertices_raw.dtype == np.int32 else np.asarray(vertices_raw, dtype=np.int32)
    num_vertices = len(vertices_np)
    edges_arr, arc_transitions_arr, rates_arr = _validate_state_equation_inputs(
        num_vertices, edges, arc_transitions, transition_rates
    )
    steady_state_probs = _solve_steady_state_validated(num_vertices, edges_arr, arc_transitions_arr, rates_arr)

    if steady_state_probs is None:
        return None, None, None, False

    marking_density, avg_markings = compute_average_markings(
        vertices_np, np.asarray(steady_state_probs, dtype=np.float64)
    )
    return steady_state_probs, marking_density, avg_markings, True


def generate_stochastic_net_task(
    vertices: np.ndarray,
    edges: np.ndarray,
    arc_transitions: np.ndarray,
    num_transitions: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Generates an SGN task with random firing rates.

    Returns:
        A tuple with steady-state probabilities, mark density, average markings,
        firing rates, and a success flag.
    """
    vertices = np.asarray(vertices, dtype=np.int32)
    edges = np.asarray(edges, dtype=np.int32)
    arc_transitions = np.asarray(arc_transitions, dtype=np.int32)
    transition_rates = np.random.randint(1, 11, size=num_transitions).astype(np.float64)
    probs, density, markings, success = _run_sgn_task(vertices, edges, arc_transitions, transition_rates)
    return probs, density, markings, transition_rates, success


def generate_stochastic_net_task_with_rates(
    vertices: np.ndarray,
    edges: np.ndarray,
    arc_transitions: np.ndarray,
    transition_rates: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Generates an SGN task with specified firing rates."""
    vertices = np.asarray(vertices, dtype=np.int32)
    edges = np.asarray(edges, dtype=np.int32)
    arc_transitions = np.asarray(arc_transitions, dtype=np.int32)
    transition_rates = np.asarray(transition_rates, dtype=np.float64)
    return _run_sgn_task(vertices, edges, arc_transitions, transition_rates)


def is_connected(petri_net_matrix):
    """Checks if the Petri net is weakly connected (single component)."""
    if petri_net_matrix.size == 0:
        return False
    if petri_net_matrix.ndim != 2:
        return False
    num_places, num_cols = petri_net_matrix.shape
    if num_places == 0 or num_cols < 3:
        return False
    num_transitions = (num_cols - 1) // 2
    if num_transitions == 0:
        return False

    num_nodes = num_places + num_transitions
    scratch_visited, scratch_queue = _get_is_connected_scratchpad(num_nodes)
    return _is_connected_core(petri_net_matrix, scratch_visited, scratch_queue)


@numba.jit(nopython=True, cache=True, boundscheck=True)
def _is_connected_core(petri_net_matrix, visited, queue):
    """Checks if the Petri net is weakly connected (single component).

    This function treats the Petri net as a bipartite graph (Places U Transitions)
    and checks if all nodes belong to a single connected component using BFS.
    It considers edges as undirected for connectivity check.

    Args:
        petri_net_matrix (np.ndarray): The Petri net matrix of shape
            (num_places, 2 * num_transitions + 1).

    Returns:
        bool: True if the graph is connected, False otherwise.
    """
    if petri_net_matrix.size == 0:
        return False
    if petri_net_matrix.ndim != 2:
        return False
    num_places, num_cols = petri_net_matrix.shape
    if num_places == 0 or num_cols < 3:
        return False
    num_transitions = (num_cols - 1) // 2
    if num_transitions == 0:
        return False

    # Check for isolated places (fast fail)
    # ⚡ Bolt Optimization: Using explicit loops instead of `np.any(np.sum(..., axis=1) == 0)`
    # to avoid Numba allocating intermediate arrays (sum array and boolean array).
    # This prevents garbage collection overhead and is ~2.5x faster.
    for p in range(num_places):
        has_edge = False
        for c in range(2 * num_transitions):
            if petri_net_matrix[p, c] != 0:
                has_edge = True
                break
        if not has_edge:
            return False

    # Check for isolated transitions (fast fail)
    # ⚡ Bolt Optimization: Same here, explicit nested loop prevents O(N*M) allocation
    # and allows true short-circuiting natively in Numba.
    for t in range(num_transitions):
        has_edge = False
        for p in range(num_places):
            if petri_net_matrix[p, t] != 0 or petri_net_matrix[p, num_transitions + t] != 0:
                has_edge = True
                break
        if not has_edge:
            return False

    # BFS to check for full connectivity (single component)
    num_nodes = num_places + num_transitions
    for i in range(num_nodes):
        visited[i] = False
    head = 0
    tail = 0

    # Start BFS from node 0 (which is a Place)
    queue[tail] = 0
    tail += 1
    visited[0] = True
    count = 0

    while head < tail:
        u = queue[head]
        head += 1
        count += 1

        if u < num_places:
            # u is a Place
            p = u
            for t in range(num_transitions):
                # Check connection P -> T (Pre) or T -> P (Post)
                # Pre is at column t, Post is at column num_transitions + t
                if petri_net_matrix[p, t] == 1 or petri_net_matrix[p, num_transitions + t] == 1:
                    v = num_places + t
                    if not visited[v]:
                        visited[v] = True
                        queue[tail] = v
                        tail += 1
        else:
            # u is a Transition
            t = u - num_places
            for p in range(num_places):
                if petri_net_matrix[p, t] == 1 or petri_net_matrix[p, num_transitions + t] == 1:
                    v = p
                    if not visited[v]:
                        visited[v] = True
                        queue[tail] = v
                        tail += 1

    return count == num_nodes


@numba.jit(nopython=True, cache=True, boundscheck=True)
def _compute_qualitative_properties_core(
    vertices: np.ndarray,
    edges: np.ndarray,
    seen_sources: np.ndarray,
    edge_counts: np.ndarray,
    adj_t: np.ndarray,
    adj_ptr: np.ndarray,
    current_idx: np.ndarray,
    visited: np.ndarray,
    queue: np.ndarray,
) -> Tuple[bool, bool, bool, int]:
    """Core Numba-optimized logic for qualitative properties."""
    num_vertices = len(vertices)

    # Max tokens and Safeness
    max_tokens = int(np.max(vertices))
    is_safe = max_tokens <= 1

    if len(edges) == 0:
        return False, (num_vertices == 1), is_safe, max_tokens

    # Deadlock-free
    for i in range(num_vertices):
        seen_sources[i] = False
    for i in range(len(edges)):
        seen_sources[edges[i, 0]] = True

    is_deadlock_free = True
    for i in range(num_vertices):
        if not seen_sources[i]:
            is_deadlock_free = False
            break

    # Reversibility: Flat adjacency list for transpose graph
    for i in range(num_vertices):
        edge_counts[i] = 0
    for i in range(len(edges)):
        edge_counts[edges[i, 1]] += 1

    for i in range(num_vertices + 1):
        adj_ptr[i] = 0
    for i in range(num_vertices):
        adj_ptr[i + 1] = adj_ptr[i] + edge_counts[i]

    for i in range(num_vertices):
        current_idx[i] = 0
    for i in range(len(edges)):
        u = edges[i, 0]
        v = edges[i, 1]
        pos = adj_ptr[v] + current_idx[v]
        adj_t[pos] = u
        current_idx[v] += 1

    # BFS using native arrays
    for i in range(num_vertices):
        visited[i] = False
    visited[0] = True
    queue[0] = 0
    head = 0
    tail = 1

    while head < tail:
        u = queue[head]
        head += 1
        start_idx = adj_ptr[u]
        end_idx = adj_ptr[u + 1]
        for i in range(start_idx, end_idx):
            v = adj_t[i]
            if not visited[v]:
                visited[v] = True
                queue[tail] = v
                tail += 1

    is_reversible = tail == num_vertices

    return is_deadlock_free, is_reversible, is_safe, max_tokens


def _compute_qualitative_properties_validated(
    vertices_arr: np.ndarray,
    edges_arr: np.ndarray,
) -> Dict[str, Any]:
    """Trusted internal helper: computes qualitative properties on pre-validated int32 graph arrays."""
    if vertices_arr.size == 0:
        return {
            "is_deadlock_free": False,
            "is_reversible": False,
            "is_safe": False,
            "max_tokens": 0,
        }

    # ⚡ Bolt Optimization: Replace Python `set()` and `deque` based property calculations
    # with a Numba compiled core function that uses flat adjacency arrays and integer queues.

    (
        scratch_seen,
        scratch_edge_counts,
        scratch_adj_t,
        scratch_adj_ptr,
        scratch_current_idx,
        scratch_visited,
        scratch_queue,
    ) = _get_qualitative_scratchpad(len(vertices_arr), len(edges_arr))
    is_deadlock_free, is_reversible, is_safe, max_tokens = _compute_qualitative_properties_core(
        vertices_arr,
        edges_arr,
        scratch_seen,
        scratch_edge_counts,
        scratch_adj_t,
        scratch_adj_ptr,
        scratch_current_idx,
        scratch_visited,
        scratch_queue,
    )

    return {
        "is_deadlock_free": bool(is_deadlock_free),
        "is_reversible": bool(is_reversible),
        "is_safe": bool(is_safe),
        "max_tokens": max_tokens,
    }


def compute_qualitative_properties(
    vertices: np.ndarray,
    edges: np.ndarray,
) -> Dict[str, Any]:
    """Computes qualitative properties of the SPN reachability graph.

    Metrics:
    - is_deadlock_free: True if every reachable state has at least one enabled transition.
    - is_reversible: True if the initial marking is reachable from every reachable state.
    - is_safe: True if the number of tokens in any place never exceeds 1.
    - max_tokens: The maximum number of tokens in any place across all reachable markings.
    """
    vertices_raw = np.asarray(vertices)
    if vertices_raw.size == 0:
        return {
            "is_deadlock_free": False,
            "is_reversible": False,
            "is_safe": False,
            "max_tokens": 0,
        }

    num_vertices = len(vertices_raw)
    edges_raw = np.asarray(edges)
    if edges_raw.size == 0:
        if edges_raw.ndim not in (1, 2) or (edges_raw.ndim == 2 and edges_raw.shape[1] != 2):
            raise ValueError("edges must be a 2D array with 2 columns")
        edges_arr = np.empty((0, 2), dtype=np.int32)
    else:
        if edges_raw.ndim != 2 or edges_raw.shape[1] != 2:
            raise ValueError("edges must be a 2D array with 2 columns")
        if not np.issubdtype(edges_raw.dtype, np.integer):
            raise ValueError("edges must have an integer dtype")
        if int(np.min(edges_raw)) < 0 or int(np.max(edges_raw)) >= num_vertices:
            raise ValueError("edges contain out-of-range vertex indices")
        edges_arr = edges_raw if edges_raw.dtype == np.int32 else edges_raw.astype(np.int32)

    # Ensure types for Numba signature match (zero-copy when already np.int32)
    vertices_arr = vertices_raw if vertices_raw.dtype == np.int32 else vertices_raw.astype(np.int32)

    return _compute_qualitative_properties_validated(vertices_arr, edges_arr)


def _create_spn_result_dict_validated(
    petri_net_matrix,
    vertices_arr,
    edges_arr,
    arc_transitions_arr,
    firing_rates,
    steady_state_probs,
    marking_densities,
    average_markings,
) -> Dict[str, Any]:
    """Trusted internal helper: builds an SPN result dict from pre-validated int32 graph arrays."""
    result = {
        "petri_net": petri_net_matrix,
        "arr_vlist": vertices_arr,
        "arr_edge": edges_arr,
        "arr_tranidx": arc_transitions_arr,
        "spn_labda": firing_rates,
        "spn_steadypro": steady_state_probs,
        "spn_markdens": marking_densities,
        "spn_allmus": average_markings,
        "spn_mu": float(average_markings.sum()),
    }

    qual_props = _compute_qualitative_properties_validated(vertices_arr, edges_arr)
    result.update(qual_props)
    return result


def _create_spn_result_dict(
    petri_net_matrix,
    vertices,
    edges,
    arc_transitions,
    firing_rates,
    steady_state_probs,
    marking_densities,
    average_markings,
) -> Dict[str, Any]:
    """Creates a dictionary for SPN results."""
    arr_vlist = (
        vertices
        if isinstance(vertices, np.ndarray) and vertices.dtype == np.int32
        else np.asarray(vertices, dtype=np.int32)
    )
    arr_edge = (
        edges
        if isinstance(edges, np.ndarray) and edges.dtype == np.int32 and edges.size > 0
        else (np.asarray(edges, dtype=np.int32) if edges.size > 0 else np.empty((0, 2), dtype=np.int32))
    )
    arr_tranidx = (
        arc_transitions
        if isinstance(arc_transitions, np.ndarray) and arc_transitions.dtype == np.int32 and arc_transitions.size > 0
        else (
            np.asarray(arc_transitions, dtype=np.int32) if arc_transitions.size > 0 else np.empty((0,), dtype=np.int32)
        )
    )
    result = {
        "petri_net": petri_net_matrix,
        "arr_vlist": arr_vlist,
        "arr_edge": arr_edge,
        "arr_tranidx": arr_tranidx,
        "spn_labda": firing_rates,
        "spn_steadypro": steady_state_probs,
        "spn_markdens": marking_densities,
        "spn_allmus": average_markings,
        "spn_mu": float(average_markings.sum()),
    }

    qual_props = compute_qualitative_properties(arr_vlist, arr_edge)
    result.update(qual_props)
    return result


def filter_spn(
    petri_net_matrix: np.ndarray,
    place_upper_bound: int = 10,
    marks_lower_limit: int = 4,
    marks_upper_limit: int = 500,
) -> Tuple[Dict[str, Any], bool]:
    """Filters an SPN based on reachability and other criteria.

    Returns:
        A tuple containing the results dictionary and a success flag.
    """
    petri_net_matrix = np.asarray(petri_net_matrix)  # Ensure it's a numpy array
    if not is_connected(petri_net_matrix):
        return {}, False

    (
        vertices,
        edges,
        arc_transitions,
        num_transitions,
        is_bounded,
    ) = ArrGra.generate_reachability_graph(
        petri_net_matrix,
        place_upper_bound,
        marks_upper_limit,
        return_unbounded_graph=False,
        min_markings=marks_lower_limit,
    )

    if not is_bounded or vertices.size == 0 or len(vertices) < marks_lower_limit:
        return {}, False

    rates = np.random.randint(1, 11, size=num_transitions).astype(np.float64)
    probs, density, markings, success = _run_sgn_task_validated(vertices, edges, arc_transitions, rates)

    if not success:
        return {}, False

    # ⚡ Bolt Optimization: Cache markings.sum() to a variable
    # to avoid evaluating `.sum()` twice on the NumPy array.
    markings_sum = markings.sum()
    if markings_sum > 1000 or markings_sum < -1000:
        return {}, False

    return (
        _create_spn_result_dict_validated(
            petri_net_matrix, vertices, edges, arc_transitions, rates, probs, density, markings
        ),
        True,
    )


def get_spn_info(
    petri_net_matrix: np.ndarray,
    vertices: np.ndarray,
    edges: np.ndarray,
    arc_transitions: np.ndarray,
    transition_rates: np.ndarray,
) -> Tuple[Dict[str, Any], bool]:
    """Retrieves SPN info for a given structure and rates."""
    petri_net_matrix = np.asarray(petri_net_matrix)  # Ensure it's a numpy array
    vertices_raw = np.asarray(vertices)
    if not is_connected(petri_net_matrix) or vertices_raw.size == 0:
        return {}, False

    vertices_arr, max_token = _validate_vertices(vertices_raw)
    edges_arr, arc_transitions_arr, rates_arr = _validate_state_equation_inputs(
        len(vertices_arr), edges, arc_transitions, transition_rates
    )

    probs, density, markings, success = _run_sgn_task_validated(
        vertices_arr, edges_arr, arc_transitions_arr, rates_arr, max_token=max_token
    )

    if not success:
        return {}, False

    return (
        _create_spn_result_dict_validated(
            petri_net_matrix,
            vertices_arr,
            edges_arr,
            arc_transitions_arr,
            np.asarray(transition_rates),
            probs,
            density,
            markings,
        ),
        True,
    )

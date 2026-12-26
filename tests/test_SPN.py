import numpy as np
import pytest
from scipy.sparse import csc_array
from spn_datasets.generator.SPN import (
    is_connected,
    compute_state_equation,
    solve_for_steady_state,
    compute_average_markings,
    generate_stochastic_net_task,
    filter_spn,
    get_spn_info,
    _compute_state_equation_numba,
    compute_qualitative_properties,
)


def test_is_connected_positive():
    """Test that a connected Petri net is correctly identified."""
    # 2 places, 2 transitions, last column is initial marking
    petri_net_matrix = np.array([[1, 0, 0, 1, 1], [0, 1, 1, 0, 0]])  # P1: T1 -> P1, T2 -> P1  # P2: T2 -> P2
    assert is_connected(petri_net_matrix) is True


def test_is_connected_isolated_place():
    """Test that a Petri net with an isolated place is correctly identified."""
    petri_net_matrix = np.array([[1, 0, 1, 0, 1], [0, 0, 0, 0, 0], [0, 1, 0, 1, 0]])  # Isolated place
    assert is_connected(petri_net_matrix) is False


def test_is_connected_isolated_transition():
    """Test that a Petri net with an isolated transition is correctly identified."""
    # 2 places, 3 transitions, last column is initial marking
    # T2 is isolated
    petri_net_matrix = np.array(
        [[1, 0, 0, 0, 0, 1, 1], [0, 0, 1, 0, 0, 1, 0]]  # P1: T1 -> P1, T3 -> P1  # P2: T3 -> P2
    )
    assert is_connected(petri_net_matrix) is False


def test_is_connected_empty():
    """Test that an empty Petri net is correctly identified as not connected."""
    petri_net_matrix = np.array([])
    assert is_connected(petri_net_matrix) is False


def test_is_connected_single_place_no_transitions():
    """Test a Petri net with a single place and no transitions."""
    # 1 place, 0 transitions, last column is initial marking
    petri_net_matrix = np.array([[1]])
    assert is_connected(petri_net_matrix) is False


def test_compute_state_equation():
    """Test the computation of the state equation."""
    vertices = np.array([np.array([1, 0]), np.array([0, 1])])
    edges = np.array([[0, 1]])
    arc_transitions = np.array([0])
    lambda_values = np.array([2.0])
    state_matrix, target_vector = compute_state_equation(vertices, edges, arc_transitions, lambda_values)

    assert state_matrix.shape == (2, 2)
    assert target_vector.shape == (2,)
    # The new optimized function directly returns A_sq and b_sq where row 0 is removed.
    # original matrix:
    # [[-2, 0],
    #  [2, 0],
    #  [1, 1]]
    # A_sq:
    # [[2, 0],
    #  [1, 1]]
    assert np.allclose(state_matrix.toarray(), np.array([[2.0, 0.0], [1.0, 1.0]]))
    assert np.allclose(target_vector, np.array([0.0, 1.0]))


def test_solve_for_steady_state():
    """Test solving for steady-state probabilities."""
    state_matrix = np.array([[-2.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
    state_matrix_sparse = csc_array(state_matrix)
    target_vector = np.array([0.0, 0.0, 1.0])
    probs = solve_for_steady_state(state_matrix_sparse, target_vector)
    assert probs is not None
    assert len(probs) == 2
    assert np.isclose(np.sum(probs), 1.0)


def test_solve_for_steady_state_no_solution():
    """Test solve_for_steady_state when no solution is found."""
    # This matrix is singular, which should cause lsmr to fail to converge
    state_matrix = csc_array(np.array([[0.0, 0.0], [0.0, 0.0]]))
    target_vector = np.array([1.0, 1.0])
    probs = solve_for_steady_state(state_matrix, target_vector)
    assert probs is None


def test_compute_average_markings():
    """Test the calculation of average markings."""
    vertices = np.array([[1, 0], [0, 1], [1, 1]])
    steady_state_probs = np.array([0.25, 0.25, 0.5])
    _, avg_markings = compute_average_markings(vertices, steady_state_probs)
    assert np.allclose(avg_markings, np.array([0.75, 0.75]))


def test_generate_stochastic_net_task():
    """Test the generation of a stochastic net task."""
    vertices = np.array([np.array([1, 0]), np.array([0, 1])])
    edges = np.array([[0, 1]])
    arc_transitions = np.array([0])
    num_transitions = 1
    _, _, markings, _, success = generate_stochastic_net_task(vertices, edges, arc_transitions, num_transitions)
    assert success is True
    assert markings is not None


def test_filter_spn_unconnected():
    """Test filter_spn with an unconnected petri net."""
    petri_net_matrix = np.array([[1]])
    _, success = filter_spn(petri_net_matrix)
    assert success is False


def test_get_spn_info_unconnected():
    """Test get_spn_info with an unconnected petri net."""
    petri_net_matrix = np.array([[1]])
    _, success = get_spn_info(petri_net_matrix, [], [], [], np.array([]))
    assert success is False


from scipy.sparse import coo_array


def test_compute_state_equation_numba():
    """Test the Numba-optimized state equation computation."""
    num_vertices = 2
    edges = np.array([[0, 1]])
    arc_transitions = np.array([0])
    lambda_values = np.array([2.0])
    scratch_nnz = np.empty(num_vertices * 2, dtype=np.int32)
    scratch_indptr = np.empty((num_vertices * 2) + 1, dtype=np.int32)
    scratch_cur = np.empty(num_vertices * 2, dtype=np.int32)
    scratch_data = np.empty((len(edges) * 2 + num_vertices) * 2, dtype=np.float64)
    scratch_indices = np.empty((len(edges) * 2 + num_vertices) * 2, dtype=np.int32)

    num_nnz = _compute_state_equation_numba(
        num_vertices,
        edges,
        arc_transitions,
        lambda_values,
        scratch_nnz,
        scratch_indptr,
        scratch_cur,
        scratch_data,
        scratch_indices,
    )
    data = scratch_data[:num_nnz]
    indices = scratch_indices[:num_nnz]
    indptr = scratch_indptr[: num_vertices + 1]

    from scipy.sparse import csr_array

    state_matrix = csr_array((data, indices, indptr), shape=(num_vertices, num_vertices)).toarray()

    expected_matrix = np.array([[2.0, 0.0], [1.0, 1.0]])
    assert np.allclose(state_matrix, expected_matrix)


def test_compute_qualitative_properties_simple_cycle():
    """Test qualitative properties on a simple cycle 0 <-> 1."""
    vertices = np.array([np.array([1, 0]), np.array([0, 1])])
    edges = np.array([[0, 1], [1, 0]])
    props = compute_qualitative_properties(vertices, edges)

    assert props["is_deadlock_free"] is True
    assert props["is_reversible"] is True
    assert props["is_safe"] is True
    assert props["max_tokens"] == 1


def test_compute_qualitative_properties_deadlock():
    """Test qualitative properties with a deadlock 0 -> 1 -> 2 (stuck)."""
    vertices = np.array([np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])])
    edges = np.array([[0, 1], [1, 2]])
    props = compute_qualitative_properties(vertices, edges)

    assert props["is_deadlock_free"] is False
    assert props["is_reversible"] is False
    assert props["max_tokens"] == 1


def test_compute_qualitative_properties_unsafe():
    """Test qualitative properties with unsafe marking."""
    vertices = np.array([np.array([1, 0]), np.array([0, 2])])
    edges = np.array([[0, 1], [1, 0]])
    props = compute_qualitative_properties(vertices, edges)

    assert props["is_safe"] is False
    assert props["max_tokens"] == 2


def test_compute_qualitative_properties_no_edges():
    """Test qualitative properties with no edges (single state)."""
    vertices = np.array([np.array([1])])
    edges = np.empty((0, 2), dtype=int)
    props = compute_qualitative_properties(vertices, edges)

    # If only one state and no transitions, it's effectively a deadlock
    # unless there are no transitions defined in the system at all.
    # But from reachability graph perspective, if it can't move, it's a deadlock.
    assert props["is_deadlock_free"] is False
    # Reversibility: Can reach M0 from M0? Yes.
    assert props["is_reversible"] is True


def test_compute_qualitative_properties_disconnected_reachability():
    """Test reversibility with disconnected components (impossible in reachability from M0, but testing graph logic)."""
    # 0 -> 1, 2 (2 is unreachable from 0, but passed in vertices list)
    # This simulates a graph where not all nodes can reach back to 0.
    vertices = np.array([np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])])
    edges = np.array([[0, 1], [1, 0], [2, 2]])

    # In a real reachability graph generated from M0 (0), 2 wouldn't be there.
    # But if we pass it manually:
    props = compute_qualitative_properties(vertices, edges)

    # 2 cannot reach 0. So not reversible.
    assert props["is_reversible"] is False
    assert props["is_deadlock_free"] is True  # All nodes have outgoing edges.


@pytest.mark.parametrize("n", [129, 256, 500])
def test_solve_for_steady_state_large_full_rank_spn(n):
    """Regression test: full-rank ergodic SPN systems at n=129, 256, 500 solve accurately and fast."""
    import time

    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    # Ergodic cycle with forward rate 2.0 and backward rate 1.0
    forward_edges = np.column_stack((np.arange(n, dtype=np.int32), (np.arange(n, dtype=np.int32) + 1) % n))
    backward_edges = np.column_stack(((np.arange(n, dtype=np.int32) + 1) % n, np.arange(n, dtype=np.int32)))
    edges = np.vstack((forward_edges, backward_edges))
    arc_transitions = np.concatenate((np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)))
    lambda_values = np.array([2.0, 1.0], dtype=np.float64)

    A_sq, b_sq = compute_state_equation(vertices, edges, arc_transitions, lambda_values)
    assert A_sq.shape == (n, n)

    t0 = time.perf_counter()
    probs = solve_for_steady_state(A_sq, b_sq)
    elapsed = time.perf_counter() - t0

    assert probs is not None
    assert probs.shape == (n,)
    assert np.all(probs >= 0.0)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-6)
    assert np.linalg.norm(A_sq @ probs - b_sq) < 1e-3
    # Symmetric ring with uniform forward/backward rates has uniform steady-state 1/n
    assert np.allclose(probs, np.full(n, 1.0 / n), atol=1e-3)
    assert elapsed < 1.0


@pytest.mark.parametrize("n", [129, 256, 500])
def test_solve_for_steady_state_large_rank_deficient_spn(n):
    """Regression test: rank-deficient SPN systems at n=129, 256, 500 solve cleanly with bounded latency."""
    import time

    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    mid = n // 2
    # Two disconnected recurrent cycles (0..mid-1 and mid..n-1) => rank-deficient generator
    # where state n-1 is non-absorbing so the dense SVD fallback path is exercised if Krylov stalls.
    c1_src = np.arange(0, mid, dtype=np.int32)
    c1_dst = (c1_src + 1) % mid
    c2_src = np.arange(mid, n, dtype=np.int32)
    c2_dst = mid + ((c2_src - mid + 1) % (n - mid))
    edges = np.vstack((np.column_stack((c1_src, c1_dst)), np.column_stack((c2_src, c2_dst))))
    arc_transitions = np.zeros(len(edges), dtype=np.int32)
    lambda_values = np.array([3.0], dtype=np.float64)

    A_sq, b_sq = compute_state_equation(vertices, edges, arc_transitions, lambda_values)
    assert A_sq.shape == (n, n)

    t0 = time.perf_counter()
    probs = solve_for_steady_state(A_sq, b_sq)
    elapsed = time.perf_counter() - t0

    assert probs is not None
    assert probs.shape == (n,)
    assert np.all(probs >= 0.0)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-6)
    assert np.linalg.norm(A_sq @ probs - b_sq) < 1e-3
    assert elapsed < 1.0


@pytest.mark.parametrize("n", [129, 256, 500])
def test_solve_for_steady_state_dense_in_csr_no_cliff(n):
    """Regression test: medium dense-in-CSR matrices (129..500) avoid the n=129 latency cliff."""
    import time
    from scipy.sparse import csr_array

    rng = np.random.default_rng(123 + n)
    A_sq = csr_array(rng.random((n, n)))
    b_sq = np.zeros(n, dtype=np.float64)
    b_sq[-1] = 1.0

    t0 = time.perf_counter()
    probs = solve_for_steady_state(A_sq, b_sq)
    elapsed = time.perf_counter() - t0

    assert probs is not None
    assert probs.shape == (n,)
    assert np.all(probs >= 0.0)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-6)
    assert elapsed < 0.5


def test_solve_for_steady_state_above_512_sparse_and_inconsistent():
    """Test sparse n > 512 Krylov path and inconsistent n=129 system returning None."""
    from scipy.sparse import csr_array

    n = 600
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    edges = np.vstack(
        (
            np.column_stack((np.arange(n, dtype=np.int32), (np.arange(n, dtype=np.int32) + 1) % n)),
            np.column_stack(((np.arange(n, dtype=np.int32) + 1) % n, np.arange(n, dtype=np.int32))),
        )
    )
    arc_transitions = np.concatenate((np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)))
    lambda_values = np.array([2.0, 1.0], dtype=np.float64)
    A_sq, b_sq = compute_state_equation(vertices, edges, arc_transitions, lambda_values)

    probs = solve_for_steady_state(A_sq, b_sq)
    assert probs is not None
    assert probs.shape == (n,)
    assert np.all(probs >= 0.0)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-6)
    assert np.linalg.norm(A_sq @ probs - b_sq) < 1e-3

    # Inconsistent 129x129 zero matrix must return None
    zero_mat = csr_array((129, 129), dtype=np.float64)
    b_inconsistent = np.ones(129, dtype=np.float64)
    assert solve_for_steady_state(zero_mat, b_inconsistent) is None

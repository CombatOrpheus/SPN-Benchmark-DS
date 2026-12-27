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


def test_run_sgn_task_dense_fast_path_matches_csr_normal_graph():
    """Dense fast path matches baseline CSR assembly and solve for normal small graphs."""
    from spn_datasets.generator.SPN import _run_sgn_task

    vertices = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.int32)
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [1, 0], [2, 1]], dtype=np.int32)
    arc_transitions = np.array([0, 1, 2, 3, 4, 1], dtype=np.int32)
    rates = np.array([2.5, 1.5, 3.0, 4.0, 0.5], dtype=np.float64)

    probs_dense, density_dense, avg_dense, success = _run_sgn_task(vertices, edges, arc_transitions, rates)
    assert success is True

    A_csr, b_csr = compute_state_equation(vertices, edges, arc_transitions, rates)
    probs_csr = solve_for_steady_state(A_csr, b_csr)
    density_csr, avg_csr = compute_average_markings(vertices, probs_csr)

    assert np.allclose(probs_dense, probs_csr, atol=1e-12, rtol=0.0)
    assert np.allclose(density_dense, density_csr, atol=1e-12, rtol=0.0)
    assert np.allclose(avg_dense, avg_csr, atol=1e-12, rtol=0.0)


def test_run_sgn_task_dense_fast_path_duplicate_edges_and_self_loops():
    """Dense fast path merges duplicate edges and self-loops identically to CSR sum_duplicates."""
    from spn_datasets.generator.SPN import _run_sgn_task

    vertices = np.array([[2, 0], [1, 1], [0, 2]], dtype=np.int32)
    # Duplicate edges (0 -> 1) and (1 -> 2) with different transitions, plus a self-loop (1 -> 1)
    edges = np.array(
        [[0, 1], [0, 1], [1, 2], [1, 2], [2, 0], [1, 1]],
        dtype=np.int32,
    )
    arc_transitions = np.array([0, 1, 2, 0, 3, 1], dtype=np.int32)
    rates = np.array([1.2, 3.4, 2.1, 5.0], dtype=np.float64)

    probs_dense, _, _, success = _run_sgn_task(vertices, edges, arc_transitions, rates)
    assert success is True

    A_csr, b_csr = compute_state_equation(vertices, edges, arc_transitions, rates)
    probs_csr = solve_for_steady_state(A_csr, b_csr)

    assert np.allclose(probs_dense, probs_csr, atol=1e-12, rtol=0.0)


def test_run_sgn_task_singular_system_triggers_sparse_fallback():
    """Singular small systems reuse A_dense in place without invoking compute_state_equation and match CSR output."""
    from unittest.mock import patch
    from spn_datasets.generator import SPN

    # Disconnected two-component Markov chain (0 <-> 1 and 2 <-> 3) has a singular steady-state matrix.
    vertices = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int32)
    edges = np.array([[0, 1], [1, 0], [2, 3], [3, 2]], dtype=np.int32)
    arc_transitions = np.array([0, 1, 0, 1], dtype=np.int32)
    rates = np.array([2.0, 3.0], dtype=np.float64)

    A_csr, b_csr = compute_state_equation(vertices, edges, arc_transitions, rates)
    probs_csr = solve_for_steady_state(A_csr, b_csr)

    with patch.object(SPN, "compute_state_equation", wraps=SPN.compute_state_equation) as spy_compute:
        probs_task, _, _, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)
        assert spy_compute.call_count == 0

    if probs_csr is None:
        assert success is False
        assert probs_task is None
    else:
        assert success is True
        assert np.allclose(probs_task, probs_csr, atol=1e-12, rtol=0.0)


def test_run_sgn_task_large_system_uses_sparse_path():
    """Systems with N > 128 use the direct sparse helper without compute_state_equation or _align_shifted_csr_rows."""
    from unittest.mock import patch
    from spn_datasets.generator import SPN

    n = 135
    vertices = np.column_stack([np.arange(n, dtype=np.int32), np.arange(n, 0, -1, dtype=np.int32)])
    # Simple ergodic ring 0 -> 1 -> ... -> n-1 -> 0
    edges = np.column_stack([np.arange(n, dtype=np.int32), (np.arange(n, dtype=np.int32) + 1) % n])
    arc_transitions = np.zeros(n, dtype=np.int32)
    rates = np.array([2.0], dtype=np.float64)

    A_csr, b_csr = compute_state_equation(vertices, edges, arc_transitions, rates)
    probs_csr = solve_for_steady_state(A_csr, b_csr)
    assert probs_csr is not None

    with (
        patch.object(SPN, "_solve_sparse_direct", wraps=SPN._solve_sparse_direct) as spy_direct,
        patch.object(
            SPN, "compute_state_equation", side_effect=AssertionError("compute_state_equation should not be called")
        ),
        patch.object(
            SPN, "_align_shifted_csr_rows", side_effect=AssertionError("_align_shifted_csr_rows should not be called")
        ),
    ):
        probs_task, _, _, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)
        assert spy_direct.call_count == 1

    assert success is True
    assert np.allclose(probs_task, probs_csr, atol=1e-4, rtol=0.0)


def test_run_sgn_task_bypasses_compute_state_equation_for_small_graphs():
    """Regression guard: _run_sgn_task does not call compute_state_equation when N <= 128 and dense solve succeeds."""
    from unittest.mock import patch
    from spn_datasets.generator import SPN

    vertices = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int32)
    edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
    arc_transitions = np.array([0, 1, 2], dtype=np.int32)
    rates = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    with patch.object(SPN, "compute_state_equation", side_effect=AssertionError("CSR path should not be called")):
        probs, density, avg, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)

    assert success is True
    assert probs is not None
    assert density is not None
    assert avg is not None
    assert np.isclose(probs.sum(), 1.0)


def test_run_sgn_task_dense_returns_independent_arrays():
    """Consecutive dense solves in the same thread must not mutate earlier returned probability arrays."""
    from spn_datasets.generator.SPN import _run_sgn_task

    vertices = np.array([[1, 0], [0, 1]], dtype=np.int32)
    edges = np.array([[0, 1], [1, 0]], dtype=np.int32)
    arc_transitions = np.array([0, 1], dtype=np.int32)

    probs1, _, _, ok1 = _run_sgn_task(vertices, edges, arc_transitions, np.array([1.0, 3.0]))
    probs1_copy = probs1.copy()
    probs2, _, _, ok2 = _run_sgn_task(vertices, edges, arc_transitions, np.array([3.0, 1.0]))

    assert ok1 and ok2
    assert np.allclose(probs1, probs1_copy, atol=0.0, rtol=0.0)
    assert not np.allclose(probs1, probs2)


def test_run_sgn_task_absorbing_final_state_scratchpad_isolation():
    """Absorbing final-state shortcut on a singular small system isolates returned probs from scratchpad buffers."""
    from unittest.mock import patch
    from spn_datasets.generator import SPN

    # State 0 is isolated, state 1 transitions to absorbing state 2.
    # Columns 0 and 2 are identical ([0, 0, 1]), so A_dense is singular while A_dense @ b_sq == b_sq.
    vertices = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32)
    edges = np.array([[1, 2]], dtype=np.int32)
    arc_transitions = np.array([0], dtype=np.int32)
    rates = np.array([2.0], dtype=np.float64)

    A_csr, b_csr = compute_state_equation(vertices, edges, arc_transitions, rates)
    probs_csr = solve_for_steady_state(A_csr, b_csr)
    assert probs_csr is not None

    with patch.object(SPN, "compute_state_equation", wraps=SPN.compute_state_equation) as spy_compute:
        probs_abs, _, _, ok_abs = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)
        assert spy_compute.call_count == 0

    assert ok_abs is True
    assert np.allclose(probs_abs, probs_csr, atol=1e-12, rtol=0.0)
    assert np.allclose(probs_abs, np.array([0.0, 0.0, 1.0]), atol=1e-12, rtol=0.0)
    assert not np.shares_memory(probs_abs, SPN._spn_scratchpad.dense_b)

    # Run another dense solve on the same thread with a different size to ensure probs_abs is not mutated.
    probs_abs_copy = probs_abs.copy()
    v2 = np.array([[1, 0], [0, 1]], dtype=np.int32)
    e2 = np.array([[0, 1], [1, 0]], dtype=np.int32)
    t2 = np.array([0, 1], dtype=np.int32)
    _, _, _, ok2 = SPN._run_sgn_task(v2, e2, t2, np.array([1.0, 4.0], dtype=np.float64))
    assert ok2 is True
    assert np.allclose(probs_abs, probs_abs_copy, atol=0.0, rtol=0.0)


def test_run_sgn_task_unsolvable_small_system_returns_failure():
    """Unsolvable small systems (n <= 128) return (None, None, None, False) without calling CSR fallback."""
    from unittest.mock import patch
    from spn_datasets.generator import SPN

    vertices = np.array([[1, 0], [0, 1]], dtype=np.int32)
    edges = np.array([[0, 1], [1, 0]], dtype=np.int32)
    arc_transitions = np.array([0, 1], dtype=np.int32)
    nan_rates = np.array([np.nan, 1.0], dtype=np.float64)

    with patch.object(SPN, "compute_state_equation", wraps=SPN.compute_state_equation) as spy_compute:
        res_nan = SPN._run_sgn_task(vertices, edges, arc_transitions, nan_rates)
        assert spy_compute.call_count == 0
    assert res_nan == (None, None, None, False)

    with (
        patch.object(SPN, "compute_state_equation", wraps=SPN.compute_state_equation) as spy_compute,
        patch.object(SPN, "_solve_dense_array", return_value=(None, -1)),
    ):
        res_fail = SPN._run_sgn_task(vertices, edges, arc_transitions, np.array([1.0, 2.0], dtype=np.float64))
        assert spy_compute.call_count == 0
    assert res_fail == (None, None, None, False)


def test_run_sgn_task_dense_limit_boundary_routes_to_sparse():
    """Systems with n == _DENSE_STATE_LIMIT + 1 (129) route to _solve_sparse_direct without compute_state_equation."""
    from unittest.mock import patch
    from spn_datasets.generator import SPN

    n = SPN._DENSE_STATE_LIMIT + 1
    vertices = np.column_stack([np.arange(n, dtype=np.int32), np.arange(n, 0, -1, dtype=np.int32)])
    edges = np.column_stack([np.arange(n, dtype=np.int32), (np.arange(n, dtype=np.int32) + 1) % n])
    arc_transitions = np.zeros(n, dtype=np.int32)
    rates = np.array([2.0], dtype=np.float64)

    with (
        patch.object(SPN, "_solve_sparse_direct", wraps=SPN._solve_sparse_direct) as spy_direct,
        patch.object(
            SPN, "compute_state_equation", side_effect=AssertionError("compute_state_equation should not be called")
        ),
        patch.object(
            SPN, "_align_shifted_csr_rows", side_effect=AssertionError("_align_shifted_csr_rows should not be called")
        ),
    ):
        probs, density, avg, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)
        assert spy_direct.call_count == 1

    assert success is True
    assert probs is not None and density is not None and avg is not None
    assert np.isclose(probs.sum(), 1.0)


@pytest.mark.parametrize("k_tokens", [16, 22, 34])
def test_solve_for_steady_state_numba_matches_scipy_bicgstab(k_tokens):
    """Numba CSR Jacobi-BiCGSTAB matches baseline scipy.sparse.linalg.bicgstab within 1e-12 L1 on real ergodic SPNs."""
    from scipy.sparse.linalg import bicgstab, LinearOperator
    from spn_datasets.generator.ArrivableGraph import generate_reachability_graph
    from spn_datasets.generator.SPN import _align_shifted_csr_rows

    # Real 3-place, 6-transition P-invariant SPN with k_tokens -> n = (k+1)(k+2)/2 states (153, 276, 630)
    pre = np.array([[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]], dtype=np.int32)
    post = np.array([[0, 1, 0, 0, 0, 1], [0, 0, 1, 1, 0, 0], [1, 0, 0, 0, 1, 0]], dtype=np.int32)
    m0 = np.array([[k_tokens // 2], [k_tokens - k_tokens // 2], [0]], dtype=np.int32)
    petri_net = np.hstack([pre, post, m0])

    vertices, edges, arc_transitions, _, bounded = generate_reachability_graph(
        petri_net, place_upper_limit=k_tokens + 1, max_markings_to_explore=1000, return_unbounded_graph=False
    )
    assert bounded is True
    n = len(vertices)
    assert n > 128

    lambda_values = np.array([1.2, 4.7, 2.3, 6.1, 1.9, 3.8], dtype=np.float64)
    A_sq, b_sq = compute_state_equation(vertices, edges, arc_transitions, lambda_values)
    probs_numba = solve_for_steady_state(A_sq, b_sq)
    assert probs_numba is not None

    # Baseline SciPy bicgstab with Python lambda LinearOperator
    A_work, b_work, diag = _align_shifted_csr_rows(A_sq, b_sq)
    inv_diag = np.ones(n, dtype=np.float64)
    nz_mask = np.abs(diag) > 1e-12
    inv_diag[nz_mask] = 1.0 / diag[nz_mask]
    M = LinearOperator((n, n), matvec=lambda v: inv_diag * v, dtype=np.float64)
    cand, info = bicgstab(A_work, b_work, rtol=1e-5, atol=1e-5, maxiter=min(200, n), M=M)
    assert info == 0
    cand = cand.ravel()
    cand[cand < 0] = 0
    probs_scipy = cand / cand.sum()

    l1_diff = float(np.sum(np.abs(probs_numba - probs_scipy)))
    assert l1_diff < 1e-12


def test_solve_for_steady_state_sparse_returns_independent_arrays():
    """Consecutive n > 128 solves in the same thread must not alias or mutate earlier returned arrays."""
    n = 160
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    idx = np.arange(n, dtype=np.int32)
    edges = np.vstack((np.column_stack((idx, (idx + 1) % n)), np.column_stack(((idx + 1) % n, idx))))
    arc_transitions = np.concatenate((np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)))

    A1, b1 = compute_state_equation(vertices, edges, arc_transitions, np.array([2.0, 1.0]))
    # Asymmetric transition rates on edge 0 -> 1 to produce distinct steady-state distributions
    arc_transitions_asym = arc_transitions.copy()
    arc_transitions_asym[0] = 2
    A2, b2 = compute_state_equation(vertices, edges, arc_transitions_asym, np.array([1.0, 5.0, 9.0]))

    probs1 = solve_for_steady_state(A1, b1)
    assert probs1 is not None
    probs1_snapshot = probs1.copy()

    probs2 = solve_for_steady_state(A2, b2)
    assert probs2 is not None
    assert not np.shares_memory(probs1, probs2)
    assert np.array_equal(probs1, probs1_snapshot)
    assert not np.allclose(probs1, probs2)


def test_bicgstab_csr_jacobi_numba_breakdown_returns_nonzero():
    """The Numba BiCGSTAB kernel reports non-zero breakdown status on zero/singular matrices without crashing."""
    from scipy.sparse import csr_array
    from spn_datasets.generator.SPN import _bicgstab_csr_jacobi_numba, _get_bicgstab_scratchpad

    n = 140
    zero_mat = csr_array((n, n), dtype=np.float64)
    b = np.ones(n, dtype=np.float64)
    diag = zero_mat.diagonal()
    bufs = _get_bicgstab_scratchpad(n)

    info = _bicgstab_csr_jacobi_numba(
        n,
        zero_mat.data,
        zero_mat.indices,
        zero_mat.indptr,
        diag,
        b,
        1e-5,
        1e-5,
        min(200, n),
        *bufs,
    )
    assert info != 0
    assert solve_for_steady_state(zero_mat, b) is None


@pytest.mark.parametrize("prefer", ["threads", "processes"])
def test_solve_for_steady_state_sparse_concurrent_joblib(prefer):
    """Concurrent joblib workers produce deterministic, independent probability vectors without scratchpad races."""
    from joblib import Parallel, delayed

    n = 180
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    idx = np.arange(n, dtype=np.int32)
    edges = np.vstack(
        (
            np.column_stack((idx, (idx + 1) % n)),
            np.column_stack(((idx + 1) % n, idx)),
            np.column_stack((idx, (idx + 5) % n)),
        )
    )
    rng = np.random.default_rng(2026)
    arc_transitions = rng.integers(0, 4, size=len(edges), dtype=np.int32)

    systems = []
    expected = []
    for k in range(12):
        rates = np.array([1.0 + k * 0.3, 2.0 + (k % 3), 3.5, 0.8 + k * 0.1], dtype=np.float64)
        A_sq, b_sq = compute_state_equation(vertices, edges, arc_transitions, rates)
        systems.append((A_sq, b_sq))
        ref = solve_for_steady_state(A_sq, b_sq)
        assert ref is not None
        expected.append(ref)

    results = Parallel(n_jobs=4, prefer=prefer)(delayed(solve_for_steady_state)(A, b) for A, b in systems)

    assert len(results) == len(expected)
    for res, ref in zip(results, expected):
        assert res is not None
        assert np.allclose(res, ref, atol=1e-12, rtol=0.0)
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            assert not np.shares_memory(results[i], results[j])


def test_verify_and_normalize_dense_numba_status_codes():
    """_verify_and_normalize_dense_numba returns 0 on valid, 1 on NaN/bad residual, and 2 on zero-sum."""
    from spn_datasets.generator.SPN import _verify_and_normalize_dense_numba

    A = np.eye(3, dtype=np.float64)
    b = np.array([0.6, 0.4, -1e-12], dtype=np.float64)

    cand_ok = b.copy()
    assert _verify_and_normalize_dense_numba(A, b, cand_ok, 1e-4) == 0
    assert cand_ok[2] == 0.0
    assert np.allclose(cand_ok, np.array([0.6, 0.4, 0.0]), atol=1e-15, rtol=0.0)

    cand_nan = np.array([0.5, np.nan, 0.5], dtype=np.float64)
    assert _verify_and_normalize_dense_numba(A, b, cand_nan, 1e-4) == 1

    cand_bad_res = np.array([0.5, 0.5, 0.0], dtype=np.float64)
    assert _verify_and_normalize_dense_numba(A, b, cand_bad_res, 1e-4) == 1

    b_neg = np.array([-1.0, -2.0, 1e-12], dtype=np.float64)
    cand_zero_sum = b_neg.copy()
    assert _verify_and_normalize_dense_numba(A, b_neg, cand_zero_sum, 1e-4) == 2


def test_solve_dense_array_normal_and_zero_warnings():
    """Fast-path dense solves return normalized probabilities and emit zero warnings."""
    import warnings
    from scipy.sparse import csr_array
    from spn_datasets.generator import SPN

    vertices = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int32)
    edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
    arc_transitions = np.array([0, 1, 2], dtype=np.int32)
    rates = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    A_csr, b_sq = compute_state_equation(vertices, edges, arc_transitions, rates)
    A_dense = A_csr.toarray()
    expected = np.array([6.0 / 11.0, 3.0 / 11.0, 2.0 / 11.0], dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = np.linalg.solve(A_dense, b_sq)
        probs_arr, info = SPN._solve_dense_array(A_dense, b_sq, float(np.linalg.norm(b_sq)))
        probs_ss = solve_for_steady_state(csr_array(A_csr), b_sq)
        probs_task, _, _, ok = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)

    assert len(caught) == 0
    assert info == 0 and probs_arr is not None
    assert ok is True and probs_task is not None and probs_ss is not None
    assert np.isclose(probs_arr.sum(), 1.0, atol=1e-15, rtol=0.0)
    assert np.allclose(probs_arr, expected, atol=1e-12, rtol=0.0)
    assert np.allclose(probs_ss, expected, atol=1e-12, rtol=0.0)
    assert np.allclose(probs_task, expected, atol=1e-12, rtol=0.0)


def test_solve_dense_array_singular_lstsq_fallback():
    """Singular consistent dense systems fall back to lstsq and return normalized probabilities."""
    from spn_datasets.generator.SPN import _solve_dense_array

    # Rank-2 consistent system: x0 = x1, x0 + x1 + x2 = 1 -> min-norm solution [1/3, 1/3, 1/3]
    # Note: A @ b_sq != b_sq so absorbing-state shortcut does not trigger.
    A_dense = np.array(
        [
            [1.0, -1.0, 0.0],
            [2.0, -2.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    b_sq = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    probs, info = _solve_dense_array(A_dense, b_sq, float(np.linalg.norm(b_sq)))
    assert info == 0
    assert probs is not None
    assert np.isclose(probs.sum(), 1.0, atol=1e-15, rtol=0.0)
    assert np.all(probs >= 0.0)
    assert np.linalg.norm(A_dense @ probs - b_sq) <= 1e-12


def test_solve_dense_array_absorbing_state_fallback_normalized_and_isolated():
    """Absorbing-state fallback normalizes a copy of b_sq without aliasing or mutating b_sq."""
    from spn_datasets.generator.SPN import _solve_dense_array

    # Singular matrix (col 0 == col 2) with A @ b_sq == b_sq
    A_dense = np.array(
        [
            [0.0, -2.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    b_sq = np.array([0.0, 0.0, 2.0], dtype=np.float64)
    b_snapshot = b_sq.copy()

    probs, info = _solve_dense_array(A_dense, b_sq, float(np.linalg.norm(b_sq)))
    assert info == 0
    assert probs is not None
    assert np.allclose(probs, np.array([0.0, 0.0, 1.0]), atol=1e-15, rtol=0.0)
    assert not np.shares_memory(probs, b_sq)
    assert np.array_equal(b_sq, b_snapshot)


def test_solve_dense_array_tiny_negative_clip_and_renormalize():
    """Tiny negative values in the dense LU solution are clipped to 0.0 and renormalized."""
    from spn_datasets.generator.SPN import _solve_dense_array

    A_dense = np.eye(3, dtype=np.float64)
    b_sq = np.array([0.75, 0.25, -1e-12], dtype=np.float64)

    probs, info = _solve_dense_array(A_dense, b_sq, float(np.linalg.norm(b_sq)))
    assert info == 0
    assert probs is not None
    assert probs[2] == 0.0
    assert np.isclose(probs.sum(), 1.0, atol=1e-15, rtol=0.0)
    assert np.allclose(probs, np.array([0.75, 0.25, 0.0]), atol=1e-15, rtol=0.0)


def test_solve_dense_array_zero_sum_returns_failure_without_fallbacks():
    """A valid LU solve with prob_sum <= 1e-9 returns (None, -1) immediately without invoking fallbacks."""
    from unittest.mock import patch
    from spn_datasets.generator.SPN import _solve_dense_array

    A_dense = np.eye(3, dtype=np.float64)
    b_sq = np.array([-1.0, -2.0, 1e-12], dtype=np.float64)

    with patch("numpy.linalg.lstsq", side_effect=AssertionError("lstsq fallback should not be called")):
        probs, info = _solve_dense_array(A_dense, b_sq, float(np.linalg.norm(b_sq)))

    assert probs is None
    assert info == -1


def test_solve_dense_square_and_array_non_contiguous_b_sq():
    """Non-contiguous strided and 2D b_sq inputs work identically across dense solver entry points."""
    from spn_datasets.generator.SPN import _solve_dense_array, _solve_dense_square

    vertices = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int32)
    edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
    arc_transitions = np.array([0, 1, 2], dtype=np.int32)
    rates = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    A_csr, b_contig = compute_state_equation(vertices, edges, arc_transitions, rates)
    A_dense = A_csr.toarray()
    b_norm = float(np.linalg.norm(b_contig))

    expected = solve_for_steady_state(A_csr, b_contig)
    assert expected is not None

    b_strided = np.array([0.0, 99.0, 0.0, 99.0, 1.0, 99.0], dtype=np.float64)[::2]
    assert not b_strided.flags.c_contiguous
    b_col = b_contig.reshape(-1, 1)

    probs_sq_strided, info_sq = _solve_dense_square(A_csr, b_strided, b_norm)
    probs_arr_strided, info_arr = _solve_dense_array(A_dense, b_strided, b_norm)
    probs_ss_strided = solve_for_steady_state(A_csr, b_strided)
    probs_sq_col, info_col = _solve_dense_square(A_csr, b_col, b_norm)

    assert info_sq == 0 and info_arr == 0 and info_col == 0
    assert np.allclose(probs_sq_strided, expected, atol=1e-15, rtol=0.0)
    assert np.allclose(probs_arr_strided, expected, atol=1e-15, rtol=0.0)
    assert np.allclose(probs_ss_strided, expected, atol=1e-15, rtol=0.0)
    assert np.allclose(probs_sq_col, expected, atol=1e-15, rtol=0.0)


def test_spn_reachability_arrays_are_int32_end_to_end():
    """Regression test: filter_spn and get_spn_info emit np.int32 reachability arrays and accept int64 inputs."""
    from spn_datasets.generator.SPN import (
        _create_spn_result_dict,
        compute_qualitative_properties,
        filter_spn,
        generate_stochastic_net_task,
        generate_stochastic_net_task_with_rates,
        get_spn_info,
    )

    # Connected 3-place ring with 2 tokens -> 6 reachable markings
    petri_net = np.array(
        [
            [1, 0, 0, 0, 0, 1, 2],
            [0, 1, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
        ],
        dtype=np.int32,
    )

    np.random.seed(42)
    res, ok = filter_spn(petri_net, place_upper_bound=10, marks_lower_limit=2, marks_upper_limit=500)
    assert ok is True
    assert res["arr_vlist"].dtype == np.int32
    assert res["arr_edge"].dtype == np.int32
    assert res["arr_tranidx"].dtype == np.int32

    # Zero-copy when _create_spn_result_dict receives int32 arrays
    res_direct = _create_spn_result_dict(
        petri_net,
        res["arr_vlist"],
        res["arr_edge"],
        res["arr_tranidx"],
        res["spn_labda"],
        res["spn_steadypro"],
        res["spn_markdens"],
        res["spn_allmus"],
    )
    assert res_direct["arr_vlist"] is res["arr_vlist"]
    assert res_direct["arr_edge"] is res["arr_edge"]
    assert res_direct["arr_tranidx"] is res["arr_tranidx"]

    # External callers passing int64 arrays still work and produce identical numerical outputs with int32 storage
    v64 = res["arr_vlist"].astype(np.int64)
    e64 = res["arr_edge"].astype(np.int64)
    t64 = res["arr_tranidx"].astype(np.int64)

    res_info, ok_info = get_spn_info(petri_net, v64, e64, t64, res["spn_labda"])
    assert ok_info is True
    assert res_info["arr_vlist"].dtype == np.int32
    assert res_info["arr_edge"].dtype == np.int32
    assert res_info["arr_tranidx"].dtype == np.int32
    assert np.array_equal(res_info["arr_vlist"], v64)
    assert np.array_equal(res_info["arr_edge"], e64)
    assert np.array_equal(res_info["arr_tranidx"], t64)
    assert np.allclose(res_info["spn_steadypro"], res["spn_steadypro"], atol=1e-15, rtol=0.0)
    assert np.allclose(res_info["spn_allmus"], res["spn_allmus"], atol=1e-15, rtol=0.0)

    qual32 = compute_qualitative_properties(res["arr_vlist"], res["arr_edge"])
    qual64 = compute_qualitative_properties(v64, e64)
    assert qual32 == qual64

    probs64, dens64, marks64, ok64 = generate_stochastic_net_task_with_rates(v64, e64, t64, res["spn_labda"])
    assert ok64 is True
    assert np.allclose(probs64, res["spn_steadypro"], atol=1e-15, rtol=0.0)
    assert np.allclose(dens64, res["spn_markdens"], atol=1e-15, rtol=0.0)
    assert np.allclose(marks64, res["spn_allmus"], atol=1e-15, rtol=0.0)

    np.random.seed(99)
    p1, _, _, _, ok1 = generate_stochastic_net_task(res["arr_vlist"], res["arr_edge"], res["arr_tranidx"], 3)
    np.random.seed(99)
    p2, _, _, _, ok2 = generate_stochastic_net_task(v64, e64, t64, 3)
    assert ok1 is True and ok2 is True
    assert np.allclose(p1, p2, atol=1e-15, rtol=0.0)


@pytest.mark.parametrize("with_self_loop_on_final", [False, True])
def test_run_sgn_task_sparse_absorbing_final_state(with_self_loop_on_final):
    """Direct sparse path detects absorbing final state (with or without self-loop) with 0.0 error."""
    from unittest.mock import patch
    from spn_datasets.generator import SPN

    n = 150
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    # Chain 0 -> 1 -> ... -> n - 1 (absorbing final state)
    src = np.arange(n - 1, dtype=np.int32)
    dst = src + 1
    edges = np.column_stack((src, dst))
    if with_self_loop_on_final:
        edges = np.vstack((edges, np.array([[n - 1, n - 1]], dtype=np.int32)))
    arc_transitions = np.zeros(len(edges), dtype=np.int32)
    rates = np.array([2.5], dtype=np.float64)

    A_csr, b_csr = compute_state_equation(vertices, edges, arc_transitions, rates)
    probs_ref = solve_for_steady_state(A_csr, b_csr)
    assert probs_ref is not None

    with patch.object(
        SPN, "_bicgstab_csr_jacobi_numba", side_effect=AssertionError("BiCGSTAB should not run for absorbing state")
    ):
        probs, density, avg, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)

    assert success is True
    assert probs is not None and density is not None and avg is not None
    expected = np.zeros(n, dtype=np.float64)
    expected[-1] = 1.0
    assert np.array_equal(probs, expected)
    assert np.max(np.abs(probs - probs_ref)) == 0.0
    assert not np.shares_memory(probs, SPN._spn_scratchpad.b_work)


def test_run_sgn_task_sparse_duplicate_edges_and_self_loops():
    """Direct sparse path preserves duplicate off-diagonal edge sums and skips self-loops for n > 128."""
    from spn_datasets.generator import SPN

    n = 160
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    idx = np.arange(n, dtype=np.int32)
    # Forward ring, duplicate forward ring with different transition, backward ring, and self-loops on every node
    edges = np.vstack(
        (
            np.column_stack((idx, (idx + 1) % n)),
            np.column_stack((idx, (idx + 1) % n)),
            np.column_stack(((idx + 1) % n, idx)),
            np.column_stack((idx, idx)),
        )
    )
    arc_transitions = np.concatenate(
        (
            np.zeros(n, dtype=np.int32),
            np.ones(n, dtype=np.int32),
            np.full(n, 2, dtype=np.int32),
            np.full(n, 3, dtype=np.int32),
        )
    )
    # Add an asymmetric transition rate on one edge to get a non-uniform steady state
    arc_transitions[0] = 3
    rates = np.array([1.5, 2.5, 3.0, 5.0], dtype=np.float64)

    A_csr, b_csr = compute_state_equation(vertices, edges, arc_transitions, rates)
    probs_ref = solve_for_steady_state(A_csr, b_csr)
    assert probs_ref is not None

    probs, _, _, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)
    assert success is True
    assert probs is not None
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert np.max(np.abs(probs - probs_ref)) < 1e-4


@pytest.mark.parametrize("n", [150, 540])
def test_run_sgn_task_sparse_rank_deficient_fallback(n):
    """Rank-deficient sparse systems (n <= 512 dense fallback and n > 512 GMRES/LSQR fallback) solve cleanly."""
    from spn_datasets.generator import SPN

    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    mid = n // 2
    c1_src = np.arange(0, mid, dtype=np.int32)
    c1_dst = (c1_src + 1) % mid
    c2_src = np.arange(mid, n, dtype=np.int32)
    c2_dst = mid + ((c2_src - mid + 1) % (n - mid))
    edges = np.vstack((np.column_stack((c1_src, c1_dst)), np.column_stack((c2_src, c2_dst))))
    arc_transitions = np.zeros(len(edges), dtype=np.int32)
    rates = np.array([3.0], dtype=np.float64)

    A_csr, b_csr = compute_state_equation(vertices, edges, arc_transitions, rates)
    probs, density, avg, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)

    assert success is True
    assert probs is not None and density is not None and avg is not None
    assert probs.shape == (n,)
    assert np.all(probs >= 0.0)
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert np.linalg.norm(A_csr @ probs - b_csr) < 1e-3


@pytest.mark.parametrize("bad_rate", [np.nan, np.inf, -np.inf])
def test_run_sgn_task_sparse_non_finite_rates_returns_failure(bad_rate):
    """Non-finite transition rates for n > 128 cleanly return (None, None, None, False)."""
    from spn_datasets.generator import SPN

    n = 140
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    idx = np.arange(n, dtype=np.int32)
    edges = np.column_stack((idx, (idx + 1) % n))
    arc_transitions = np.zeros(n, dtype=np.int32)
    rates = np.array([bad_rate], dtype=np.float64)

    result = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)
    assert result == (None, None, None, False)


def test_run_sgn_task_sparse_scratchpad_isolation_and_no_aliasing():
    """Consecutive _run_sgn_task sparse solves return independent probability vectors that never alias scratchpad."""
    from spn_datasets.generator import SPN

    n = 160
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    idx = np.arange(n, dtype=np.int32)
    edges = np.vstack((np.column_stack((idx, (idx + 1) % n)), np.column_stack(((idx + 1) % n, idx))))
    arc_transitions = np.concatenate((np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)))
    arc_transitions_asym = arc_transitions.copy()
    arc_transitions_asym[0] = 2

    probs1, _, _, ok1 = SPN._run_sgn_task(vertices, edges, arc_transitions, np.array([2.0, 1.0], dtype=np.float64))
    assert ok1 is True and probs1 is not None
    probs1_snapshot = probs1.copy()

    probs2, _, _, ok2 = SPN._run_sgn_task(
        vertices, edges, arc_transitions_asym, np.array([1.0, 5.0, 9.0], dtype=np.float64)
    )
    assert ok2 is True and probs2 is not None

    assert np.array_equal(probs1, probs1_snapshot)
    assert not np.shares_memory(probs1, probs2)
    assert not np.shares_memory(probs1, SPN._spn_scratchpad.bicg_x)
    assert not np.shares_memory(probs2, SPN._spn_scratchpad.bicg_x)
    assert not np.allclose(probs1, probs2)


@pytest.mark.parametrize("prefer", ["threads", "processes"])
def test_run_sgn_task_sparse_concurrent_joblib(prefer):
    """Concurrent joblib workers running _run_sgn_task on n > 128 produce deterministic, isolated outputs."""
    from joblib import Parallel, delayed
    from spn_datasets.generator import SPN

    n = 180
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    idx = np.arange(n, dtype=np.int32)
    edges = np.vstack(
        (
            np.column_stack((idx, (idx + 1) % n)),
            np.column_stack(((idx + 1) % n, idx)),
            np.column_stack((idx, (idx + 5) % n)),
        )
    )
    rng = np.random.default_rng(2026)
    arc_transitions = rng.integers(0, 4, size=len(edges), dtype=np.int32)

    rate_sets = [np.array([1.0 + k * 0.3, 2.0 + (k % 3), 3.5, 0.8 + k * 0.1], dtype=np.float64) for k in range(12)]
    expected = []
    for rates in rate_sets:
        A_sq, b_sq = compute_state_equation(vertices, edges, arc_transitions, rates)
        ref = solve_for_steady_state(A_sq, b_sq)
        assert ref is not None
        expected.append(ref)

    results = Parallel(n_jobs=4, prefer=prefer)(
        delayed(SPN._run_sgn_task)(vertices, edges, arc_transitions, rates) for rates in rate_sets
    )

    probs_list = []
    for (probs, density, avg, success), ref in zip(results, expected):
        assert success is True
        assert probs is not None and density is not None and avg is not None
        assert np.max(np.abs(probs - ref)) < 1e-4
        probs_list.append(probs)

    for i in range(len(probs_list)):
        for j in range(i + 1, len(probs_list)):
            assert not np.shares_memory(probs_list[i], probs_list[j])


def test_run_sgn_task_sparse_high_density_uses_dense_fallback():
    """For 129 <= n <= 512 with fill density > 0.25, _solve_sparse_direct lazily routes to _solve_dense_square."""
    from unittest.mock import patch
    from spn_datasets.generator import SPN

    n = 132
    vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
    # Create > 25% fill (~35 outgoing edges per state)
    src_list = []
    dst_list = []
    for offset in range(1, 36):
        src_list.append(np.arange(n, dtype=np.int32))
        dst_list.append((np.arange(n, dtype=np.int32) + offset) % n)
    edges = np.column_stack((np.concatenate(src_list), np.concatenate(dst_list)))
    arc_transitions = np.zeros(len(edges), dtype=np.int32)
    rates = np.array([1.5], dtype=np.float64)

    with (
        patch.object(SPN, "_solve_dense_square", wraps=SPN._solve_dense_square) as spy_dense,
        patch.object(SPN, "_bicgstab_csr_jacobi_numba", side_effect=AssertionError("BiCGSTAB should not be called")),
    ):
        probs, _, _, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)
        assert spy_dense.call_count == 1

    assert success is True
    assert probs is not None
    assert np.allclose(probs, np.full(n, 1.0 / n), atol=1e-6)


class TestSPNInputValidation:
    """Tests that invalid graph indices, token counts, and shapes raise ValueError instead of corrupting memory."""

    def test_compute_state_equation_rejects_empty_vertices(self):
        with pytest.raises(ValueError, match="vertices"):
            compute_state_equation(
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 2), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
                np.array([1.0], dtype=np.float64),
            )

    @pytest.mark.parametrize(
        "bad_edges",
        [
            np.array([[0, 2]], dtype=np.int32),
            np.array([[0, 10_000_000]], dtype=np.int32),
            np.array([[-1, 0]], dtype=np.int32),
            np.array([[0, -1]], dtype=np.int32),
            np.array([[0, 2**32]], dtype=np.int64),
        ],
    )
    def test_compute_state_equation_rejects_out_of_range_edges(self, bad_edges):
        vertices = np.array([[1, 0], [0, 1]], dtype=np.int32)
        arc_transitions = np.array([0], dtype=np.int32)
        lambda_values = np.array([1.0], dtype=np.float64)

        with pytest.raises(ValueError, match="edges"):
            compute_state_equation(vertices, bad_edges, arc_transitions, lambda_values)

    def test_compute_state_equation_rejects_mismatched_arc_transitions_length(self):
        vertices = np.array([[1, 0], [0, 1]], dtype=np.int32)
        edges = np.array([[0, 1], [1, 0]], dtype=np.int32)
        arc_transitions = np.array([0], dtype=np.int32)
        lambda_values = np.array([1.0], dtype=np.float64)

        with pytest.raises(ValueError, match="arc_transitions"):
            compute_state_equation(vertices, edges, arc_transitions, lambda_values)

    @pytest.mark.parametrize(
        "bad_arc_transitions, lambda_values",
        [
            (np.array([-1], dtype=np.int32), np.array([1.0], dtype=np.float64)),
            (np.array([1], dtype=np.int32), np.array([1.0], dtype=np.float64)),
            (np.array([10_000_000], dtype=np.int32), np.array([1.0], dtype=np.float64)),
            (np.array([2**32], dtype=np.int64), np.array([1.0], dtype=np.float64)),
            (np.array([0], dtype=np.int32), np.array([], dtype=np.float64)),
        ],
    )
    def test_compute_state_equation_rejects_out_of_range_transitions(self, bad_arc_transitions, lambda_values):
        vertices = np.array([[1, 0], [0, 1]], dtype=np.int32)
        edges = np.array([[0, 1]], dtype=np.int32)

        with pytest.raises(ValueError, match="arc_transitions"):
            compute_state_equation(vertices, edges, bad_arc_transitions, lambda_values)

    @pytest.mark.parametrize("n", [2, 140])
    def test_run_sgn_task_rejects_out_of_range_edges_and_transitions(self, n):
        from spn_datasets.generator.SPN import _run_sgn_task

        vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
        rates = np.array([1.0], dtype=np.float64)

        with pytest.raises(ValueError, match="edges"):
            _run_sgn_task(vertices, np.array([[0, n]], dtype=np.int32), np.array([0], dtype=np.int32), rates)

        with pytest.raises(ValueError, match="arc_transitions"):
            _run_sgn_task(vertices, np.array([[0, 1]], dtype=np.int32), np.array([5], dtype=np.int32), rates)

    def test_compute_average_markings_rejects_negative_tokens(self):
        vertices = np.array([[1, -1], [0, 1]], dtype=np.int32)
        probs = np.array([0.5, 0.5], dtype=np.float64)

        with pytest.raises(ValueError, match="negative"):
            compute_average_markings(vertices, probs)

    def test_compute_average_markings_rejects_empty_and_mismatched_shapes(self):
        with pytest.raises(ValueError, match="vertices"):
            compute_average_markings(np.empty((0, 2), dtype=np.int32), np.array([], dtype=np.float64))

        with pytest.raises(ValueError, match="steady_state_probs"):
            compute_average_markings(np.array([[1, 0], [0, 1]], dtype=np.int32), np.array([], dtype=np.float64))

        with pytest.raises(ValueError, match="steady_state_probs"):
            compute_average_markings(
                np.array([[1, 0], [0, 1]], dtype=np.int32),
                np.array([1.0], dtype=np.float64),
            )

    def test_compute_average_markings_rejects_excessive_max_token(self):
        from spn_datasets.generator.SPN import _MAX_TOKEN_LIMIT

        vertices = np.array([[0, _MAX_TOKEN_LIMIT + 1]], dtype=np.int32)
        probs = np.array([1.0], dtype=np.float64)

        with pytest.raises(ValueError, match="max token"):
            compute_average_markings(vertices, probs)

    @pytest.mark.parametrize(
        "bad_edges",
        [
            np.array([[0, 2]], dtype=np.int32),
            np.array([[0, 10_000_000]], dtype=np.int32),
            np.array([[-1, 1]], dtype=np.int32),
            np.array([[1, -1]], dtype=np.int32),
            np.array([[0, 2**32]], dtype=np.int64),
        ],
    )
    def test_compute_qualitative_properties_rejects_out_of_range_edges(self, bad_edges):
        vertices = np.array([[1, 0], [0, 1]], dtype=np.int32)

        with pytest.raises(ValueError, match="edges"):
            compute_qualitative_properties(vertices, bad_edges)

    @pytest.mark.parametrize("num_places,total_tokens", [(3, 2), (5, 6)])
    def test_filter_spn_skips_redundant_state_equation_validation(self, num_places, total_tokens):
        """filter_spn passes freshly built reachability graphs directly to trusted helpers without re-validating."""
        from unittest.mock import patch
        from spn_datasets.generator import SPN

        num_transitions = num_places
        petri_net = np.zeros((num_places, 2 * num_transitions + 1), dtype=np.int32)
        for i in range(num_places):
            petri_net[i, i] = 1
            petri_net[(i + 1) % num_places, num_transitions + i] = 1
        petri_net[0, -1] = total_tokens

        with patch.object(
            SPN, "_validate_state_equation_inputs", wraps=SPN._validate_state_equation_inputs
        ) as spy_validate:
            np.random.seed(11)
            res, ok = SPN.filter_spn(
                petri_net, place_upper_bound=total_tokens, marks_lower_limit=2, marks_upper_limit=500
            )

        assert ok is True
        assert spy_validate.call_count == 0
        if num_places == 5:
            assert len(res["arr_vlist"]) > SPN._DENSE_STATE_LIMIT

        res_info, ok_info = SPN.get_spn_info(
            petri_net, res["arr_vlist"], res["arr_edge"], res["arr_tranidx"], res["spn_labda"]
        )
        assert ok_info is True
        assert np.allclose(res["spn_steadypro"], res_info["spn_steadypro"], atol=1e-15, rtol=0.0)
        assert np.allclose(res["spn_allmus"], res_info["spn_allmus"], atol=1e-15, rtol=0.0)
        assert np.allclose(res["spn_markdens"], res_info["spn_markdens"], atol=1e-15, rtol=0.0)

    @pytest.mark.parametrize("num_places,total_tokens", [(3, 2), (5, 6)])
    def test_get_spn_info_validates_inputs_once(self, num_places, total_tokens):
        """get_spn_info validates its input graph arrays once at entry across dense and sparse solves."""
        from unittest.mock import patch
        from spn_datasets.generator import SPN

        num_transitions = num_places
        petri_net = np.zeros((num_places, 2 * num_transitions + 1), dtype=np.int32)
        for i in range(num_places):
            petri_net[i, i] = 1
            petri_net[(i + 1) % num_places, num_transitions + i] = 1
        petri_net[0, -1] = total_tokens

        np.random.seed(12)
        res, ok = SPN.filter_spn(petri_net, place_upper_bound=total_tokens, marks_lower_limit=2, marks_upper_limit=500)
        assert ok is True

        with patch.object(
            SPN, "_validate_state_equation_inputs", wraps=SPN._validate_state_equation_inputs
        ) as spy_validate:
            res_info, ok_info = SPN.get_spn_info(
                petri_net, res["arr_vlist"], res["arr_edge"], res["arr_tranidx"], res["spn_labda"]
            )

        assert ok_info is True
        assert spy_validate.call_count == 1
        assert np.allclose(res_info["spn_steadypro"], res["spn_steadypro"], atol=1e-15, rtol=0.0)

        # Invalid edges passed to get_spn_info must still raise ValueError
        bad_edges = res["arr_edge"].copy()
        bad_edges[0, 1] = len(res["arr_vlist"]) + 10
        with pytest.raises(ValueError, match="edges"):
            SPN.get_spn_info(petri_net, res["arr_vlist"], bad_edges, res["arr_tranidx"], res["spn_labda"])

    def test_run_sgn_task_sparse_validates_once(self):
        """Direct sparse _run_sgn_task calls validate inputs once rather than twice."""
        from unittest.mock import patch
        from spn_datasets.generator import SPN

        n = 150
        vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
        idx = np.arange(n, dtype=np.int32)
        edges = np.vstack((np.column_stack((idx, (idx + 1) % n)), np.column_stack(((idx + 1) % n, idx))))
        arc_transitions = np.concatenate((np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)))
        rates = np.array([2.0, 1.0], dtype=np.float64)

        with patch.object(
            SPN, "_validate_state_equation_inputs", wraps=SPN._validate_state_equation_inputs
        ) as spy_validate:
            probs, density, avg, success = SPN._run_sgn_task(vertices, edges, arc_transitions, rates)

        assert success is True
        assert probs is not None and density is not None and avg is not None
        assert spy_validate.call_count == 1


def _build_ring_reachability_graph(num_places: int, total_tokens: int):
    """Builds a connected, bounded ring SPN reachability graph for dense/sparse sweep tests."""
    from spn_datasets.generator import ArrivableGraph as ArrGra

    num_transitions = num_places
    petri_net = np.zeros((num_places, 2 * num_transitions + 1), dtype=np.int32)
    for i in range(num_places):
        petri_net[i, i] = 1
        petri_net[(i + 1) % num_places, num_transitions + i] = 1
    petri_net[0, -1] = total_tokens

    vertices, edges, arc_transitions, n_trans, is_bounded = ArrGra.generate_reachability_graph(
        petri_net,
        total_tokens,
        2000,
        return_unbounded_graph=False,
        min_markings=2,
    )
    assert is_bounded is True
    return vertices, edges, arc_transitions, n_trans


class TestPreparedSPN:
    """Tests for PreparedSPN and prepare_stochastic_net."""

    def test_prepare_stochastic_net_validation_parity(self):
        """prepare_stochastic_net raises ValueError on invalid vertices, edges, arc_transitions, and token counts."""
        from spn_datasets.generator import SPN

        valid_v = np.array([[1, 0], [0, 1]], dtype=np.int32)
        valid_e = np.array([[0, 1], [1, 0]], dtype=np.int32)
        valid_t = np.array([0, 1], dtype=np.int32)

        # Invalid vertices
        with pytest.raises(ValueError, match="vertices"):
            SPN.prepare_stochastic_net(np.empty((0, 2), dtype=np.int32), np.empty((0, 2), dtype=np.int32), [])
        with pytest.raises(ValueError, match="vertices"):
            SPN.prepare_stochastic_net(np.array([1, 0], dtype=np.int32), valid_e, valid_t)
        with pytest.raises(ValueError, match="vertices"):
            SPN.prepare_stochastic_net(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64), valid_e, valid_t)
        with pytest.raises(ValueError, match="negative"):
            SPN.prepare_stochastic_net(np.array([[1, -1], [0, 1]], dtype=np.int32), valid_e, valid_t)
        with pytest.raises(ValueError, match="max token"):
            SPN.prepare_stochastic_net(
                np.array([[0, SPN._MAX_TOKEN_LIMIT + 1], [0, 0]], dtype=np.int32), valid_e, valid_t
            )

        # Invalid edges
        with pytest.raises(ValueError, match="edges"):
            SPN.prepare_stochastic_net(valid_v, np.array([[0, 2]], dtype=np.int32), np.array([0], dtype=np.int32))
        with pytest.raises(ValueError, match="edges"):
            SPN.prepare_stochastic_net(valid_v, np.array([[-1, 1]], dtype=np.int32), np.array([0], dtype=np.int32))
        with pytest.raises(ValueError, match="edges"):
            SPN.prepare_stochastic_net(valid_v, np.array([[0.0, 1.0]], dtype=np.float64), np.array([0], dtype=np.int32))
        with pytest.raises(ValueError, match="edges"):
            SPN.prepare_stochastic_net(valid_v, np.array([[0, 1, 0]], dtype=np.int32), np.array([0], dtype=np.int32))

        # Invalid arc_transitions & num_transitions
        with pytest.raises(ValueError, match="arc_transitions"):
            SPN.prepare_stochastic_net(valid_v, valid_e, np.array([0], dtype=np.int32))
        with pytest.raises(ValueError, match="arc_transitions"):
            SPN.prepare_stochastic_net(valid_v, valid_e, np.array([-1, 0], dtype=np.int32))
        with pytest.raises(ValueError, match="arc_transitions"):
            SPN.prepare_stochastic_net(valid_v, valid_e, np.array([0.0, 1.0], dtype=np.float64))
        with pytest.raises(ValueError, match="arc_transitions"):
            SPN.prepare_stochastic_net(valid_v, valid_e, valid_t, num_transitions=1)
        with pytest.raises(ValueError, match="num_transitions"):
            SPN.prepare_stochastic_net(valid_v, valid_e, valid_t, num_transitions=-1)

    @pytest.mark.parametrize("n", [20, 150])
    def test_solve_with_rates_validates_rate_vector_only(self, n):
        """solve_with_rates validates 1D shape, length covering max_arc_transition, and finite values."""
        from spn_datasets.generator import SPN

        vertices = np.arange(n, dtype=np.int32).reshape(-1, 1)
        idx = np.arange(n, dtype=np.int32)
        edges = np.column_stack((idx, (idx + 1) % n))
        arc_transitions = (idx % 3).astype(np.int32)

        prepared = SPN.prepare_stochastic_net(vertices, edges, arc_transitions, num_transitions=3)

        with pytest.raises(ValueError, match="lambda_values"):
            prepared.solve_with_rates(np.ones((1, 3), dtype=np.float64))
        with pytest.raises(ValueError, match="arc_transitions"):
            prepared.solve_with_rates(np.array([1.0, 2.0], dtype=np.float64))
        with pytest.raises(ValueError, match="arc_transitions"):
            prepared.solve_with_rates(np.array([], dtype=np.float64))

        for bad_rate in (np.nan, np.inf, -np.inf):
            probs, dens, avg, ok = prepared.solve_with_rates(np.array([1.0, bad_rate, 2.0], dtype=np.float64))
            assert ok is False
            assert probs is None and dens is None and avg is None

    @pytest.mark.parametrize(
        "num_places,total_tokens,expected_n",
        [
            (4, 3, 20),  # dense
            (5, 3, 35),  # dense
            (5, 5, 126),  # dense (at boundary <= 128)
            (5, 6, 210),  # sparse
            (6, 6, 462),  # sparse
            (6, 7, 792),  # sparse
        ],
    )
    def test_exact_equivalence_dense_and_sparse_ring_spns(self, num_places, total_tokens, expected_n):
        """PreparedSPN.solve_with_rates matches generate_stochastic_net_task_with_rates with 0.00e+00 max diff."""
        from spn_datasets.generator import SPN

        vertices, edges, arc_transitions, num_transitions = _build_ring_reachability_graph(num_places, total_tokens)
        assert len(vertices) == expected_n

        prepared = SPN.prepare_stochastic_net(vertices, edges, arc_transitions, num_transitions=num_transitions)
        assert prepared.is_sparse == (expected_n > SPN._DENSE_STATE_LIMIT)

        rng = np.random.default_rng(1000 + expected_n)
        for _ in range(5):
            rates = rng.integers(1, 11, size=num_transitions).astype(np.float64)
            ref_p, ref_d, ref_m, ref_ok = SPN.generate_stochastic_net_task_with_rates(
                vertices, edges, arc_transitions, rates
            )
            p, d, m, ok = prepared.solve_with_rates(rates)
            assert ok == ref_ok
            assert ok is True
            assert np.max(np.abs(p - ref_p)) == 0.0
            assert np.max(np.abs(d - ref_d)) == 0.0
            assert np.max(np.abs(m - ref_m)) == 0.0

    @pytest.mark.parametrize("n", [20, 160])
    def test_edge_cases_zero_rate_self_loops_duplicates_and_absorbing(self, n):
        """Zero rates, self-loops, duplicate edges, and absorbing states match baseline with 0.0 max diff."""
        from spn_datasets.generator import SPN

        vertices = np.column_stack((np.arange(n, dtype=np.int32) % 5 * 2, np.arange(n, dtype=np.int32) % 3))
        idx = np.arange(n, dtype=np.int32)
        edges = np.vstack(
            (
                np.column_stack((idx, (idx + 1) % n)),
                np.column_stack((idx, (idx + 1) % n)),  # duplicate edges
                np.column_stack(((idx + 1) % n, idx)),
                np.column_stack((idx, idx)),  # self-loops
            )
        )
        arc_transitions = np.concatenate(
            (
                np.zeros(n, dtype=np.int32),
                np.ones(n, dtype=np.int32),
                np.full(n, 2, dtype=np.int32),
                np.full(n, 3, dtype=np.int32),
            )
        )
        arc_transitions[n - 1] = 4  # transition exiting final state on first ring
        arc_transitions[2 * n - 1] = 4  # transition exiting final state on duplicate ring
        arc_transitions[3 * n - 2] = 4  # transition exiting final state on backward ring

        prepared = SPN.prepare_stochastic_net(vertices, edges, arc_transitions, num_transitions=5)

        rate_vectors = [
            np.array([1.5, 2.5, 3.0, 5.0, 2.0], dtype=np.float64),  # all positive
            np.array([1.5, 0.0, 3.0, 5.0, 2.0], dtype=np.float64),  # zero rate on duplicate ring
            np.array([1.5, 2.5, 3.0, 5.0, 0.0], dtype=np.float64),  # zero rate making final state absorbing
        ]
        for rates in rate_vectors:
            ref_p, ref_d, ref_m, ref_ok = SPN.generate_stochastic_net_task_with_rates(
                vertices, edges, arc_transitions, rates
            )
            p, d, m, ok = prepared.solve_with_rates(rates)
            assert ok == ref_ok
            assert ok is True
            assert np.max(np.abs(p - ref_p)) == 0.0
            assert np.max(np.abs(d - ref_d)) == 0.0
            assert np.max(np.abs(m - ref_m)) == 0.0

        # Structurally absorbing final state (chain 0 -> 1 -> ... -> n-1 with self-loop on n-1)
        src = np.arange(n - 1, dtype=np.int32)
        chain_edges = np.vstack((np.column_stack((src, src + 1)), np.array([[n - 1, n - 1]], dtype=np.int32)))
        chain_trans = np.zeros(len(chain_edges), dtype=np.int32)
        prepared_abs = SPN.prepare_stochastic_net(vertices, chain_edges, chain_trans, num_transitions=1)
        rates_abs = np.array([2.5], dtype=np.float64)
        ref_p, ref_d, ref_m, ref_ok = SPN.generate_stochastic_net_task_with_rates(
            vertices, chain_edges, chain_trans, rates_abs
        )
        p, d, m, ok = prepared_abs.solve_with_rates(rates_abs)
        assert ok == ref_ok is True
        assert np.max(np.abs(p - ref_p)) == 0.0
        assert np.max(np.abs(d - ref_d)) == 0.0
        assert np.max(np.abs(m - ref_m)) == 0.0

    @pytest.mark.parametrize("num_places,total_tokens,is_sparse", [(4, 3, False), (5, 6, True)])
    def test_invariant_builders_run_once_across_rate_sweep(self, num_places, total_tokens, is_sparse):
        """Regression test: validation, CSR pattern construction, and token-map construction run once per sweep."""
        from unittest.mock import patch
        from spn_datasets.generator import SPN

        vertices, edges, arc_transitions, num_transitions = _build_ring_reachability_graph(num_places, total_tokens)
        rng = np.random.default_rng(77)
        rate_draws = [rng.integers(1, 11, size=num_transitions).astype(np.float64) for _ in range(10)]

        with (
            patch(
                "spn_datasets.generator.SPN._validate_state_equation_inputs",
                wraps=SPN._validate_state_equation_inputs,
            ) as spy_validate,
            patch(
                "spn_datasets.generator.SPN._build_token_index_map_numba",
                wraps=SPN._build_token_index_map_numba,
            ) as spy_token_map,
            patch(
                "spn_datasets.generator.SPN._build_aligned_csr_pattern_numba",
                wraps=SPN._build_aligned_csr_pattern_numba,
            ) as spy_csr_pattern,
            patch(
                "spn_datasets.generator.SPN._build_aligned_csr_numba",
                wraps=SPN._build_aligned_csr_numba,
            ) as spy_csr_fallback,
        ):
            prepared = SPN.prepare_stochastic_net(vertices, edges, arc_transitions, num_transitions=num_transitions)
            for rates in rate_draws:
                _, _, _, ok = prepared.solve_with_rates(rates)
                assert ok is True

        assert spy_validate.call_count == 1
        assert spy_token_map.call_count == 1
        assert spy_csr_pattern.call_count == (1 if is_sparse else 0)
        assert spy_csr_fallback.call_count == 0

    @pytest.mark.parametrize("num_places,total_tokens", [(4, 3), (5, 6)])
    def test_concurrent_joblib_threads_shared_prepared_spn(self, num_places, total_tokens):
        """Concurrent joblib threading on a shared PreparedSPN produces deterministic, non-aliased outputs."""
        from joblib import Parallel, delayed
        from spn_datasets.generator import SPN

        vertices, edges, arc_transitions, num_transitions = _build_ring_reachability_graph(num_places, total_tokens)
        prepared = SPN.prepare_stochastic_net(vertices, edges, arc_transitions, num_transitions=num_transitions)

        rng = np.random.default_rng(2026)
        rate_vectors = [rng.integers(1, 11, size=num_transitions).astype(np.float64) for _ in range(24)]

        expected = [prepared.solve_with_rates(r) for r in rate_vectors]
        concurrent = Parallel(n_jobs=4, backend="threading")(
            delayed(prepared.solve_with_rates)(r) for r in rate_vectors
        )

        # Verify exact match and no memory aliasing between outputs
        for i, ((p, d, m, ok), (ep, ed, em, eok)) in enumerate(zip(concurrent, expected)):
            assert ok == eok is True
            assert np.max(np.abs(p - ep)) == 0.0
            assert np.max(np.abs(d - ed)) == 0.0
            assert np.max(np.abs(m - em)) == 0.0
            if i > 0:
                prev_p, prev_d, prev_m, _ = concurrent[i - 1]
                assert not np.shares_memory(p, prev_p)
                assert not np.shares_memory(d, prev_d)
                assert not np.shares_memory(m, prev_m)

    def test_prepared_spn_isolated_from_caller_input_mutations(self):
        """Mutating caller arrays after prepare_stochastic_net does not corrupt PreparedSPN state."""
        from spn_datasets.generator import SPN

        vertices = np.array([[1, 0], [0, 1]], dtype=np.int32)
        edges = np.array([[0, 1], [1, 0]], dtype=np.int32)
        arc_transitions = np.array([0, 1], dtype=np.int32)
        rates = np.array([2.0, 6.0], dtype=np.float64)

        prepared = SPN.prepare_stochastic_net(vertices, edges, arc_transitions, num_transitions=2)
        p1, d1, m1, ok1 = prepared.solve_with_rates(rates)
        assert ok1 is True

        # Mutate caller's original arrays in place
        vertices[:] = 99
        edges[:] = 0
        arc_transitions[:] = 0

        p2, d2, m2, ok2 = prepared.solve_with_rates(rates)
        assert ok2 is True
        assert np.array_equal(p1, p2)
        assert np.array_equal(d1, d2)
        assert np.array_equal(m1, m2)
        assert not np.shares_memory(p1, p2)
        assert not np.shares_memory(d1, d2)
        assert not np.shares_memory(m1, m2)

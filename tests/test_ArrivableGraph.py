import numpy as np
import pytest
from spn_datasets.generator.ArrivableGraph import (
    get_enabled_transitions,
    generate_reachability_graph,
)


@pytest.fixture
def simple_petri_net():
    """A simple Petri net for testing."""
    # P1 -> T1 -> P2
    pre = np.array([[1], [0]])
    post = np.array([[0], [1]])
    initial_marking = np.array([1, 0])
    return np.hstack([pre, post, initial_marking.reshape(-1, 1)])


def test_get_enabled_transitions(simple_petri_net):
    """Test the identification of enabled transitions."""
    pre_matrix = simple_petri_net[:, :1]
    change_matrix = simple_petri_net[:, 1:2] - pre_matrix
    current_marking = simple_petri_net[:, -1]

    scratch_enabled = np.empty(1, dtype=np.int64)
    scratch_new_marks = np.empty((1, 2), dtype=np.int64)
    enabled_count = get_enabled_transitions(
        pre_matrix, change_matrix, current_marking, scratch_enabled, scratch_new_marks
    )
    new_markings = scratch_new_marks[:enabled_count]
    enabled_transitions = scratch_enabled[:enabled_count]

    assert len(enabled_transitions) == 1
    assert enabled_transitions[0] == 0
    assert np.allclose(new_markings[0], np.array([0, 1]))


def test_get_enabled_transitions_none():
    """Test when there are no enabled transitions."""
    pre = np.array([[1]])
    post = np.array([[0]])
    current_marking = np.array([0])
    change_matrix = post - pre
    scratch_enabled = np.empty(1, dtype=np.int64)
    scratch_new_marks = np.empty((1, 1), dtype=np.int64)
    enabled_count = get_enabled_transitions(pre, change_matrix, current_marking, scratch_enabled, scratch_new_marks)
    enabled_transitions = scratch_enabled[:enabled_count]
    assert len(enabled_transitions) == 0


def test_generate_reachability_graph(simple_petri_net):
    """Test the generation of a reachability graph."""
    v, e, t, n, bounded = generate_reachability_graph(simple_petri_net)

    assert bounded is True
    assert n == 1
    assert len(v) == 2
    assert len(e) == 1
    assert len(t) == 1
    assert np.allclose(v[0], np.array([1, 0]))
    assert np.allclose(v[1], np.array([0, 1]))
    assert e.tolist()[0] == [0, 1]
    assert t.tolist()[0] == 0


def test_generate_reachability_graph_unbounded():
    """Test with a Petri net that is unbounded."""
    # T1 -> P1
    pre = np.array([[0]])
    post = np.array([[1]])
    initial_marking = np.array([1])
    petri_net = np.hstack([pre, post, initial_marking.reshape(-1, 1)])

    _, _, _, _, bounded = generate_reachability_graph(petri_net, place_upper_limit=5)

    assert bounded is False


def test_generate_reachability_graph_max_markings():
    """Test that exploration stops when max_markings is reached."""
    # T1 -> P1
    pre = np.array([[0]])
    post = np.array([[1]])
    initial_marking = np.array([1])
    petri_net = np.hstack([pre, post, initial_marking.reshape(-1, 1)])

    v, _, _, _, bounded = generate_reachability_graph(petri_net, max_markings_to_explore=5)

    assert bounded is False
    assert len(v) <= 5


def test_generate_reachability_graph_revisited_marking():
    """Test a graph with a cycle."""
    # P1 -> T1 -> P2 -> T2 -> P1
    pre = np.array([[1, 0], [0, 1]])
    post = np.array([[0, 1], [1, 0]])
    initial_marking = np.array([1, 0])
    petri_net = np.hstack([pre, post, initial_marking.reshape(-1, 1)])

    v, e, t, n, bounded = generate_reachability_graph(petri_net)

    assert bounded is True
    assert n == 2
    assert len(v) == 2
    assert len(e) == 2
    assert len(t) == 2
    assert e.tolist()[1] == [1, 0]  # Should be a back edge


def _dense_reference_reachability_graph(
    incidence_matrix_with_initial, place_upper_limit=10, max_markings_to_explore=500
):
    """Reference dense BFS matching the baseline ArrivableGraph semantics."""
    incidence_matrix = np.asarray(incidence_matrix_with_initial)
    num_transitions = incidence_matrix.shape[1] // 2
    pre_matrix = incidence_matrix[:, :num_transitions]
    post_matrix = incidence_matrix[:, num_transitions:-1]
    initial_marking = np.asarray(incidence_matrix[:, -1], dtype=np.int64)
    change_matrix = post_matrix - pre_matrix
    num_places = initial_marking.shape[0]

    visited = [initial_marking.copy()]
    marking_to_idx = {tuple(initial_marking.tolist()): 0}
    queue = [0]
    head = 0
    edges = []
    edge_transitions = []
    is_bounded = True

    scratch_enabled = np.empty(num_transitions, dtype=np.int64)
    scratch_new_marks = np.empty((num_transitions, num_places), dtype=np.int64)

    while head < len(queue):
        curr_idx = queue[head]
        head += 1
        curr_marking = visited[curr_idx]

        if len(visited) - 1 >= max_markings_to_explore - 1:
            is_bounded = False
            break

        enabled_count = get_enabled_transitions(
            pre_matrix, change_matrix, curr_marking, scratch_enabled, scratch_new_marks
        )
        enabled_next = scratch_new_marks[:enabled_count]
        enabled_t = scratch_enabled[:enabled_count]

        if enabled_next.size > 0 and np.any(enabled_next > place_upper_limit):
            is_bounded = False
            break

        for i in range(enabled_count):
            new_m = enabled_next[i].copy()
            t_idx = int(enabled_t[i])
            key = tuple(new_m.tolist())
            existing_idx = marking_to_idx.get(key, -1)
            if existing_idx == -1:
                new_idx = len(visited)
                visited.append(new_m)
                marking_to_idx[key] = new_idx
                edges.append([curr_idx, new_idx])
                edge_transitions.append(t_idx)
                if new_idx >= max_markings_to_explore - 1:
                    is_bounded = False
                    break
                queue.append(new_idx)
            else:
                edges.append([curr_idx, existing_idx])
                edge_transitions.append(t_idx)

        if not is_bounded:
            break

    v_arr = np.array(visited, dtype=np.int64)
    if edges:
        e_arr = np.array(edges, dtype=np.int64)
        t_arr = np.array(edge_transitions, dtype=np.int64)
    else:
        e_arr = np.empty((0, 2), dtype=np.int64)
        t_arr = np.empty((0,), dtype=np.int64)
    return v_arr, e_arr, t_arr, num_transitions, is_bounded


def test_sparse_bfs_matches_dense_reference():
    """Verify bit-exact equivalence between sparse BFS and dense reference across diverse nets."""
    rng = np.random.default_rng(12345)
    test_cases = []

    # 1. Bounded cyclic net
    pre_cyc = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    post_cyc = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.int64)
    m0_cyc = np.array([[2], [1], [0]], dtype=np.int64)
    test_cases.append((np.hstack([pre_cyc, post_cyc, m0_cyc]), 10, 500))

    # 2. Zero-pre-arc transition (source transition always enabled)
    pre_zero = np.array([[0, 1], [0, 0]], dtype=np.int64)
    post_zero = np.array([[1, 0], [0, 1]], dtype=np.int64)
    m0_zero = np.array([[0], [0]], dtype=np.int64)
    test_cases.append((np.hstack([pre_zero, post_zero, m0_zero]), 4, 50))

    # 3. Unbounded net hitting max_markings_to_explore before place_upper_limit
    test_cases.append((np.hstack([pre_zero, post_zero, m0_zero]), 50, 12))

    # 4. Initial marking already exceeding place_upper_limit with enabled transition
    pre_init_over = np.array([[0], [1]], dtype=np.int64)
    post_init_over = np.array([[0], [0]], dtype=np.int64)
    m0_init_over = np.array([[6], [1]], dtype=np.int64)
    test_cases.append((np.hstack([pre_init_over, post_init_over, m0_init_over]), 5, 50))

    # 5. Random sparse nets (bounded, cyclic, deadlocking, and unbounded)
    for _ in range(80):
        num_places = int(rng.integers(2, 16))
        num_transitions = int(rng.integers(2, 16))
        pre = (rng.random((num_places, num_transitions)) < 0.15).astype(np.int64) * rng.integers(
            1, 3, size=(num_places, num_transitions)
        )
        post = (rng.random((num_places, num_transitions)) < 0.15).astype(np.int64) * rng.integers(
            1, 3, size=(num_places, num_transitions)
        )
        m0 = rng.integers(0, 3, size=(num_places, 1), dtype=np.int64)
        net = np.hstack([pre, post, m0])
        test_cases.append((net, int(rng.integers(4, 12)), int(rng.integers(10, 120))))

    for net, place_limit, max_markings in test_cases:
        ref_v, ref_e, ref_t, ref_n, ref_b = _dense_reference_reachability_graph(
            net, place_upper_limit=place_limit, max_markings_to_explore=max_markings
        )
        got_v, got_e, got_t, got_n, got_b = generate_reachability_graph(
            net, place_upper_limit=place_limit, max_markings_to_explore=max_markings
        )
        assert got_b is ref_b
        assert got_n == ref_n
        assert got_v.dtype == np.int32
        assert got_e.dtype == np.int32
        assert got_t.dtype == np.int32
        assert np.array_equal(got_v, ref_v)
        assert np.array_equal(got_e, ref_e)
        assert np.array_equal(got_t, ref_t)


def test_return_unbounded_graph_flag(simple_petri_net):
    """Verify return_unbounded_graph=False skips copying unbounded graphs while default preserves them."""
    # Unbounded net: T1 -> P1 (zero pre-arc)
    pre = np.array([[0], [0]], dtype=np.int64)
    post = np.array([[1], [0]], dtype=np.int64)
    initial_marking = np.array([[1], [0]], dtype=np.int64)
    unbounded_net = np.hstack([pre, post, initial_marking])

    # Default (return_unbounded_graph=True) preserves partial markings (place_upper_limit trigger)
    v_def, e_def, t_def, n_def, b_def = generate_reachability_graph(
        unbounded_net, place_upper_limit=5, max_markings_to_explore=50
    )
    assert b_def is False
    assert n_def == 1
    assert len(v_def) > 1
    assert len(e_def) > 0
    assert len(t_def) == len(e_def)

    # return_unbounded_graph=False returns empty arrays with matching shapes and dtypes
    v_skip, e_skip, t_skip, n_skip, b_skip = generate_reachability_graph(
        unbounded_net, place_upper_limit=5, max_markings_to_explore=50, return_unbounded_graph=False
    )
    assert b_skip is False
    assert n_skip == 1
    assert v_skip.shape == (0, 2)
    assert e_skip.shape == (0, 2)
    assert t_skip.shape == (0,)
    assert v_skip.dtype == np.int32
    assert e_skip.dtype == np.int32
    assert t_skip.dtype == np.int32

    # Also test max_markings_to_explore trigger
    v_max_def, _, _, _, b_max_def = generate_reachability_graph(
        unbounded_net, place_upper_limit=50, max_markings_to_explore=5
    )
    assert b_max_def is False
    assert len(v_max_def) == 5

    v_max_skip, e_max_skip, t_max_skip, n_max_skip, b_max_skip = generate_reachability_graph(
        unbounded_net, place_upper_limit=50, max_markings_to_explore=5, return_unbounded_graph=False
    )
    assert b_max_skip is False
    assert n_max_skip == 1
    assert v_max_skip.shape == (0, 2)
    assert e_max_skip.shape == (0, 2)
    assert t_max_skip.shape == (0,)

    # Bounded net still returns full graph when return_unbounded_graph=False
    v_b, e_b, t_b, n_b, is_b = generate_reachability_graph(simple_petri_net, return_unbounded_graph=False)
    assert is_b is True
    assert n_b == 1
    assert len(v_b) == 2
    assert len(e_b) == 1
    assert len(t_b) == 1


def test_scratchpad_memory_bounded_across_many_shapes():
    """Evaluate hundreds of distinct (num_places, num_transitions) shapes in one thread and verify O(1) memory."""
    from spn_datasets.generator import ArrivableGraph

    # Reset thread-local scratchpad attributes for a clean measurement
    for attr in list(ArrivableGraph._scratchpad.__dict__.keys()):
        delattr(ArrivableGraph._scratchpad, attr)

    rng = np.random.default_rng(7)
    distinct_shapes = 0
    for num_places in range(5, 25):
        for num_transitions in range(5, 25):
            pre = np.zeros((num_places, num_transitions), dtype=np.int64)
            post = np.zeros((num_places, num_transitions), dtype=np.int64)
            pre[0, 0] = 1
            post[1, 0] = 1
            m0 = np.zeros((num_places, 1), dtype=np.int64)
            m0[0, 0] = int(rng.integers(1, 3))
            net = np.hstack([pre, post, m0])
            generate_reachability_graph(net, place_upper_limit=10, max_markings_to_explore=500)
            distinct_shapes += 1

    assert distinct_shapes == 400
    assert not hasattr(ArrivableGraph._scratchpad, "cache")

    total_bytes = sum(val.nbytes for val in ArrivableGraph._scratchpad.__dict__.values() if isinstance(val, np.ndarray))
    # Single high-water-mark allocation for max_markings=500, num_places=24, num_transitions=24 is < 1 MiB
    assert total_bytes < 1024 * 1024


def test_min_markings_early_exit_and_scratchpad_isolation(simple_petri_net):
    """Verify min_markings below, equal to, and above reachable count, and scratchpad memory isolation."""
    from spn_datasets.generator import ArrivableGraph

    # simple_petri_net has 2 reachable markings, 1 edge, 1 transition, and is bounded.
    # Below threshold (min_markings=1 < 2): returns full graph
    v_below, e_below, t_below, n_below, b_below = generate_reachability_graph(simple_petri_net, min_markings=1)
    assert b_below is True
    assert n_below == 1
    assert v_below.shape == (2, 2)
    assert e_below.shape == (1, 2)
    assert t_below.shape == (1,)
    assert v_below.dtype == np.int32
    assert e_below.dtype == np.int32
    assert t_below.dtype == np.int32

    # Returned arrays must never alias thread-local scratchpad buffers
    sp = ArrivableGraph._scratchpad
    assert not np.shares_memory(v_below, sp.visited_buf)
    assert not np.shares_memory(e_below, sp.reach_src)
    assert not np.shares_memory(e_below, sp.reach_dst)
    assert not np.shares_memory(t_below, sp.edge_indices)

    # Equal to threshold (min_markings=2 == 2): returns full graph
    v_eq, e_eq, t_eq, n_eq, b_eq = generate_reachability_graph(simple_petri_net, min_markings=2)
    assert b_eq is True
    assert n_eq == 1
    assert np.array_equal(v_eq, v_below)
    assert np.array_equal(e_eq, e_below)
    assert np.array_equal(t_eq, t_below)
    assert not np.shares_memory(v_eq, sp.visited_buf)
    assert not np.shares_memory(e_eq, sp.reach_src)
    assert not np.shares_memory(e_eq, sp.reach_dst)
    assert not np.shares_memory(t_eq, sp.edge_indices)

    # Above threshold (min_markings=3 > 2): returns empty int32 arrays while preserving is_bounded=True
    v_above, e_above, t_above, n_above, b_above = generate_reachability_graph(simple_petri_net, min_markings=3)
    assert b_above is True
    assert n_above == 1
    assert v_above.shape == (0, 2)
    assert e_above.shape == (0, 2)
    assert t_above.shape == (0,)
    assert v_above.dtype == np.int32
    assert e_above.dtype == np.int32
    assert t_above.dtype == np.int32


def test_zero_edge_graph_and_smaller_max_markings_reuse():
    """Verify edge_count == 0 produces (0, 2) int32 edges and smaller calls reuse larger scratchpad cleanly."""
    # First call with a larger max_markings_to_explore grows table_keys/table_values
    pre_big = np.array([[1, 0], [0, 1]], dtype=np.int64)
    post_big = np.array([[0, 1], [1, 0]], dtype=np.int64)
    m0_big = np.array([[1], [0]], dtype=np.int64)
    net_big = np.hstack([pre_big, post_big, m0_big])
    generate_reachability_graph(net_big, max_markings_to_explore=600)

    # Deadlocked net with 0 edges and smaller max_markings_to_explore
    pre_dead = np.array([[1], [0]], dtype=np.int64)
    post_dead = np.array([[0], [1]], dtype=np.int64)
    m0_dead = np.array([[0], [0]], dtype=np.int64)
    net_dead = np.hstack([pre_dead, post_dead, m0_dead])

    v, e, t, n, bounded = generate_reachability_graph(net_dead, max_markings_to_explore=20)
    assert bounded is True
    assert n == 1
    assert v.shape == (1, 2)
    assert e.shape == (0, 2)
    assert t.shape == (0,)
    assert v.dtype == np.int32
    assert e.dtype == np.int32
    assert t.dtype == np.int32


def test_generate_reachability_graph_rejects_int32_overflow_bounds(simple_petri_net):
    """Limits or matrix values exceeding int32 range raise ValueError instead of overflowing."""
    int32_max = int(np.iinfo(np.int32).max)
    int32_min = int(np.iinfo(np.int32).min)

    with pytest.raises(ValueError, match="place_upper_limit"):
        generate_reachability_graph(simple_petri_net, place_upper_limit=int32_max + 1)

    with pytest.raises(ValueError, match="place_upper_limit"):
        generate_reachability_graph(simple_petri_net, place_upper_limit=int32_min - 1)

    with pytest.raises(ValueError, match="max_markings_to_explore"):
        generate_reachability_graph(simple_petri_net, max_markings_to_explore=int32_max + 1)

    with pytest.raises(ValueError, match="max_markings_to_explore"):
        generate_reachability_graph(simple_petri_net, max_markings_to_explore=int32_min - 1)

    overflow_marking_net = np.array([[1, 0, int32_max + 1], [0, 1, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="incidence_matrix_with_initial"):
        generate_reachability_graph(overflow_marking_net)

    overflow_arc_net = np.array([[0, int32_max + 1, 1], [0, 0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="incidence_matrix_with_initial"):
        generate_reachability_graph(overflow_arc_net)


def test_bfs_core_place_upper_limit_check_no_int32_wraparound():
    """64-bit intermediate addition detects current_marking + delta > place_upper_limit near int32 max."""
    int32_max = int(np.iinfo(np.int32).max)
    # T1 has pre=0, post=2 (delta=+2), initial marking = int32_max - 1, place_upper_limit = int32_max.
    # In 32-bit signed arithmetic, (int32_max - 1) + 2 wraps to int32_min, which would falsely appear <= limit.
    net = np.array([[0, 2, int32_max - 1]], dtype=np.int32)

    v, e, t, n, bounded = generate_reachability_graph(net, place_upper_limit=int32_max, max_markings_to_explore=10)
    assert bounded is False
    assert n == 1
    assert v.dtype == np.int32
    assert e.dtype == np.int32
    assert t.dtype == np.int32
    assert v.shape == (1, 1)
    assert v[0, 0] == int32_max - 1
    assert e.shape == (0, 2)
    assert t.shape == (0,)


@pytest.mark.parametrize("bad_max_markings", [0, -1, -100, False])
def test_generate_reachability_graph_rejects_non_positive_max_markings(simple_petri_net, bad_max_markings):
    """max_markings_to_explore <= 0 must raise ValueError before indexing scratchpads."""
    with pytest.raises(ValueError, match="max_markings_to_explore"):
        generate_reachability_graph(simple_petri_net, max_markings_to_explore=bad_max_markings)


@pytest.mark.parametrize("bad_place_limit", [-1, -10, False])
def test_generate_reachability_graph_rejects_negative_place_upper_limit(simple_petri_net, bad_place_limit):
    """Negative place_upper_limit must raise ValueError."""
    with pytest.raises(ValueError, match="place_upper_limit"):
        generate_reachability_graph(simple_petri_net, place_upper_limit=bad_place_limit)


def test_generate_reachability_graph_rejects_negative_initial_marking():
    """Negative token counts in initial marking must raise ValueError."""
    pre = np.array([[1], [0]], dtype=np.int64)
    post = np.array([[0], [1]], dtype=np.int64)
    initial_marking = np.array([[-1], [0]], dtype=np.int64)
    net = np.hstack([pre, post, initial_marking])

    with pytest.raises(ValueError, match="initial marking"):
        generate_reachability_graph(net)


def test_generate_reachability_graph_stops_on_negative_next_marking():
    """A malformed transition with negative post weight must not propagate negative markings."""
    pre = np.array([[0], [0]], dtype=np.int64)
    post = np.array([[-1], [1]], dtype=np.int64)
    initial_marking = np.array([[0], [0]], dtype=np.int64)
    net = np.hstack([pre, post, initial_marking])

    v, e, t, _, is_bounded = generate_reachability_graph(net, place_upper_limit=5, max_markings_to_explore=10)
    assert is_bounded is False
    assert np.all(v >= 0)
    assert len(v) == 1
    assert len(e) == 0
    assert len(t) == 0


def test_generate_reachability_graph_rejects_negative_initial_marking_without_np_any(simple_petri_net):
    """Negative initial markings raise ValueError via zero-allocation Numba check without calling np.any."""
    from unittest.mock import patch
    from spn_datasets.generator import ArrivableGraph

    pre = np.array([[1], [0]], dtype=np.int32)
    post = np.array([[0], [1]], dtype=np.int32)
    # Place 0 exceeds place_upper_limit while place 1 is negative to ensure no early break skips the negative check
    bad_initial = np.array([[20], [-1]], dtype=np.int32)
    bad_net = np.hstack([pre, post, bad_initial])

    with patch.object(ArrivableGraph.np, "any", side_effect=AssertionError("np.any must not be called")):
        # Valid net succeeds without calling np.any
        v, e, t, n_trans, is_bounded = generate_reachability_graph(simple_petri_net)
        assert is_bounded is True
        assert n_trans == 1
        assert len(v) == 2

        # Negative initial marking raises ValueError without calling np.any
        with pytest.raises(ValueError, match="initial marking"):
            generate_reachability_graph(bad_net, place_upper_limit=5)

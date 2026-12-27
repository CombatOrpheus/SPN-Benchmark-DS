import numpy as np
import pytest
from scipy.optimize import linprog
from spn_datasets.generator import ArrivableGraph as ArrGra
from spn_datasets.generator import SPN
from spn_datasets.generator.ArrivableGraph import generate_reachability_graph
from spn_datasets.generator.PetriGenerate import (
    generate_random_petri_net,
    generate_p_invariant_petri_net,
    prune_petri_net,
    delete_excess_edges,
    add_missing_connections,
    add_tokens_randomly,
    create_seed_petri_net,
    refine_series_place,
    refine_series_transition,
    refine_parallel_branch,
    refine_choice_loop,
    refine_parallel_transition,
    refine_parallel_place,
    refine_resource_cycle,
    generate_modular_petri_net,
    _gcd_int64,
    _normalize_p_inv_inplace,
    _apply_parallel_place_inplace,
)
from spn_datasets.generator.SPN import is_connected


def test_generate_random_petri_net():
    """Test the generation of a random Petri net."""
    num_places = 5
    num_transitions = 3
    petri_matrix = generate_random_petri_net(num_places, num_transitions)
    assert petri_matrix.shape == (num_places, 2 * num_transitions + 1)
    assert np.sum(petri_matrix[:, -1]) > 0  # Should have an initial marking


@pytest.mark.parametrize(
    "num_places,num_transitions",
    [
        (0, 2),
        (2, 0),
        (0, 0),
        (-1, 2),
        (2, -1),
        (-3, -2),
    ],
)
def test_generate_random_petri_net_invalid_dimensions(num_places, num_transitions):
    """Non-positive dimensions must raise ValueError instead of indexing zero-length arrays."""
    with pytest.raises(ValueError, match="num_places and num_transitions must be at least 1"):
        generate_random_petri_net(num_places, num_transitions)


@pytest.mark.parametrize(
    "num_places,num_transitions",
    [
        (1, 1),
        (1, 3),
        (3, 1),
    ],
)
def test_generate_random_petri_net_minimal_dimensions(num_places, num_transitions):
    """Minimal positive dimensions (including total_remaining == 0 for 1x1) succeed cleanly."""
    petri_matrix = generate_random_petri_net(num_places, num_transitions)
    assert petri_matrix.shape == (num_places, 2 * num_transitions + 1)
    assert petri_matrix.dtype == np.int32
    assert np.sum(petri_matrix[:, -1]) > 0


def test_prune_petri_net():
    """Test the pruning of a Petri net."""
    num_places = 10
    num_transitions = 5
    petri_matrix = generate_random_petri_net(num_places, num_transitions)
    pruned_matrix = prune_petri_net(petri_matrix)
    assert pruned_matrix.shape == petri_matrix.shape


def test_delete_excess_edges():
    """Test the deletion of excess edges."""
    petri_matrix = np.ones((5, 11), dtype=int)
    num_transitions = 5
    modified_matrix = delete_excess_edges(petri_matrix, num_transitions)
    # Each place and transition should have at most 2 edges
    for i in range(5):
        assert np.sum(modified_matrix[i, :-1]) <= 2
    for i in range(10):
        assert np.sum(modified_matrix[:, i]) <= 2


def test_add_missing_connections():
    """Test adding missing connections."""
    petri_matrix = np.zeros((5, 11), dtype=int)
    num_transitions = 5
    modified_matrix = add_missing_connections(petri_matrix, num_transitions)
    # Each transition and place should have at least one connection
    assert np.all(np.sum(modified_matrix[:, :10], axis=0) > 0)
    assert np.all(np.sum(modified_matrix[:, :5], axis=1) > 0)
    assert np.all(np.sum(modified_matrix[:, 5:10], axis=1) > 0)


def test_add_tokens_randomly():
    """Test adding tokens randomly."""
    petri_matrix = np.zeros((5, 11), dtype=int)
    modified_matrix = add_tokens_randomly(petri_matrix)
    assert np.sum(modified_matrix[:, -1]) >= 0


def _find_strictly_positive_p_invariant(petri_matrix):
    """Finds a strictly positive P-invariant y >= 1 with y^T (Post - Pre) = 0 using LP."""
    num_places = petri_matrix.shape[0]
    num_transitions = (petri_matrix.shape[1] - 1) // 2
    pre = petri_matrix[:, :num_transitions].astype(np.float64)
    post = petri_matrix[:, num_transitions : 2 * num_transitions].astype(np.float64)
    incidence = post - pre  # shape (P, T)

    # Solve: minimize sum(y) subject to incidence^T y = 0, y >= 1
    res = linprog(
        c=np.ones(num_places),
        A_eq=incidence.T,
        b_eq=np.zeros(num_transitions),
        bounds=[(1.0, None)] * num_places,
        method="highs",
    )
    if not res.success:
        return None
    return res.x


@pytest.mark.parametrize(
    "num_places,num_transitions,place_upper_bound",
    [
        (1, 1, 5),
        (1, 3, 5),
        (2, 1, 5),
        (3, 1, 5),
        (2, 2, 5),
        (5, 4, 10),
        (5, 12, 10),
        (8, 8, 10),
        (10, 6, 10),
        (15, 4, 10),
        (15, 12, 10),
        (12, 15, 1),
    ],
)
def test_generate_p_invariant_petri_net_structural_properties(num_places, num_transitions, place_upper_bound):
    """Verify shape, dtype, connectivity, arc requirements, P-invariant, and boundedness."""
    np.random.seed(123)
    for _ in range(10):
        mat = generate_p_invariant_petri_net(num_places, num_transitions, place_upper_bound, 50)

        assert mat.shape == (num_places, 2 * num_transitions + 1)
        assert mat.dtype == np.int32

        pre = mat[:, :num_transitions]
        post = mat[:, num_transitions : 2 * num_transitions]
        m0 = mat[:, -1]

        # Binary arc weights and non-negative marking
        assert np.all((pre == 0) | (pre == 1))
        assert np.all((post == 0) | (post == 1))
        assert np.all(m0 >= 0)

        # Every transition has >= 1 input and >= 1 output arc
        assert np.all(pre.sum(axis=0) >= 1)
        assert np.all(post.sum(axis=0) >= 1)

        # No isolated places and weakly connected
        assert np.all((pre.sum(axis=1) + post.sum(axis=1)) >= 1)
        assert is_connected(mat)

        # Strictly positive P-invariant y > 0 with y^T (Post - Pre) = 0
        y = _find_strictly_positive_p_invariant(mat)
        assert y is not None, f"No strictly positive P-invariant found for P={num_places}, T={num_transitions}"
        assert np.all(y >= 1.0 - 1e-6)
        assert np.allclose(y @ (post - pre), 0.0, atol=1e-6)

        # Positive token mass and place_upper_bound respected
        assert float(y @ m0) > 0.0
        assert np.all(m0 <= place_upper_bound)

        # Reachability graph is bounded and respects place_upper_bound
        vertices, _, _, _, is_bounded = generate_reachability_graph(
            mat, place_upper_limit=place_upper_bound, max_markings_to_explore=500
        )
        assert is_bounded is True
        assert vertices.shape[0] >= 1
        assert np.max(vertices) <= place_upper_bound


def test_generate_p_invariant_petri_net_diversity():
    """Verify P-invariant generator avoids overly uniform supports (not pure self-loops or identical nets)."""
    np.random.seed(7)
    has_non_self_loop = False
    has_multi_arc_transition = False
    unique_incidences = set()

    for _ in range(50):
        mat = generate_p_invariant_petri_net(8, 10, 10, 50)
        pre = mat[:, :10]
        post = mat[:, 10:20]
        if not np.array_equal(pre, post):
            has_non_self_loop = True
        if np.any(pre.sum(axis=0) >= 2) or np.any(post.sum(axis=0) >= 2):
            has_multi_arc_transition = True
        unique_incidences.add((post - pre).tobytes())

    assert has_non_self_loop
    assert has_multi_arc_transition
    assert len(unique_incidences) > 25


def _assert_valid_live_bounded_net(petri_matrix: np.ndarray, expected_places: int, expected_transitions: int):
    """Helper asserting shape, dtype, connectivity, no isolated nodes, boundedness, liveness, reversibility."""
    assert petri_matrix.shape == (expected_places, 2 * expected_transitions + 1)
    assert petri_matrix.dtype == np.int32
    pre = petri_matrix[:, :expected_transitions]
    post = petri_matrix[:, expected_transitions : 2 * expected_transitions]
    assert np.all(pre >= 0) and np.all(post >= 0) and np.all(petri_matrix[:, -1] >= 0)
    # No isolated places or transitions
    assert np.all(pre.sum(axis=1) + post.sum(axis=1) > 0)
    assert np.all(pre.sum(axis=0) + post.sum(axis=0) > 0)
    assert SPN.is_connected(petri_matrix)

    vertices, edges, _, num_t, is_bounded = ArrGra.generate_reachability_graph(
        petri_matrix, place_upper_limit=10, max_markings_to_explore=1000, return_unbounded_graph=False
    )
    assert num_t == expected_transitions
    assert is_bounded is True
    assert len(vertices) >= 1

    props = SPN.compute_qualitative_properties(vertices, edges)
    assert props["is_deadlock_free"] is True
    assert props["is_reversible"] is True
    return vertices, edges


def test_create_seed_petri_net():
    seed = create_seed_petri_net()
    _assert_valid_live_bounded_net(seed, 1, 1)


def test_refine_series_place():
    np.random.seed(1)
    net = create_seed_petri_net()
    net = refine_series_place(net, place_idx=0)
    vertices, _ = _assert_valid_live_bounded_net(net, 2, 2)
    assert len(vertices) == 2

    net = refine_series_place(net, place_idx=1)
    vertices, _ = _assert_valid_live_bounded_net(net, 3, 3)
    assert len(vertices) == 3


def test_refine_series_transition():
    np.random.seed(2)
    net = create_seed_petri_net()
    net = refine_series_transition(net, trans_idx=0)
    vertices, _ = _assert_valid_live_bounded_net(net, 2, 2)
    assert len(vertices) == 2

    net = refine_series_transition(net, trans_idx=1)
    vertices, _ = _assert_valid_live_bounded_net(net, 3, 3)
    assert len(vertices) == 3


def test_refine_parallel_branch():
    np.random.seed(3)
    net = refine_series_place(create_seed_petri_net(), place_idx=0)
    # Fork-join on transition 0: (2, 2) -> (4, 3)
    net = refine_parallel_branch(net, trans_idx=0)
    _assert_valid_live_bounded_net(net, 4, 3)
    # Refine both parallel branches to confirm true concurrency stays live, bounded, reversible
    net = refine_series_place(net, place_idx=2)
    net = refine_series_place(net, place_idx=3)
    vertices, _ = _assert_valid_live_bounded_net(net, 6, 5)
    assert len(vertices) >= 5


def test_refine_choice_loop():
    np.random.seed(4)
    net = refine_series_place(create_seed_petri_net(), place_idx=0)
    net = refine_choice_loop(net, place_idx=0)
    vertices, _ = _assert_valid_live_bounded_net(net, 3, 4)
    assert len(vertices) == 3


def test_refine_parallel_transition():
    np.random.seed(5)
    net = create_seed_petri_net()
    for _ in range(3):
        net = refine_series_place(net)
    # S-path bypass/retry path (trans_idx=None)
    net_bypass = refine_parallel_transition(net)
    _assert_valid_live_bounded_net(net_bypass, 4, 5)
    # Explicit transition duplication path
    net_dup = refine_parallel_transition(net, trans_idx=0)
    _assert_valid_live_bounded_net(net_dup, 4, 5)


def test_refine_parallel_place():
    np.random.seed(6)
    net = refine_series_place(create_seed_petri_net(), place_idx=0)
    net = refine_parallel_place(net, place_idx=0)
    _assert_valid_live_bounded_net(net, 3, 2)


def test_refine_resource_cycle():
    np.random.seed(7)
    net = create_seed_petri_net()
    for _ in range(3):
        net = refine_series_place(net)
    net_res = refine_resource_cycle(net)
    _assert_valid_live_bounded_net(net_res, 5, 4)


@pytest.mark.parametrize(
    "num_places,num_transitions",
    [
        (1, 1),
        (1, 5),
        (5, 1),
        (2, 2),
        (5, 4),
        (5, 12),
        (15, 4),
        (15, 12),
    ],
)
def test_generate_modular_petri_net_edge_shapes(num_places, num_transitions):
    np.random.seed(42)
    net = generate_modular_petri_net(num_places, num_transitions)
    _assert_valid_live_bounded_net(net, num_places, num_transitions)


def test_generate_modular_petri_net_all_config_shapes():
    """Verify exact shape targeting and bounded/live/reversible properties across all SPNGenerate.toml shapes."""
    np.random.seed(123)
    for num_places in range(5, 16):
        for num_transitions in range(4, 13):
            net = generate_modular_petri_net(num_places, num_transitions)
            _assert_valid_live_bounded_net(net, num_places, num_transitions)


def test_generate_modular_petri_net_invalid_args():
    with pytest.raises(ValueError):
        generate_modular_petri_net(0, 5)
    with pytest.raises(ValueError):
        generate_modular_petri_net(5, 0)


def test_generate_modular_petri_net_structural_diversity():
    """Verify generated nets exhibit structural diversity (not a single fixed motif)."""
    np.random.seed(99)
    signatures = set()
    marking_counts = set()
    for _ in range(40):
        net = generate_modular_petri_net(10, 8)
        pre = net[:, :8]
        post = net[:, 8:16]
        arc_count = int(pre.sum() + post.sum())
        max_out_deg = int(pre.sum(axis=1).max())
        max_trans_in = int(pre.sum(axis=0).max())
        signatures.add((arc_count, max_out_deg, max_trans_in))
        v, _, _, _, is_b = ArrGra.generate_reachability_graph(net, 10, 500, return_unbounded_graph=False)
        assert is_b
        marking_counts.add(len(v))

    assert len(signatures) >= 5
    assert len(marking_counts) >= 4


@pytest.mark.parametrize("marks_lower_limit", [10, 20])
def test_generate_p_invariant_marking_floor_acceptance_and_invariants(marks_lower_limit):
    """Verify p_invariant respects marks_lower_limit with high acceptance and preserves all structural invariants."""
    np.random.seed(42)
    accepted = 0
    total = 120
    pub = 50
    marks_upper_limit = 200

    for _ in range(total):
        p = np.random.randint(5, 16)
        t = np.random.randint(5, 16)
        mat = generate_p_invariant_petri_net(p, t, pub, marks_upper_limit, marks_lower_limit)

        assert mat.shape == (p, 2 * t + 1)
        assert mat.dtype == np.int32
        pre = mat[:, :t]
        post = mat[:, t : 2 * t]
        assert np.all((pre == 0) | (pre == 1))
        assert np.all((post == 0) | (post == 1))
        assert is_connected(mat)

        y = _find_strictly_positive_p_invariant(mat)
        assert y is not None
        assert np.allclose(y @ (post - pre), 0.0, atol=1e-6)
        assert np.all(mat[:, -1] <= pub)

        vertices, _, _, _, is_bounded = generate_reachability_graph(
            mat, place_upper_limit=pub, max_markings_to_explore=marks_upper_limit
        )
        assert is_bounded is True
        assert np.max(vertices) <= pub
        if len(vertices) >= marks_lower_limit:
            accepted += 1

    assert accepted / total >= 0.95


@pytest.mark.parametrize(
    "marks_lower_limit,min_acceptance",
    [
        (10, 0.90),
        (20, 0.85),
    ],
)
def test_generate_modular_marking_floor_acceptance_and_invariants(marks_lower_limit, min_acceptance):
    """Verify modular_refinement respects marks_lower_limit with high acceptance and preserves liveness/reversibility."""
    np.random.seed(42)
    accepted = 0
    total = 120
    pub = 50
    marks_upper_limit = 200

    for _ in range(total):
        p = np.random.randint(5, 16)
        t = np.random.randint(5, 16)
        mat = generate_modular_petri_net(
            p,
            t,
            marks_lower_limit=marks_lower_limit,
            marks_upper_limit=marks_upper_limit,
            place_upper_bound=pub,
        )

        assert mat.shape == (p, 2 * t + 1)
        assert mat.dtype == np.int32
        assert is_connected(mat)

        vertices, edges, _, num_t, is_bounded = ArrGra.generate_reachability_graph(
            mat, place_upper_limit=pub, max_markings_to_explore=marks_upper_limit, return_unbounded_graph=False
        )
        assert num_t == t
        if is_bounded:
            assert np.max(vertices) <= pub
            props = SPN.compute_qualitative_properties(vertices, edges)
            assert props["is_deadlock_free"] is True
            assert props["is_reversible"] is True
            if len(vertices) >= marks_lower_limit:
                accepted += 1

    assert accepted / total >= min_acceptance


def test_gcd_int64_and_normalize_p_inv_negative_safe():
    """Verify _gcd_int64 handles negative values and _normalize_p_inv_inplace divides by positive GCD."""
    assert _gcd_int64(-12, 18) == 6
    assert _gcd_int64(12, -18) == 6
    assert _gcd_int64(-12, -18) == 6
    assert _gcd_int64(0, -8) == 8
    assert _gcd_int64(0, 0) == 0

    p_inv = np.array([12, 18, 24, 0], dtype=np.int64)
    _normalize_p_inv_inplace(p_inv, 3)
    assert np.array_equal(p_inv[:3], np.array([2, 3, 4], dtype=np.int64))

    p_inv_neg = np.array([-12, 18, -24], dtype=np.int64)
    _normalize_p_inv_inplace(p_inv_neg, 3)
    assert np.array_equal(p_inv_neg, np.array([-2, 3, -4], dtype=np.int64))


def test_apply_parallel_place_inplace_near_int64_max():
    """Verify _apply_parallel_place_inplace avoids int64 overflow and preserves P-invariant."""
    half_max = np.int64(4611686018427387903)
    # Build a 3-place, 1-transition net: p0 -> t0 -> p1 (with p2 self-loop)
    # Use all-odd weights exceeding half_int64_max to force the overflow-avoidance path.
    pre = np.zeros((4, 1), dtype=np.int32)
    post = np.zeros((4, 1), dtype=np.int32)
    m0 = np.array([1, 0, 1, 0], dtype=np.int32)
    pre[0, 0] = 1
    post[1, 0] = 1
    pre[2, 0] = 1
    post[2, 0] = 1

    # All-odd weights where p_inv[0] == p_inv[1] > half_int64_max
    w_big = half_max + np.int64(2)  # odd: 4611686018427387905
    p_inv = np.array([w_big, w_big, np.int64(1), np.int64(0)], dtype=np.int64)

    cur_p = _apply_parallel_place_inplace(pre, post, m0, p_inv, 3, 1)
    assert cur_p == 4
    assert np.all(p_inv[:4] > 0)
    # Verify exact P-invariant y^T (Post - Pre) == 0 using arbitrary-precision Python ints
    incidence = (post[:4, :1] - pre[:4, :1]).astype(object)
    y = [int(v) for v in p_inv[:4]]
    assert sum(y[i] * int(incidence[i, 0]) for i in range(4)) == 0


@pytest.mark.parametrize(
    "num_places,num_transitions",
    [
        (1500, 15),
        (3000, 30),
    ],
)
def test_generate_modular_petri_net_large_skewed_no_overflow(num_places, num_transitions):
    """Regression test: large skewed dimensions must not raise ZeroDivisionError or corrupt matrices."""
    net = generate_modular_petri_net(num_places, num_transitions)
    assert net.shape == (num_places, 2 * num_transitions + 1)
    assert net.dtype == np.int32

    pre = net[:, :num_transitions]
    post = net[:, num_transitions : 2 * num_transitions]
    m0 = net[:, -1]

    assert np.all(pre >= 0)
    assert np.all(post >= 0)
    assert np.all(m0 >= 0)
    assert np.sum(m0) > 0
    assert np.all(pre.sum(axis=1) + post.sum(axis=1) > 0)
    assert np.all(pre.sum(axis=0) + post.sum(axis=0) > 0)
    assert SPN.is_connected(net)


@pytest.mark.parametrize(
    "num_places,num_transitions",
    [
        (15, 60),
        (20, 80),
        (30, 100),
    ],
)
def test_generate_modular_petri_net_skewed_transitions_gt_places(num_places, num_transitions):
    """Regression test: skewed T > P nets must preserve liveness/boundedness without DFS stack overflow."""
    for _ in range(10):
        net = generate_modular_petri_net(num_places, num_transitions)
        assert net.shape == (num_places, 2 * num_transitions + 1)
        assert net.dtype == np.int32

        pre = net[:, :num_transitions]
        post = net[:, num_transitions : 2 * num_transitions]
        m0 = net[:, -1]

        assert np.all(pre >= 0)
        assert np.all(post >= 0)
        assert np.all(m0 >= 0)
        assert np.sum(m0) > 0
        assert np.all(pre.sum(axis=1) + post.sum(axis=1) > 0)
        assert np.all(pre.sum(axis=0) + post.sum(axis=0) > 0)
        assert SPN.is_connected(net)

    # Verify liveness, boundedness, and reversibility via reachability graph (bounded fork-joins avoids state cap)
    net_checked = generate_modular_petri_net(num_places, num_transitions, max_fork_joins=1)
    _assert_valid_live_bounded_net(net_checked, num_places, num_transitions)

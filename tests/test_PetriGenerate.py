import numpy as np
import pytest
from spn_datasets.generator import ArrivableGraph as ArrGra
from spn_datasets.generator import SPN
from spn_datasets.generator.PetriGenerate import (
    generate_random_petri_net,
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
)


def test_generate_random_petri_net():
    """Test the generation of a random Petri net."""
    num_places = 5
    num_transitions = 3
    petri_matrix = generate_random_petri_net(num_places, num_transitions)
    assert petri_matrix.shape == (num_places, 2 * num_transitions + 1)
    assert np.sum(petri_matrix[:, -1]) > 0  # Should have an initial marking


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

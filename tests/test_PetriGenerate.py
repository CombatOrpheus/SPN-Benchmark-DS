import numpy as np
import pytest
from scipy.optimize import linprog
from spn_datasets.generator.ArrivableGraph import generate_reachability_graph
from spn_datasets.generator.PetriGenerate import (
    generate_random_petri_net,
    generate_p_invariant_petri_net,
    prune_petri_net,
    delete_excess_edges,
    add_missing_connections,
    add_tokens_randomly,
)
from spn_datasets.generator.SPN import is_connected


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

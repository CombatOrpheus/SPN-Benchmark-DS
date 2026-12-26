import numpy as np
import pytest
from unittest.mock import patch
from spn_datasets.generator.DataTransformation import (
    _generate_candidate_matrices,
    _generate_rate_variations,
    generate_petri_net_variations,
    generate_lambda_variations,
)


@pytest.fixture
def base_petri_matrix():
    """A simple, deterministic Petri net for testing."""
    return np.array([[1, 0, 0, 1, 1], [0, 1, 1, 0, 0]])


def test_generate_candidate_matrices(base_petri_matrix):
    """Test the generation of candidate matrices."""
    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_place": True,
        "enable_add_token": True,
        "enable_delete_token": True,
    }
    candidates = _generate_candidate_matrices(base_petri_matrix, config)
    assert len(candidates) > 0
    # Check that each candidate is a valid Petri net matrix
    for c in candidates:
        assert isinstance(c, np.ndarray)
        assert c.shape[1] == base_petri_matrix.shape[1] or c.shape[1] == 0


@patch("spn_datasets.generator.SPN.generate_stochastic_net_task_with_rates")
def test_generate_rate_variations(mock_spn_task, base_petri_matrix):
    """Test the generation of rate variations."""
    mock_spn_task.return_value = (None, None, np.array([1.0]), True)
    base_variation = {
        "petri_net": base_petri_matrix,
        "arr_vlist": [np.array([1, 0])],
        "arr_edge": np.array([[0, 1]]),
        "arr_tranidx": np.array([0]),
    }
    variations = _generate_rate_variations(base_variation, 5)
    assert len(variations) == 5
    assert mock_spn_task.call_count == 5


@patch("spn_datasets.generator.SPN.filter_spn")
@patch("spn_datasets.generator.DataTransformation._generate_rate_variations")
def test_generate_petri_net_variations(mock_rate_variations, mock_filter_spn, base_petri_matrix):
    """Test the generation of Petri net variations."""
    mock_filter_spn.return_value = ({"petri_net": base_petri_matrix}, True)
    mock_rate_variations.return_value = [{"petri_net": base_petri_matrix}]
    # Config must enable some structural change for rate variations to be generated
    config = {"enable_add_edge": True, "enable_rate_variations": True}
    variations = generate_petri_net_variations(base_petri_matrix, config)
    assert len(variations) > 0


@patch("spn_datasets.generator.SPN.get_spn_info")
def test_generate_lambda_variations(mock_get_spn_info, base_petri_matrix):
    """Test the generation of lambda variations."""
    mock_get_spn_info.return_value = ({}, True)
    petri_dict = {
        "petri_net": base_petri_matrix,
        "arr_vlist": [],
        "arr_edge": [],
        "arr_tranidx": [],
    }
    variations = generate_lambda_variations(petri_dict, 5)
    assert len(variations) == 5
    assert mock_get_spn_info.call_count == 5


def _make_fake_filter_result(matrix):
    return {
        "petri_net": matrix,
        "arr_vlist": [np.array([1, 0])],
        "arr_edge": np.array([[0, 1]]),
        "arr_tranidx": np.array([0]),
    }


@patch("spn_datasets.generator.SPN.generate_stochastic_net_task_with_rates")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_early_stopping_caps_solver_calls(
    mock_filter_spn, mock_rate_task, base_petri_matrix
):
    """Early stopping caps both filter_spn and rate solver calls to the exact budget."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_rate_task.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "enable_rate_variations": True,
        "num_rate_variations_per_structure": 3,
        "max_candidates_per_structure": 50,
        "number_of_parallel_jobs": 1,
        "maximum_transformations_per_sample": 5,
    }

    # Budget = 5 with 1 structural + 3 rate variations per valid structure:
    # Candidate 1 -> 1 structural + 3 rates = 4
    # Candidate 2 -> 1 structural + 0 rates = 5 -> stop immediately!
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 5
    assert mock_filter_spn.call_count == 2
    assert mock_rate_task.call_count == 3


@patch("spn_datasets.generator.SPN.generate_stochastic_net_task_with_rates")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_early_stopping_caps_partial_rate_budget(
    mock_filter_spn, mock_rate_task, base_petri_matrix
):
    """When remaining budget is smaller than num_rate_variations_per_structure, rate solves are capped."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_rate_task.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "enable_rate_variations": True,
        "num_rate_variations_per_structure": 5,
        "max_candidates_per_structure": 50,
        "number_of_parallel_jobs": 1,
        "maximum_transformations_per_sample": 4,
    }

    # Budget = 4: Candidate 1 -> 1 structural + min(5, 3) = 3 rates = 4 -> stop!
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 4
    assert mock_filter_spn.call_count == 1
    assert mock_rate_task.call_count == 3


@pytest.mark.parametrize("limit", [0, -1, -10])
@patch("spn_datasets.generator.SPN.generate_stochastic_net_task_with_rates")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_zero_or_negative_limit(
    mock_filter_spn, mock_rate_task, base_petri_matrix, limit
):
    """Zero or negative maximum_transformations_per_sample returns [] with zero solver calls."""
    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_rate_variations": True,
        "num_rate_variations_per_structure": 5,
        "number_of_parallel_jobs": 1,
        "maximum_transformations_per_sample": limit,
    }

    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert variations == []
    assert mock_filter_spn.call_count == 0
    assert mock_rate_task.call_count == 0


@pytest.mark.parametrize("extra_cfg", [{}, {"maximum_transformations_per_sample": None}])
@patch("spn_datasets.generator.SPN.generate_stochastic_net_task_with_rates")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_unbounded_evaluates_all_candidates(
    mock_filter_spn, mock_rate_task, base_petri_matrix, extra_cfg
):
    """Omitting maximum_transformations_per_sample (or setting None) evaluates all candidates and rates."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_rate_task.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "enable_rate_variations": True,
        "num_rate_variations_per_structure": 2,
        "max_candidates_per_structure": 6,
        "number_of_parallel_jobs": 1,
        **extra_cfg,
    }

    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert mock_filter_spn.call_count == 6
    assert mock_rate_task.call_count == 12
    assert len(variations) == 18


@patch("spn_datasets.generator.DataTransformation.Parallel")
@patch("spn_datasets.generator.SPN.generate_stochastic_net_task_with_rates")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_parallel_bounded_batches(
    mock_filter_spn, mock_rate_task, mock_parallel, base_petri_matrix
):
    """Parallel mode dispatches bounded batches instead of all candidates at once."""
    batch_sizes = []

    def fake_parallel(n_jobs):
        def runner(tasks):
            task_list = list(tasks)
            batch_sizes.append(len(task_list))
            return [fn(*args, **kwargs) for fn, args, kwargs in task_list]

        return runner

    mock_parallel.side_effect = fake_parallel
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_rate_task.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "enable_rate_variations": True,
        "num_rate_variations_per_structure": 3,
        "max_candidates_per_structure": 50,
        "min_parallel_candidates": 1,
        "number_of_parallel_jobs": 2,
        "maximum_transformations_per_sample": 5,
    }

    # base_petri_matrix has 4 delete_edge + 4 add_edge + 2 add_token = 10 candidates.
    # variations_per_structure = 4, budget = 5 -> first batch_size = ceil(5 / 4) = 2 (NOT all 10!).
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 5
    assert batch_sizes == [2]
    assert mock_filter_spn.call_count == 2
    assert mock_rate_task.call_count == 3


def test_generate_candidate_matrices_shuffles_uniformly_below_max_candidates(base_petri_matrix):
    """Operations are shuffled uniformly even when len(operations) <= max_candidates."""
    config = {
        "enable_delete_edge": True,
        "enable_add_edge": True,
        "enable_add_token": True,
    }
    # base_petri_matrix (2x5) has 4 delete_edge + 4 add_edge + 2 add_token = 10 ops <= 50 max_candidates.
    # Without shuffling when len(operations) <= max_candidates, candidates[0] would ALWAYS be a delete_edge
    # (reducing the sum of edge entries by 1).
    base_edge_sum = int(base_petri_matrix[:, :-1].sum())
    base_token_sum = int(base_petri_matrix[:, -1].sum())

    first_op_types = set()
    for seed in range(25):
        np.random.seed(seed)
        candidates = _generate_candidate_matrices(base_petri_matrix, config, max_candidates=50)
        assert len(candidates) == 10
        first = candidates[0]
        edge_diff = int(first[:, :-1].sum()) - base_edge_sum
        token_diff = int(first[:, -1].sum()) - base_token_sum
        if edge_diff == -1:
            first_op_types.add("delete_edge")
        elif edge_diff == 1:
            first_op_types.add("add_edge")
        elif token_diff == 1:
            first_op_types.add("add_token")

    assert first_op_types == {"delete_edge", "add_edge", "add_token"}


@patch("spn_datasets.generator.DataTransformation.Parallel")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_below_threshold_runs_sequentially(
    mock_filter_spn, mock_parallel, base_petri_matrix
):
    """Candidate batches below min_parallel_candidates run sequentially without invoking Parallel."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)

    # Default threshold is 200; base_petri_matrix generates 10 candidates (< 200).
    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "number_of_parallel_jobs": -1,
    }
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 10
    mock_parallel.assert_not_called()
    assert mock_filter_spn.call_count == 10


@patch("spn_datasets.generator.DataTransformation.Parallel")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_above_threshold_uses_parallel(mock_filter_spn, mock_parallel, base_petri_matrix):
    """Standalone calls at or above min_parallel_candidates dispatch through joblib.Parallel."""

    def fake_parallel(n_jobs):
        def runner(tasks):
            return [fn(*args, **kwargs) for fn, args, kwargs in tasks]

        return runner

    mock_parallel.side_effect = fake_parallel
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "number_of_parallel_jobs": 2,
        "min_parallel_candidates": 10,
    }
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 10
    mock_parallel.assert_called_once_with(n_jobs=2)
    assert mock_filter_spn.call_count == 10


@patch("spn_datasets.generator.DataTransformation._is_worker_process", return_value=True)
@patch("spn_datasets.generator.DataTransformation.Parallel")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_in_worker_process_runs_sequentially(
    mock_filter_spn, mock_parallel, mock_is_worker, base_petri_matrix
):
    """Inside a worker process, generate_petri_net_variations runs sequentially even above threshold."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "number_of_parallel_jobs": 2,
        "min_parallel_candidates": 1,
    }
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 10
    mock_parallel.assert_not_called()
    assert mock_filter_spn.call_count == 10


def _worker_probe_legacy_augment(petri_matrix):
    """Top-level helper for loky pickling: verifies worker guard via legacy SPNGenerate.augment_single_spn."""
    from unittest.mock import patch as _patch
    import SPNGenerate
    from spn_datasets.generator import DataTransformation as DT

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "number_of_parallel_jobs": 2,
        "min_parallel_candidates": 1,
    }
    with (
        _patch("spn_datasets.generator.DataTransformation.Parallel") as mock_inner_parallel,
        _patch("spn_datasets.generator.SPN.filter_spn") as mock_filter,
    ):
        mock_filter.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
        res = SPNGenerate.augment_single_spn({"petri_net": petri_matrix}, config)
        return DT._is_worker_process(), mock_inner_parallel.call_count, len(res)


def test_legacy_augment_single_spn_inside_loky_worker_avoids_nested_parallel(base_petri_matrix):
    """Legacy SPNGenerate.augment_single_spn benefits from the worker-process guard inside loky workers."""
    from joblib import Parallel, delayed

    worker_results = Parallel(n_jobs=2, backend="loky")(
        delayed(_worker_probe_legacy_augment)(base_petri_matrix) for _ in range(2)
    )
    for is_worker, inner_parallel_calls, num_variations in worker_results:
        assert is_worker is True
        assert inner_parallel_calls == 0
        assert num_variations == 10

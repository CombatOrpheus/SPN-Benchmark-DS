import json
import time
import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from spn_datasets.generator import SPN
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


@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
def test_generate_rate_variations(mock_prepare, base_petri_matrix):
    """Test the generation of rate variations prepares the SPN once and solves per draw."""
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (None, None, np.array([1.0]), True)
    mock_prepare.return_value = mock_prepared
    base_variation = {
        "petri_net": base_petri_matrix,
        "arr_vlist": [np.array([1, 0]), np.array([0, 1])],
        "arr_edge": np.array([[0, 1]]),
        "arr_tranidx": np.array([0]),
    }
    variations = _generate_rate_variations(base_variation, 5)
    assert len(variations) == 5
    assert mock_prepare.call_count == 1
    assert mock_prepared.solve_with_rates.call_count == 5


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


@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
def test_generate_lambda_variations(mock_prepare, base_petri_matrix):
    """Test the generation of lambda variations via the prepared SPN handle."""
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (
        np.array([0.5, 0.5]),
        np.array([[0.5, 0.5], [0.5, 0.5]]),
        np.array([0.5, 0.5]),
        True,
    )
    mock_prepare.return_value = mock_prepared
    petri_dict = {
        "petri_net": base_petri_matrix,
        "arr_vlist": [[1, 0], [0, 1]],
        "arr_edge": [[0, 1], [1, 0]],
        "arr_tranidx": [0, 1],
    }
    variations = generate_lambda_variations(petri_dict, 5)
    assert len(variations) == 5
    assert mock_prepare.call_count == 1
    assert mock_prepared.solve_with_rates.call_count == 5
    for var in variations:
        assert np.issubdtype(var["spn_labda"].dtype, np.integer)
        assert var["arr_vlist"].dtype == np.int32
        assert var["arr_edge"].dtype == np.int32
        assert var["arr_tranidx"].dtype == np.int32
        assert var["is_deadlock_free"] is True
        assert var["is_reversible"] is True
        assert var["is_safe"] is True
        assert var["max_tokens"] == 1


def _make_fake_filter_result(matrix):
    return {
        "petri_net": matrix,
        "arr_vlist": [np.array([1, 0]), np.array([0, 1])],
        "arr_edge": np.array([[0, 1]]),
        "arr_tranidx": np.array([0]),
    }


@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_early_stopping_caps_solver_calls(
    mock_filter_spn, mock_prepare, base_petri_matrix
):
    """Early stopping caps both filter_spn and rate solver calls to the exact budget."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)
    mock_prepare.return_value = mock_prepared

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
    assert mock_prepare.call_count == 1
    assert mock_prepared.solve_with_rates.call_count == 3


@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_early_stopping_caps_partial_rate_budget(
    mock_filter_spn, mock_prepare, base_petri_matrix
):
    """When remaining budget is smaller than num_rate_variations_per_structure, rate solves are capped."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)
    mock_prepare.return_value = mock_prepared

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
    assert mock_prepare.call_count == 1
    assert mock_prepared.solve_with_rates.call_count == 3


@pytest.mark.parametrize("limit", [0, -1, -10])
@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_zero_or_negative_limit(mock_filter_spn, mock_prepare, base_petri_matrix, limit):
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
    assert mock_prepare.call_count == 0


@pytest.mark.parametrize("extra_cfg", [{}, {"maximum_transformations_per_sample": None}])
@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_unbounded_evaluates_all_candidates(
    mock_filter_spn, mock_prepare, base_petri_matrix, extra_cfg
):
    """Omitting maximum_transformations_per_sample (or setting None) evaluates all candidates and rates."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)
    mock_prepare.return_value = mock_prepared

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
    assert mock_prepare.call_count == 6
    assert mock_prepared.solve_with_rates.call_count == 12
    assert len(variations) == 18


@patch("spn_datasets.generator.DataTransformation.Parallel")
@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_parallel_bounded_batches(
    mock_filter_spn, mock_prepare, mock_parallel, base_petri_matrix
):
    """Parallel mode dispatches bounded batches instead of all candidates at once."""
    batch_sizes = []

    class FakeParallel:
        def __init__(self, n_jobs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def __call__(self, tasks):
            task_list = list(tasks)
            batch_sizes.append(len(task_list))
            return [fn(*args, **kwargs) for fn, args, kwargs in task_list]

    mock_parallel.side_effect = FakeParallel
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)
    mock_prepare.return_value = mock_prepared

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
    assert mock_parallel.call_count == 1
    assert mock_filter_spn.call_count == 2
    assert mock_prepare.call_count == 1
    assert mock_prepared.solve_with_rates.call_count == 3


@patch("spn_datasets.generator.DataTransformation.effective_n_jobs", return_value=1)
@patch("spn_datasets.generator.DataTransformation.Parallel")
@patch("spn_datasets.generator.SPN.filter_spn")
def test_generate_petri_net_variations_effective_jobs_one_runs_sequentially(
    mock_filter_spn, mock_parallel, mock_eff_jobs, base_petri_matrix
):
    """When effective_n_jobs resolves to <= 1, generate_petri_net_variations stays sequential."""
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_token": True,
        "number_of_parallel_jobs": 4,
        "min_parallel_candidates": 1,
    }
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 10
    mock_parallel.assert_not_called()
    assert mock_filter_spn.call_count == 10


@patch("spn_datasets.generator.DataTransformation.Parallel")
@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
@patch("spn_datasets.generator.SPN.filter_spn")
@patch("spn_datasets.generator.DataTransformation._generate_candidate_matrices")
def test_generate_petri_net_variations_bounded_small_batch_creates_zero_pools(
    mock_gen_candidates, mock_filter_spn, mock_prepare, mock_parallel, base_petri_matrix
):
    """Bounded mode with 250 candidates, max=30, rates=5, n_jobs=4 creates zero Parallel pools."""
    mock_gen_candidates.return_value = [base_petri_matrix.copy() for _ in range(250)]
    mock_filter_spn.side_effect = lambda m, *args: (_make_fake_filter_result(m), True)
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)
    mock_prepare.return_value = mock_prepared

    config = {
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_rate_variations": True,
        "num_rate_variations_per_structure": 5,
        "max_candidates_per_structure": 250,
        "maximum_transformations_per_sample": 30,
        "number_of_parallel_jobs": 4,
    }
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 30
    mock_parallel.assert_not_called()
    assert mock_filter_spn.call_count == 5


@patch("spn_datasets.generator.DataTransformation.Parallel")
@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
@patch("spn_datasets.generator.SPN.filter_spn")
@patch("spn_datasets.generator.DataTransformation._generate_candidate_matrices")
def test_generate_petri_net_variations_bounded_parallel_reuses_single_pool_and_serializes_tail(
    mock_gen_candidates, mock_filter_spn, mock_prepare, mock_parallel, base_petri_matrix
):
    """Bounded parallel mode instantiates Parallel once and runs tail batches below threshold sequentially."""
    mock_gen_candidates.return_value = [base_petri_matrix.copy() for _ in range(15)]

    # First 5 candidates: 3 succeed (yielding 3 * 2 = 6 variations), 2 fail -> remaining = 4 -> next batch_size = 2 (< 4)
    # Next 2 candidates (tail batch): both succeed (yielding 2 * 2 = 4 variations) -> total = 10
    outcomes = [True, False, True, False, True, True, True]
    call_idx = {"i": 0}

    def fake_filter(m, *args):
        ok = outcomes[call_idx["i"]]
        call_idx["i"] += 1
        return (_make_fake_filter_result(m), ok) if ok else ({}, False)

    mock_filter_spn.side_effect = fake_filter
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (np.array([1.0]), np.array([1.0]), np.array([1.0]), True)
    mock_prepare.return_value = mock_prepared

    parallel_batch_sizes = []

    class FakeParallel:
        def __init__(self, n_jobs):
            self.n_jobs = n_jobs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def __call__(self, tasks):
            task_list = list(tasks)
            parallel_batch_sizes.append(len(task_list))
            return [fn(*args, **kwargs) for fn, args, kwargs in task_list]

    mock_parallel.side_effect = FakeParallel

    config = {
        "enable_add_edge": True,
        "enable_rate_variations": True,
        "num_rate_variations_per_structure": 1,
        "max_candidates_per_structure": 15,
        "maximum_transformations_per_sample": 10,
        "min_parallel_candidates": 4,
        "number_of_parallel_jobs": 2,
    }
    variations = generate_petri_net_variations(base_petri_matrix, config)

    assert len(variations) == 10
    assert mock_parallel.call_count == 1
    assert parallel_batch_sizes == [5]
    assert mock_filter_spn.call_count == 7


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


def _make_json_loaded_spn_dict(num_places=4, total_tokens=4):
    """Builds a connected, bounded ring SPN and round-trips it through JSON lists."""
    num_transitions = num_places
    petri_net = np.zeros((num_places, 2 * num_transitions + 1), dtype=int)
    for i in range(num_places):
        petri_net[i, i] = 1
        petri_net[(i + 1) % num_places, num_transitions + i] = 1
    petri_net[0, -1] = total_tokens

    res, success = SPN.filter_spn(petri_net, place_upper_bound=total_tokens, marks_lower_limit=2, marks_upper_limit=500)
    assert success is True

    raw_json_str = json.dumps(
        {
            "petri_net": res["petri_net"].tolist(),
            "arr_vlist": res["arr_vlist"].tolist(),
            "arr_edge": res["arr_edge"].tolist(),
            "arr_tranidx": res["arr_tranidx"].tolist(),
        }
    )
    return json.loads(raw_json_str)


def _baseline_generate_lambda_variations(petri_dict, num_lambda_variations):
    """Reference implementation calling SPN.get_spn_info on every firing-rate draw."""
    lambda_variations = []
    petri_net = petri_dict["petri_net"]
    num_transitions = (len(petri_net[0]) - 1) // 2

    while len(lambda_variations) < num_lambda_variations:
        lambda_values = np.random.randint(1, 11, size=num_transitions)
        results_dict, success = SPN.get_spn_info(
            petri_net,
            petri_dict["arr_vlist"],
            petri_dict["arr_edge"],
            petri_dict["arr_tranidx"],
            lambda_values,
        )
        if success:
            lambda_variations.append(results_dict)

    return lambda_variations


def _assert_variations_equal(actual_list, expected_list):
    assert len(actual_list) == len(expected_list)
    for actual, expected in zip(actual_list, expected_list):
        assert set(actual.keys()) == set(expected.keys())
        for key in expected:
            exp_val = expected[key]
            act_val = actual[key]
            if isinstance(exp_val, np.ndarray):
                assert isinstance(act_val, np.ndarray)
                assert act_val.shape == exp_val.shape, f"Shape mismatch for {key}"
                assert act_val.dtype == exp_val.dtype, f"Dtype mismatch for {key}"
                np.testing.assert_array_equal(act_val, exp_val)
            else:
                assert type(act_val) is type(exp_val), f"Type mismatch for {key}"
                assert act_val == exp_val, f"Value mismatch for {key}"


def test_generate_lambda_variations_equivalence_with_get_spn_info():
    """Hoisted generate_lambda_variations matches SPN.get_spn_info output identically under the same seed."""
    petri_dict = _make_json_loaded_spn_dict(num_places=4, total_tokens=3)

    np.random.seed(42)
    expected = _baseline_generate_lambda_variations(petri_dict, 10)

    np.random.seed(42)
    actual = generate_lambda_variations(petri_dict, 10)

    _assert_variations_equal(actual, expected)


def test_generate_lambda_variations_hoists_invariants_single_call():
    """SPN.is_connected, compute_qualitative_properties, and prepare_stochastic_net run once across all draws."""
    petri_dict = _make_json_loaded_spn_dict(num_places=3, total_tokens=2)

    with (
        patch("spn_datasets.generator.SPN.is_connected", wraps=SPN.is_connected) as spy_connected,
        patch(
            "spn_datasets.generator.SPN.compute_qualitative_properties",
            wraps=SPN.compute_qualitative_properties,
        ) as spy_qual,
        patch(
            "spn_datasets.generator.SPN.prepare_stochastic_net",
            wraps=SPN.prepare_stochastic_net,
        ) as spy_prepare,
        patch.object(
            SPN.PreparedSPN,
            "solve_with_rates",
            autospec=True,
            side_effect=SPN.PreparedSPN.solve_with_rates,
        ) as spy_solve,
        patch("spn_datasets.generator.SPN.generate_stochastic_net_task_with_rates") as spy_unprepared,
        patch("spn_datasets.generator.SPN.get_spn_info", wraps=SPN.get_spn_info) as spy_get_info,
    ):
        np.random.seed(7)
        variations = generate_lambda_variations(petri_dict, 10)

    assert len(variations) == 10
    assert spy_connected.call_count == 1
    assert spy_qual.call_count == 1
    assert spy_prepare.call_count == 1
    assert spy_solve.call_count == 10
    assert spy_unprepared.call_count == 0
    assert spy_get_info.call_count == 0


@pytest.mark.parametrize("num_variations", [0, -1, -5])
def test_generate_lambda_variations_non_positive_count(base_petri_matrix, num_variations):
    """Non-positive num_lambda_variations returns [] immediately without validating or solving."""
    petri_dict = {
        "petri_net": base_petri_matrix,
        "arr_vlist": [[1, 0], [0, 1]],
        "arr_edge": [[0, 1], [1, 0]],
        "arr_tranidx": [0, 1],
    }
    with (
        patch("spn_datasets.generator.SPN.is_connected", wraps=SPN.is_connected) as spy_connected,
        patch("spn_datasets.generator.SPN.prepare_stochastic_net") as mock_prepare,
    ):
        result = generate_lambda_variations(petri_dict, num_variations)

    assert result == []
    assert spy_connected.call_count == 0
    assert mock_prepare.call_count == 0


def test_generate_lambda_variations_disconnected_and_empty_inputs(base_petri_matrix):
    """Disconnected nets and empty arr_vlist return [] without hanging or invoking the solver."""
    disconnected_dict = {
        "petri_net": [[1, 0, 0, 0, 1], [0, 0, 0, 0, 0]],
        "arr_vlist": [[1, 0], [0, 1]],
        "arr_edge": [[0, 1]],
        "arr_tranidx": [0],
    }
    empty_vertices_dict = {
        "petri_net": base_petri_matrix,
        "arr_vlist": [],
        "arr_edge": [],
        "arr_tranidx": [],
    }
    with patch("spn_datasets.generator.SPN.prepare_stochastic_net") as mock_prepare:
        assert generate_lambda_variations(disconnected_dict, 5) == []
        assert generate_lambda_variations(empty_vertices_dict, 5) == []
        assert mock_prepare.call_count == 0


@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
def test_generate_lambda_variations_empty_edges_and_tranidx_shapes(mock_prepare, base_petri_matrix):
    """Empty arr_edge and arr_tranidx preserve (0, 2) and (0,) int array shapes matching _create_spn_result_dict."""
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (
        np.array([1.0]),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array([1.0, 0.0]),
        True,
    )
    mock_prepare.return_value = mock_prepared
    petri_dict = {
        "petri_net": base_petri_matrix.tolist(),
        "arr_vlist": [[1, 0]],
        "arr_edge": [],
        "arr_tranidx": [],
    }
    variations = generate_lambda_variations(petri_dict, 2)
    assert len(variations) == 2
    assert mock_prepare.call_count == 1
    assert mock_prepared.solve_with_rates.call_count == 2
    for var in variations:
        assert var["arr_edge"].shape == (0, 2)
        assert var["arr_edge"].dtype == np.int32
        assert var["arr_tranidx"].shape == (0,)
        assert var["arr_tranidx"].dtype == np.int32


@patch("spn_datasets.generator.SPN.prepare_stochastic_net")
def test_generate_lambda_variations_retry_cap_prevents_infinite_loop(mock_prepare, base_petri_matrix):
    """An unsolvable net terminates cleanly at the retry attempt cap instead of looping forever."""
    mock_prepared = MagicMock()
    mock_prepared.solve_with_rates.return_value = (None, None, None, False)
    mock_prepare.return_value = mock_prepared
    petri_dict = {
        "petri_net": base_petri_matrix.tolist(),
        "arr_vlist": [[1, 0], [0, 1]],
        "arr_edge": [[0, 1], [1, 0]],
        "arr_tranidx": [0, 1],
    }

    result = generate_lambda_variations(petri_dict, 5)
    assert result == []
    assert mock_prepare.call_count == 1
    assert mock_prepared.solve_with_rates.call_count == 50

    mock_prepare.reset_mock()
    mock_prepared.solve_with_rates.reset_mock()
    result_custom_cap = generate_lambda_variations(petri_dict, 5, max_attempts=7)
    assert result_custom_cap == []
    assert mock_prepare.call_count == 1
    assert mock_prepared.solve_with_rates.call_count == 7


def test_generate_lambda_variations_benchmark_json_loaded_spn():
    """Hoisted generate_lambda_variations is faster than per-draw SPN.get_spn_info on JSON-loaded SPNs."""
    petri_dict = _make_json_loaded_spn_dict(num_places=5, total_tokens=5)
    num_variations = 25

    # Warm up Numba JIT paths before timing
    np.random.seed(100)
    _baseline_generate_lambda_variations(petri_dict, 2)
    np.random.seed(100)
    generate_lambda_variations(petri_dict, 2)

    t0 = time.perf_counter()
    np.random.seed(123)
    expected = _baseline_generate_lambda_variations(petri_dict, num_variations)
    baseline_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    np.random.seed(123)
    actual = generate_lambda_variations(petri_dict, num_variations)
    hoisted_elapsed = time.perf_counter() - t1

    _assert_variations_equal(actual, expected)
    assert hoisted_elapsed < baseline_elapsed


@pytest.mark.parametrize(
    "num_places,total_tokens",
    [
        (4, 3),  # n = 20 (dense)
        (5, 5),  # n = 126 (dense)
        (5, 6),  # n = 210 (sparse)
    ],
)
def test_generate_rate_and_lambda_variations_exact_equivalence(num_places, total_tokens):
    """Both _generate_rate_variations and generate_lambda_variations match baseline bit-for-bit."""
    petri_dict = _make_json_loaded_spn_dict(num_places=num_places, total_tokens=total_tokens)
    base_var = {
        "petri_net": np.asarray(petri_dict["petri_net"]),
        "arr_vlist": np.asarray(petri_dict["arr_vlist"], dtype=np.int32),
        "arr_edge": np.asarray(petri_dict["arr_edge"], dtype=np.int32),
        "arr_tranidx": np.asarray(petri_dict["arr_tranidx"], dtype=np.int32),
        "is_deadlock_free": True,
        "is_reversible": True,
        "is_safe": False,
        "max_tokens": total_tokens,
    }

    # Compare _generate_rate_variations against direct generate_stochastic_net_task_with_rates loop
    np.random.seed(314)
    actual_rates = _generate_rate_variations(base_var, 8)

    np.random.seed(314)
    expected_rates = []
    num_trans = (base_var["petri_net"].shape[1] - 1) // 2
    for _ in range(8):
        new_rates = np.random.randint(1, 11, size=num_trans).astype(float)
        s_probs, m_dens, avg_marks, ok = SPN.generate_stochastic_net_task_with_rates(
            base_var["arr_vlist"], base_var["arr_edge"], base_var["arr_tranidx"], new_rates
        )
        if ok:
            expected_rates.append(
                {
                    "petri_net": base_var["petri_net"],
                    "arr_vlist": base_var["arr_vlist"],
                    "arr_edge": base_var["arr_edge"],
                    "arr_tranidx": base_var["arr_tranidx"],
                    "spn_labda": new_rates,
                    "spn_steadypro": s_probs,
                    "spn_markdens": m_dens,
                    "spn_allmus": avg_marks,
                    "spn_mu": float(avg_marks.sum()),
                    "is_deadlock_free": True,
                    "is_reversible": True,
                    "is_safe": False,
                    "max_tokens": total_tokens,
                }
            )
    _assert_variations_equal(actual_rates, expected_rates)

    # Compare generate_lambda_variations against _baseline_generate_lambda_variations
    np.random.seed(271)
    expected_lambdas = _baseline_generate_lambda_variations(petri_dict, 8)
    np.random.seed(271)
    actual_lambdas = generate_lambda_variations(petri_dict, 8)
    _assert_variations_equal(actual_lambdas, expected_lambdas)


@pytest.mark.parametrize("num_places,total_tokens", [(3, 2), (5, 6)])
def test_generate_lambda_variations_validates_graph_once_not_in_loop(num_places, total_tokens):
    """generate_lambda_variations validates static graph arrays once before the loop and zero times inside."""
    petri_dict = _make_json_loaded_spn_dict(num_places=num_places, total_tokens=total_tokens)

    with (
        patch.object(SPN, "_validate_state_equation_inputs", wraps=SPN._validate_state_equation_inputs) as spy_validate,
        patch.object(
            SPN.PreparedSPN,
            "solve_with_rates",
            autospec=True,
            side_effect=SPN.PreparedSPN.solve_with_rates,
        ) as spy_solve,
    ):
        np.random.seed(21)
        variations = generate_lambda_variations(petri_dict, 8)

    assert len(variations) == 8
    assert spy_validate.call_count == 1
    assert spy_solve.call_count >= 8

    # Out-of-range edges must still raise ValueError at entry
    bad_dict = dict(petri_dict)
    bad_edges = [list(e) for e in petri_dict["arr_edge"]]
    bad_edges[0][1] = len(petri_dict["arr_vlist"]) + 5
    bad_dict["arr_edge"] = bad_edges
    with pytest.raises(ValueError, match="edges"):
        generate_lambda_variations(bad_dict, 3)


@pytest.mark.parametrize("num_places,total_tokens", [(3, 2), (5, 6)])
def test_generate_rate_variations_validates_graph_once_not_in_loop(num_places, total_tokens):
    """_generate_rate_variations validates static graph arrays once before the loop and zero times inside."""
    petri_dict = _make_json_loaded_spn_dict(num_places=num_places, total_tokens=total_tokens)
    base_variation = {
        "petri_net": np.asarray(petri_dict["petri_net"], dtype=np.int32),
        "arr_vlist": np.asarray(petri_dict["arr_vlist"], dtype=np.int32),
        "arr_edge": np.asarray(petri_dict["arr_edge"], dtype=np.int32),
        "arr_tranidx": np.asarray(petri_dict["arr_tranidx"], dtype=np.int32),
    }

    with (
        patch.object(SPN, "_validate_state_equation_inputs", wraps=SPN._validate_state_equation_inputs) as spy_validate,
        patch.object(
            SPN.PreparedSPN,
            "solve_with_rates",
            autospec=True,
            side_effect=SPN.PreparedSPN.solve_with_rates,
        ) as spy_solve,
    ):
        np.random.seed(31)
        variations = _generate_rate_variations(base_variation, 6)

    assert len(variations) == 6
    assert spy_validate.call_count == 1
    assert spy_solve.call_count == 6

    # Out-of-range arc_transitions must still raise ValueError at entry
    bad_variation = dict(base_variation)
    bad_tranidx = base_variation["arr_tranidx"].copy()
    bad_tranidx[0] = num_places + 5
    bad_variation["arr_tranidx"] = bad_tranidx
    with pytest.raises(ValueError, match="arc_transitions"):
        _generate_rate_variations(bad_variation, 3)

import os
import subprocess
import tempfile
import sys
import h5py
import numpy as np
import toml
import json

from spn_datasets.utils import augment_data
from spn_datasets.utils import FileWriter as FW
from spn_datasets.utils.HDF5Reader import SPNDataReader


def create_dummy_hdf5_dataset(filepath, num_samples=2):
    """Creates a small legacy unpacked HDF5 dataset for testing augmentation."""
    config = {"original_data": True}
    with h5py.File(filepath, "w") as hf:
        hf.attrs["generation_config"] = json.dumps(config)
        dataset_group = hf.create_group("dataset_samples")
        for i in range(num_samples):
            sample_group = dataset_group.create_group(f"sample_{i:07d}")
            # Create a simple, valid-looking petri net
            petri_net = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 1, 0]], dtype=int)
            petri_net = np.hstack([petri_net, np.ones((petri_net.shape[0], 1), dtype=int)])
            sample_group.create_dataset("petri_net", data=petri_net)
            # Add other required fields for rate variations
            sample_group.create_dataset("arr_vlist", data=np.random.rand(5, 3))
            sample_group.create_dataset("arr_edge", data=np.random.rand(5, 2))
            sample_group.create_dataset("arr_tranidx", data=np.random.rand(5))


def create_dummy_packed_hdf5_dataset(filepath, num_samples=3):
    """Creates a small packed columnar HDF5 dataset for testing augmentation."""
    samples = []
    for i in range(num_samples):
        petri_net = np.array([[1, 0, 0, 1, 1], [0, 1, 1, 0, 1], [0, 0, 1, 0, 1]], dtype=np.int64)
        samples.append(
            {
                "petri_net": petri_net,
                "arr_vlist": np.arange((4 + i) * 3, dtype=np.float64).reshape(4 + i, 3),
                "arr_edge": np.arange((4 + i) * 2, dtype=np.int64).reshape(4 + i, 2),
                "arr_tranidx": np.arange(4 + i, dtype=np.int64),
                "spn_mu": float(i + 1.5),
            }
        )
    with h5py.File(filepath, "w") as hf:
        hf.attrs["generation_config"] = json.dumps({"original_data": True})
        FW.write_packed_hdf5(hf, samples)
        hf.attrs["total_samples_written"] = len(samples)
    return samples


def create_dummy_augmentation_config(filepath):
    """Creates a TOML config file for testing augmentation."""
    config = {
        "number_of_parallel_jobs": 1,
        "enable_add_edge": True,
        "enable_delete_edge": True,
        "enable_add_place": True,
        "enable_add_token": True,
        "enable_delete_token": True,
        "enable_rate_variations": True,
        "num_rate_variations_per_structure": 2,
        "place_upper_bound": 10,
        "marks_lower_limit": 2,
        "marks_upper_limit": 100,
    }
    with open(filepath, "w") as f:
        toml.dump(config, f)


def test_augmentation_script_runs_successfully():
    """
    Tests that the augment_data.py script runs without errors
    and produces a packed HDF5 augmented dataset.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "test_dataset.hdf5")
        output_file = os.path.join(tmpdir, "augmented_dataset.hdf5")
        config_file = os.path.join(tmpdir, "aug_config.toml")

        create_dummy_hdf5_dataset(input_file)
        create_dummy_augmentation_config(config_file)
        assert os.path.exists(input_file)
        assert os.path.exists(config_file)

        script_path = os.path.join(os.path.dirname(__file__), "..", "src", "spn_datasets", "utils", "augment_data.py")

        result = subprocess.run(
            [
                sys.executable,
                script_path,
                "--input",
                input_file,
                "--output",
                output_file,
                "--config",
                config_file,
            ],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, f"Script failed with error:\n{result.stderr}"
        assert os.path.exists(output_file), "The augmented output file was not created."

        with h5py.File(output_file, "r") as hf:
            assert "dataset_samples" not in hf, "Output should use packed HDF5, not legacy dataset_samples group."
            assert "augmentation_config" in hf.attrs, "Augmentation config missing from metadata."
            assert "total_samples_written" in hf.attrs, "total_samples_written missing from metadata."
            assert hf.attrs["total_samples_written"] > 0, "No samples were generated in the output file."

        with SPNDataReader(output_file) as reader:
            assert len(reader) > 0, "SPNDataReader found no samples in packed output."
            first_sample = reader.get_sample(0)
            assert "petri_net" in first_sample


def test_load_dataset_supports_packed_and_legacy_hdf5():
    """Tests that augment_data.load_dataset loads both packed and legacy HDF5 files accurately."""
    with tempfile.TemporaryDirectory() as tmpdir:
        packed_file = os.path.join(tmpdir, "packed.hdf5")
        legacy_file = os.path.join(tmpdir, "legacy.hdf5")

        expected_packed = create_dummy_packed_hdf5_dataset(packed_file, num_samples=3)
        create_dummy_hdf5_dataset(legacy_file, num_samples=2)

        loaded_packed = augment_data.load_dataset(packed_file)
        assert len(loaded_packed) == len(expected_packed)
        for actual, expected in zip(loaded_packed, expected_packed):
            assert set(actual.keys()) == set(expected.keys())
            for key, exp_val in expected.items():
                if isinstance(exp_val, np.ndarray):
                    assert actual[key].shape == exp_val.shape
                    assert actual[key].dtype == exp_val.dtype
                    np.testing.assert_array_equal(actual[key], exp_val)
                else:
                    assert actual[key] == exp_val

        loaded_legacy = augment_data.load_dataset(legacy_file)
        assert len(loaded_legacy) == 2
        assert all("petri_net" in sample for sample in loaded_legacy)


def test_save_dataset_writes_packed_hdf5_and_jsonl():
    """Tests that save_dataset writes packed HDF5 with root attributes and preserves JSONL output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        samples = [
            {
                "petri_net": np.array([[1, 0, 1], [0, 1, 1]], dtype=np.int64),
                "arr_vlist": np.array([[1, 0], [0, 1]], dtype=np.int64),
                "spn_mu": 3.5,
            },
            {
                "petri_net": np.array([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=np.int64),
                "arr_vlist": np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64),
                "spn_mu": 7.25,
            },
        ]
        config = {"number_of_parallel_jobs": 1, "enable_add_edge": True}

        hdf5_out = os.path.join(tmpdir, "out.hdf5")
        augment_data.save_dataset(hdf5_out, samples, config)

        with h5py.File(hdf5_out, "r") as hf:
            assert "dataset_samples" not in hf
            assert "petri_net_data" in hf
            assert "petri_net_ptr" in hf
            assert "petri_net_shapes" in hf
            assert json.loads(hf.attrs["augmentation_config"]) == config
            assert hf.attrs["total_samples_written"] == len(samples)

        with SPNDataReader(hdf5_out) as reader:
            assert len(reader) == len(samples)
            for actual, expected in zip(reader, samples):
                np.testing.assert_array_equal(actual["petri_net"], expected["petri_net"])
                np.testing.assert_array_equal(actual["arr_vlist"], expected["arr_vlist"])
                assert actual["spn_mu"] == expected["spn_mu"]

        jsonl_out = os.path.join(tmpdir, "out.jsonl")
        augment_data.save_dataset(jsonl_out, samples, config)
        with open(jsonl_out, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 3
        assert json.loads(lines[0]) == config


def test_augment_data_main_flat_parallelism_preserves_metadata_config():
    """augment_data.main passes number_of_parallel_jobs=1 to workers and saves original config in metadata."""
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "test_dataset.hdf5")
        output_file = os.path.join(tmpdir, "augmented_dataset.hdf5")
        config_file = os.path.join(tmpdir, "aug_config.toml")

        create_dummy_hdf5_dataset(input_file, num_samples=2)
        config_data = {
            "number_of_parallel_jobs": 4,
            "min_parallel_augment_samples": 1,
            "min_parallel_candidates": 1,
            "enable_add_edge": True,
            "enable_delete_edge": True,
            "enable_add_token": True,
            "enable_rate_variations": False,
            "place_upper_bound": 10,
            "marks_lower_limit": 2,
            "marks_upper_limit": 100,
        }
        with open(config_file, "w") as f:
            toml.dump(config_data, f)

        outer_n_jobs = []

        class FakeParallel:
            def __init__(self, n_jobs, backend="loky", **kwargs):
                outer_n_jobs.append(n_jobs)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

            def __call__(self, tasks):
                return [fn(*args, **kwargs) for fn, args, kwargs in tasks]

        with (
            patch.object(
                sys,
                "argv",
                ["augment_data.py", "--input", input_file, "--output", output_file, "--config", config_file],
            ),
            patch("spn_datasets.utils.augment_data.Parallel", side_effect=FakeParallel),
            patch("spn_datasets.generator.DataTransformation.Parallel") as mock_inner_parallel,
            patch("spn_datasets.generator.SPN.filter_spn", side_effect=lambda m, *args: ({"petri_net": m}, True)),
        ):
            augment_data.main()

        assert outer_n_jobs == [4]
        mock_inner_parallel.assert_not_called()
        assert os.path.exists(output_file)

        with h5py.File(output_file, "r") as hf:
            saved_config = json.loads(hf.attrs["augmentation_config"])
            assert saved_config["number_of_parallel_jobs"] == 4
            assert "dataset_samples" not in hf
            assert hf.attrs["total_samples_written"] > 0

        with SPNDataReader(output_file) as reader:
            assert len(reader) > 0


def test_load_dataset_with_and_without_keys_hdf5_and_jsonl():
    """load_dataset preserves full loads when keys=None and projects columns for HDF5 and JSONL."""
    import pytest

    with tempfile.TemporaryDirectory() as tmpdir:
        packed_file = os.path.join(tmpdir, "packed.hdf5")
        legacy_file = os.path.join(tmpdir, "legacy.hdf5")
        jsonl_file = os.path.join(tmpdir, "samples.jsonl")

        expected_packed = create_dummy_packed_hdf5_dataset(packed_file, num_samples=3)
        create_dummy_hdf5_dataset(legacy_file, num_samples=2)
        augment_data.save_dataset(jsonl_file, expected_packed, {"original_data": True})

        # Without keys: JSONL returns all columns
        full_jsonl = augment_data.load_dataset(jsonl_file)
        assert len(full_jsonl) == len(expected_packed)
        assert all(set(s.keys()) == set(expected_packed[0].keys()) for s in full_jsonl)

        # With keys=("petri_net",): packed HDF5, legacy HDF5, and JSONL return only petri_net
        slim_packed = augment_data.load_dataset(packed_file, keys=("petri_net",))
        assert len(slim_packed) == len(expected_packed)
        for actual, expected in zip(slim_packed, expected_packed):
            assert set(actual.keys()) == {"petri_net"}
            np.testing.assert_array_equal(actual["petri_net"], expected["petri_net"])

        slim_legacy = augment_data.load_dataset(legacy_file, keys=("petri_net",))
        assert len(slim_legacy) == 2
        assert all(set(s.keys()) == {"petri_net"} for s in slim_legacy)

        slim_jsonl = augment_data.load_dataset(jsonl_file, keys=("petri_net",))
        assert len(slim_jsonl) == len(expected_packed)
        for actual, expected in zip(slim_jsonl, expected_packed):
            assert set(actual.keys()) == {"petri_net"}
            np.testing.assert_array_equal(np.asarray(actual["petri_net"]), expected["petri_net"])

        # Invalid keys on JSONL raises TypeError
        with pytest.raises(TypeError):
            augment_data.load_dataset(jsonl_file, keys="petri_net")


def test_augment_data_main_loads_and_dispatches_only_petri_net():
    """augment_data.main reads only petri_net from HDF5 and dispatches slim packed payloads to workers."""
    from unittest.mock import patch
    from spn_datasets.utils.parallel_ipc import _is_packed_samples, _unpack_samples

    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "packed_dataset.hdf5")
        output_file = os.path.join(tmpdir, "augmented_dataset.hdf5")
        config_file = os.path.join(tmpdir, "aug_config.toml")

        create_dummy_packed_hdf5_dataset(input_file, num_samples=3)
        config_data = {
            "number_of_parallel_jobs": 2,
            "min_parallel_augment_samples": 1,
            "enable_add_edge": True,
            "enable_rate_variations": False,
            "place_upper_bound": 10,
            "marks_lower_limit": 2,
            "marks_upper_limit": 100,
        }
        with open(config_file, "w") as f:
            toml.dump(config_data, f)

        dispatched_samples = []
        accessed_datasets = []
        orig_getitem = h5py.Dataset.__getitem__

        def tracking_getitem(ds, args):
            accessed_datasets.append(ds.name)
            return orig_getitem(ds, args)

        class FakeParallel:
            def __init__(self, n_jobs, backend="loky", **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

            def __call__(self, tasks):
                results = []
                for fn, args, kwargs in tasks:
                    assert _is_packed_samples(args[0])
                    dispatched_samples.extend(_unpack_samples(args[0]))
                    results.append(fn(*args, **kwargs))
                return results

        with (
            patch.object(
                sys,
                "argv",
                ["augment_data.py", "--input", input_file, "--output", output_file, "--config", config_file],
            ),
            patch.object(h5py.Dataset, "__getitem__", tracking_getitem),
            patch("spn_datasets.utils.augment_data.Parallel", side_effect=FakeParallel),
            patch("spn_datasets.generator.SPN.filter_spn", side_effect=lambda m, *args: ({"petri_net": m}, True)),
        ):
            augment_data.main()

        assert len(dispatched_samples) == 3
        assert all(set(sample.keys()) == {"petri_net"} for sample in dispatched_samples)
        assert accessed_datasets
        assert set(accessed_datasets) <= {"/petri_net_ptr", "/petri_net_shapes", "/petri_net_data"}


def test_augment_data_main_below_threshold_and_effective_jobs_one_stay_sequential():
    """augment_data.main does not instantiate Parallel below min_parallel_augment_samples or when effective_n_jobs <= 1."""
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "packed_dataset.hdf5")
        output_file = os.path.join(tmpdir, "augmented_dataset.hdf5")
        config_file = os.path.join(tmpdir, "aug_config.toml")

        create_dummy_packed_hdf5_dataset(input_file, num_samples=5)

        # Case 1: n_jobs=4 but len(input_samples)=5 < default min_parallel_augment_samples (200)
        config_default_thresh = {
            "number_of_parallel_jobs": 4,
            "enable_add_edge": True,
            "enable_rate_variations": False,
            "place_upper_bound": 10,
            "marks_lower_limit": 2,
            "marks_upper_limit": 100,
        }
        with open(config_file, "w") as f:
            toml.dump(config_default_thresh, f)

        with (
            patch.object(
                sys,
                "argv",
                ["augment_data.py", "--input", input_file, "--output", output_file, "--config", config_file],
            ),
            patch("spn_datasets.utils.augment_data.Parallel") as mock_parallel,
            patch("spn_datasets.generator.SPN.filter_spn", side_effect=lambda m, *args: ({"petri_net": m}, True)),
        ):
            augment_data.main()

        mock_parallel.assert_not_called()
        with SPNDataReader(output_file) as reader:
            assert len(reader) > 0

        # Case 2: Above threshold, but effective_n_jobs returns 1
        config_low_thresh = {**config_default_thresh, "min_parallel_augment_samples": 1}
        with open(config_file, "w") as f:
            toml.dump(config_low_thresh, f)

        with (
            patch.object(
                sys,
                "argv",
                ["augment_data.py", "--input", input_file, "--output", output_file, "--config", config_file],
            ),
            patch("spn_datasets.utils.augment_data.effective_n_jobs", return_value=1),
            patch("spn_datasets.utils.augment_data.Parallel") as mock_parallel_eff1,
            patch("spn_datasets.generator.SPN.filter_spn", side_effect=lambda m, *args: ({"petri_net": m}, True)),
        ):
            augment_data.main()

        mock_parallel_eff1.assert_not_called()


def test_augment_data_main_parallel_chunked_packed_ipc_and_schemas():
    """augment_data.main dispatches coarse packed chunks with distinct seeds and writes valid HDF5 and JSONL outputs."""
    from unittest.mock import patch
    import pytest
    from spn_datasets.utils.parallel_ipc import _is_packed_samples

    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "packed_dataset.hdf5")
        output_h5 = os.path.join(tmpdir, "augmented_dataset.hdf5")
        output_jsonl = os.path.join(tmpdir, "augmented_dataset.jsonl")
        config_file = os.path.join(tmpdir, "aug_config.toml")

        create_dummy_packed_hdf5_dataset(input_file, num_samples=8)
        config_data = {
            "number_of_parallel_jobs": 4,
            "min_parallel_augment_samples": 4,
            "parallel_batch_size": 3,
            "random_seed": 2026,
            "enable_add_edge": True,
            "enable_rate_variations": False,
            "place_upper_bound": 10,
            "marks_lower_limit": 2,
            "marks_upper_limit": 100,
        }
        with open(config_file, "w") as f:
            toml.dump(config_data, f)

        init_calls = []
        dispatched_chunk_counts = []
        dispatched_seeds = []

        class FakeParallel:
            def __init__(self, n_jobs, backend="loky", return_as="list", **kwargs):
                init_calls.append((n_jobs, backend, return_as))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

            def __call__(self, tasks):
                for fn, args, kwargs in tasks:
                    packed_in, worker_cfg, seed = args
                    assert _is_packed_samples(packed_in)
                    assert worker_cfg["number_of_parallel_jobs"] == 1
                    dispatched_chunk_counts.append(packed_in["count"])
                    dispatched_seeds.append(seed)
                    packed_out = fn(*args, **kwargs)
                    assert _is_packed_samples(packed_out)
                    yield packed_out

        def fake_filter(m, *args):
            return (
                {
                    "petri_net": m,
                    "arr_vlist": np.array([[1, 0, 0], [0, 1, 0]], dtype=np.int32),
                    "spn_mu": 1.5,
                },
                True,
            )

        with (
            patch.object(
                sys,
                "argv",
                ["augment_data.py", "--input", input_file, "--output", output_h5, "--config", config_file],
            ),
            patch("spn_datasets.utils.augment_data.Parallel", side_effect=FakeParallel),
            patch("spn_datasets.generator.SPN.filter_spn", side_effect=fake_filter),
        ):
            augment_data.main()

        assert init_calls == [(4, "loky", "generator")]
        assert dispatched_chunk_counts == [3, 3, 2]
        assert len(set(dispatched_seeds)) == 3

        with h5py.File(output_h5, "r") as hf:
            assert "dataset_samples" not in hf
            assert "petri_net_data" in hf
            assert "arr_vlist_data" in hf
            assert "spn_mu" in hf
            saved_cfg = json.loads(hf.attrs["augmentation_config"])
            assert saved_cfg["number_of_parallel_jobs"] == 4
            h5_count = int(hf.attrs["total_samples_written"])
            assert h5_count > 0

        # JSONL output with real loky execution
        real_cfg = {
            "number_of_parallel_jobs": 2,
            "min_parallel_augment_samples": 2,
            "parallel_batch_size": 2,
            "random_seed": 2026,
            "enable_add_edge": True,
            "enable_delete_edge": True,
            "enable_rate_variations": False,
            "maximum_transformations_per_sample": 2,
            "place_upper_bound": 10,
            "marks_lower_limit": 2,
            "marks_upper_limit": 100,
        }
        with open(config_file, "w") as f:
            toml.dump(real_cfg, f)

        small_input = os.path.join(tmpdir, "small_packed.hdf5")
        create_dummy_packed_hdf5_dataset(small_input, num_samples=4)
        with patch.object(
            sys,
            "argv",
            ["augment_data.py", "--input", small_input, "--output", output_jsonl, "--config", config_file],
        ):
            augment_data.main()

        with open(output_jsonl, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) > 1
        assert json.loads(lines[0])["number_of_parallel_jobs"] == 2
        first_record = json.loads(lines[1])
        assert "petri_net" in first_record
        assert "spn_mu" in first_record

        # Non-positive parallel_batch_size raises ValueError
        bad_cfg = {**real_cfg, "parallel_batch_size": 0}
        with open(config_file, "w") as f:
            toml.dump(bad_cfg, f)
        with (
            patch.object(
                sys,
                "argv",
                ["augment_data.py", "--input", small_input, "--output", output_h5, "--config", config_file],
            ),
            pytest.raises(ValueError, match="parallel_batch_size"),
        ):
            augment_data.main()

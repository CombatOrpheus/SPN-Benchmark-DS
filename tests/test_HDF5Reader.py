from unittest.mock import patch

import h5py
import numpy as np
import pytest

from spn_datasets.utils.FileWriter import write_packed_hdf5, write_to_hdf5
from spn_datasets.utils.HDF5Reader import DEFAULT_BATCH_SIZE, DEFAULT_RDCC_NBYTES, SPNDataReader


def _baseline_read_packed_sample(hdf5_path, index):
    """Reference implementation matching the original SPNDataReader._get_packed_sample."""
    with h5py.File(hdf5_path, "r") as hf:
        keys = set()
        for k in hf.keys():
            if k.endswith("_data"):
                keys.add(k[:-5])
            elif k.endswith("_shapes"):
                keys.add(k[:-7])
            elif k.endswith("_ptr"):
                keys.add(k[:-4])
            else:
                keys.add(k)

        sample = {}
        for key in keys:
            if f"{key}_ptr" in hf:
                ptr = hf[f"{key}_ptr"]
                start = ptr[index]
                end = ptr[index + 1]
                data_flat = hf[f"{key}_data"][start:end]
                shape = hf[f"{key}_shapes"][index]
                sample[key] = data_flat.reshape(shape)
            elif key in hf:
                ds = hf[key]
                if ds.ndim > 0:
                    val = ds[index]
                    if isinstance(val, bytes):
                        sample[key] = val.decode("utf-8")
                    else:
                        sample[key] = val
        return sample


def _assert_samples_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        a = actual[key]
        e = expected[key]
        assert type(a) is type(e), f"Type mismatch for key '{key}': {type(a)} != {type(e)}"
        if isinstance(e, np.ndarray):
            assert a.shape == e.shape, f"Shape mismatch for key '{key}': {a.shape} != {e.shape}"
            assert a.dtype == e.dtype, f"Dtype mismatch for key '{key}': {a.dtype} != {e.dtype}"
            assert np.array_equal(a, e), f"Value mismatch for key '{key}'"
        else:
            assert a == e, f"Scalar mismatch for key '{key}': {a!r} != {e!r}"


@pytest.fixture
def packed_hdf5_path(tmp_path):
    """Creates a packed HDF5 file with variable-shape arrays, scalars, and UTF-8 strings."""
    samples = []
    rng = np.random.default_rng(42)
    labels = ["alpha", "beta", "gamma_λ", "delta_日本語", "epsilon_é"]

    for i in range(15):
        rows = 2 + (i % 4)
        cols = 3 + (i % 3)
        samples.append(
            {
                "petri_net": rng.integers(0, 10, size=(rows, cols), dtype=np.int32),
                "spn_steadypro": rng.random(size=(rows,), dtype=np.float64),
                "is_deadlock_free": bool(i % 2 == 0),
                "max_tokens": int(10 + i),
                "spn_mu": float(0.25 * (i + 1)),
                "label": labels[i % len(labels)],
            }
        )

    path = tmp_path / "packed.hdf5"
    with h5py.File(path, "w") as hf:
        write_packed_hdf5(hf, [{k: v for k, v in s.items() if k != "label"} for s in samples])
        hf.create_dataset(
            "label",
            data=[s["label"] for s in samples],
            dtype=h5py.string_dtype(encoding="utf-8"),
            compression="gzip",
            compression_opts=4,
        )
        # Also include a 0-d dataset to verify it is ignored just like baseline
        hf.create_dataset("scalar_meta_0d", data=123)
    return path, samples


@pytest.fixture
def legacy_hdf5_path(tmp_path):
    """Creates a legacy unpacked HDF5 file under the 'dataset_samples' group."""
    samples = []
    for i in range(6):
        samples.append(
            {
                "petri_net": np.arange(6, dtype=np.int32).reshape(2, 3) + i,
                "spn_mu": np.float64(i * 1.5),
                "is_safe": np.bool_(i % 2 == 0),
            }
        )

    path = tmp_path / "legacy.hdf5"
    with h5py.File(path, "w") as hf:
        group = hf.create_group("dataset_samples")
        for i, sample in enumerate(samples):
            sg = group.create_group(f"sample_{i:04d}")
            write_to_hdf5(sg, sample)
    return path, samples


@pytest.mark.parametrize("batch_size", [1, 4, 15, 64])
def test_packed_equivalence_with_baseline(packed_hdf5_path, batch_size):
    path, _ = packed_hdf5_path
    expected = [_baseline_read_packed_sample(path, i) for i in range(15)]

    # Context manager: iteration and random access
    with SPNDataReader(path, batch_size=batch_size) as reader:
        assert len(reader) == 15
        iter_samples = list(reader)
        assert len(iter_samples) == 15
        for i in range(15):
            _assert_samples_equal(iter_samples[i], expected[i])
            _assert_samples_equal(reader.get_sample(i), expected[i])

    # Non-context-manager: iteration and random access
    reader = SPNDataReader(path, batch_size=batch_size)
    assert len(reader) == 15
    iter_samples_noctx = list(reader)
    assert len(iter_samples_noctx) == 15
    for i in range(15):
        _assert_samples_equal(iter_samples_noctx[i], expected[i])
        _assert_samples_equal(reader.get_sample(i), expected[i])


def test_utf8_string_scalars_decoded(packed_hdf5_path):
    path, raw_samples = packed_hdf5_path

    with SPNDataReader(path, batch_size=4) as reader:
        for i, sample in enumerate(reader):
            assert isinstance(sample["label"], str)
            assert sample["label"] == raw_samples[i]["label"]
        assert reader.get_sample(2)["label"] == "gamma_λ"
        assert reader.get_sample(3)["label"] == "delta_日本語"

    reader = SPNDataReader(path, batch_size=4)
    assert reader.get_sample(3)["label"] == "delta_日本語"


def test_legacy_unpacked_compatibility(legacy_hdf5_path):
    path, expected = legacy_hdf5_path

    with SPNDataReader(path) as reader:
        assert len(reader) == len(expected)
        iter_samples = list(reader)
        assert len(iter_samples) == len(expected)
        for i in range(len(expected)):
            _assert_samples_equal(iter_samples[i], expected[i])
            _assert_samples_equal(reader.get_sample(i), expected[i])

    reader = SPNDataReader(path)
    assert len(reader) == len(expected)
    iter_samples_noctx = list(reader)
    assert len(iter_samples_noctx) == len(expected)
    for i in range(len(expected)):
        _assert_samples_equal(iter_samples_noctx[i], expected[i])
        _assert_samples_equal(reader.get_sample(i), expected[i])


@pytest.mark.parametrize("bad_index", [-1, -100, 15, 16])
def test_out_of_bounds_packed_index_error(packed_hdf5_path, bad_index):
    path, _ = packed_hdf5_path
    expected_msg = f"Index {bad_index} out of range (length 15)."

    with SPNDataReader(path) as reader:
        with pytest.raises(IndexError, match=f"^{expected_msg}$".replace("(", r"\(").replace(")", r"\)")):
            reader.get_sample(bad_index)

    reader = SPNDataReader(path)
    with pytest.raises(IndexError, match=f"^{expected_msg}$".replace("(", r"\(").replace(")", r"\)")):
        reader.get_sample(bad_index)


@pytest.mark.parametrize("bad_index", [-1, 6, 10])
def test_out_of_bounds_legacy_index_error(legacy_hdf5_path, bad_index):
    path, _ = legacy_hdf5_path
    expected_msg = f"Index {bad_index} out of range (length 6)."

    with SPNDataReader(path) as reader:
        with pytest.raises(IndexError, match=f"^{expected_msg}$".replace("(", r"\(").replace(")", r"\)")):
            reader.get_sample(bad_index)

    reader = SPNDataReader(path)
    with pytest.raises(IndexError, match=f"^{expected_msg}$".replace("(", r"\(").replace(")", r"\)")):
        reader.get_sample(bad_index)


def test_get_sample_outside_context_manager_opens_file_once(packed_hdf5_path, legacy_hdf5_path):
    packed_path, _ = packed_hdf5_path
    legacy_path, _ = legacy_hdf5_path
    real_h5py_file = h5py.File

    # Packed valid access
    reader_packed = SPNDataReader(packed_path)
    with patch("spn_datasets.utils.HDF5Reader.h5py.File", wraps=real_h5py_file) as mock_file:
        sample = reader_packed.get_sample(3)
        assert "petri_net" in sample
        assert mock_file.call_count == 1

    # Packed out-of-bounds access should still open only once
    with patch("spn_datasets.utils.HDF5Reader.h5py.File", wraps=real_h5py_file) as mock_file:
        with pytest.raises(IndexError):
            reader_packed.get_sample(999)
        assert mock_file.call_count == 1

    # Legacy valid access
    reader_legacy = SPNDataReader(legacy_path)
    with patch("spn_datasets.utils.HDF5Reader.h5py.File", wraps=real_h5py_file) as mock_file:
        sample = reader_legacy.get_sample(2)
        assert "petri_net" in sample
        assert mock_file.call_count == 1


def test_context_manager_caches_and_clears_metadata(packed_hdf5_path):
    path, _ = packed_hdf5_path
    real_h5py_file = h5py.File
    custom_rdcc = 8 * 1024 * 1024

    reader = SPNDataReader(path, batch_size=8, rdcc_nbytes=custom_rdcc)
    assert reader._file is None
    assert reader._data_datasets is None
    assert reader._ptrs is None
    assert reader._shapes is None
    assert reader._shape_tuples is None
    assert reader._scalar_datasets is None

    with patch("spn_datasets.utils.HDF5Reader.h5py.File", wraps=real_h5py_file) as mock_file:
        with reader:
            mock_file.assert_called_once_with(path, "r", rdcc_nbytes=custom_rdcc)
            assert reader._file is not None
            assert isinstance(reader._data_datasets, dict)
            assert set(reader._data_datasets.keys()) == {"petri_net", "spn_steadypro"}
            assert set(reader._ptrs.keys()) == {"petri_net", "spn_steadypro"}
            assert set(reader._shapes.keys()) == {"petri_net", "spn_steadypro"}
            assert set(reader._shape_tuples.keys()) == {"petri_net", "spn_steadypro"}
            assert set(reader._scalar_datasets.keys()) == {"is_deadlock_free", "max_tokens", "spn_mu", "label"}
            for ptr_arr in reader._ptrs.values():
                assert isinstance(ptr_arr, np.ndarray)
            for key, shape_arr in reader._shapes.items():
                assert isinstance(shape_arr, np.ndarray)
                tuples = reader._shape_tuples[key]
                assert isinstance(tuples, list)
                assert len(tuples) == 15
                assert all(isinstance(t, tuple) and all(isinstance(dim, int) for dim in t) for t in tuples)
                assert tuples == [tuple(int(x) for x in row) for row in shape_arr]
            for scalar_arr in reader._scalar_datasets.values():
                assert isinstance(scalar_arr, np.ndarray)

    # All caches must be cleared on __exit__
    assert reader._file is None
    assert reader._sample_keys is None
    assert reader._is_packed is False
    assert reader._length == 0
    assert reader._packed_keys is None
    assert reader._data_datasets is None
    assert reader._ptrs is None
    assert reader._shapes is None
    assert reader._shape_tuples is None
    assert reader._scalar_datasets is None

    # Re-entering should work cleanly
    with reader:
        assert len(reader) == 15
        assert reader.get_sample(0)["max_tokens"] == 10


def test_early_exit_does_not_read_entire_dataset(packed_hdf5_path):
    path, _ = packed_hdf5_path

    class CountingDatasetProxy:
        def __init__(self, ds):
            self._ds = ds
            self.slice_calls = []

        def __getitem__(self, item):
            self.slice_calls.append(item)
            return self._ds[item]

    with SPNDataReader(path, batch_size=4) as reader:
        proxy = CountingDatasetProxy(reader._data_datasets["petri_net"])
        reader._data_datasets["petri_net"] = proxy

        seen = []
        for i, sample in enumerate(reader):
            seen.append(sample)
            if i >= 2:  # Stop after 3 samples (within first batch of 4)
                break

        assert len(seen) == 3
        # Only 1 batch slice should have been read, not the entire dataset
        assert len(proxy.slice_calls) == 1
        first_slice = proxy.slice_calls[0]
        assert first_slice == slice(0, int(reader._ptrs["petri_net"][4]))


def test_caller_isolation_mutating_yielded_sample(packed_hdf5_path):
    path, _ = packed_hdf5_path

    with SPNDataReader(path, batch_size=8) as reader:
        baseline_samples = [reader.get_sample(i) for i in range(8)]

        yielded = []
        for i, sample in enumerate(reader):
            if i == 8:
                break
            # Mutate the yielded arrays in place
            sample["petri_net"][:] = -999
            sample["spn_steadypro"][:] = -1.0
            yielded.append(sample)

        # Verify mutating sample i did not corrupt sample i+1 before it was yielded
        # Re-read sample 0..7 in a second pass, mutating only even indices and checking odd indices
        pass2 = list(reader)[:8]
        for i in range(0, 8, 2):
            pass2[i]["petri_net"][:] = 77777
            pass2[i]["spn_steadypro"][:] = 999.0

        for i in range(1, 8, 2):
            assert np.array_equal(pass2[i]["petri_net"], baseline_samples[i]["petri_net"])
            assert np.array_equal(pass2[i]["spn_steadypro"], baseline_samples[i]["spn_steadypro"])


def test_edge_case_datasets(tmp_path):
    # 1. Empty HDF5 file
    empty_path = tmp_path / "empty.hdf5"
    with h5py.File(empty_path, "w"):
        pass

    with SPNDataReader(empty_path) as reader:
        assert len(reader) == 0
        assert list(reader) == []
        with pytest.raises(IndexError, match=r"Index 0 out of range \(length 0\)\."):
            reader.get_sample(0)

    # 2. Scalar-only packed file
    scalar_path = tmp_path / "scalars_only.hdf5"
    with h5py.File(scalar_path, "w") as hf:
        hf.create_dataset("a", data=np.arange(5, dtype=np.int64))
        hf.create_dataset("b", data=[f"s_{i}" for i in range(5)], dtype=h5py.string_dtype(encoding="utf-8"))

    with SPNDataReader(scalar_path, batch_size=2) as reader:
        assert len(reader) == 5
        got = list(reader)
        assert [s["a"] for s in got] == [0, 1, 2, 3, 4]
        assert [s["b"] for s in got] == ["s_0", "s_1", "s_2", "s_3", "s_4"]

    # 3. Array-only packed file with an empty (0-element) array sample
    arr_path = tmp_path / "arrays_with_empty.hdf5"
    arr_samples = [
        {"mat": np.zeros((0, 2), dtype=np.float32)},
        {"mat": np.ones((2, 2), dtype=np.float32)},
        {"mat": np.zeros((0, 2), dtype=np.float32)},
    ]
    with h5py.File(arr_path, "w") as hf:
        write_packed_hdf5(hf, arr_samples)

    with SPNDataReader(arr_path, batch_size=2) as reader:
        assert len(reader) == 3
        got = list(reader)
        for i, expected in enumerate(arr_samples):
            _assert_samples_equal(got[i], expected)
            _assert_samples_equal(reader.get_sample(i), expected)


def test_constructor_defaults_and_validation(packed_hdf5_path):
    path, _ = packed_hdf5_path
    r = SPNDataReader(path)
    assert r.batch_size == DEFAULT_BATCH_SIZE
    assert r.rdcc_nbytes == DEFAULT_RDCC_NBYTES

    for bad_bs in [0, -5, True, 1.5, "64"]:
        with pytest.raises(ValueError, match="batch_size"):
            SPNDataReader(path, batch_size=bad_bs)

    for bad_rdcc in [-1, False, 1.5, "1024"]:
        with pytest.raises(ValueError, match="rdcc_nbytes"):
            SPNDataReader(path, rdcc_nbytes=bad_rdcc)


def test_get_sample_zero_hdf5_scalar_reads_and_exact_types(packed_hdf5_path):
    path, _ = packed_hdf5_path
    expected = [_baseline_read_packed_sample(path, i) for i in range(15)]

    orig_getitem = h5py.Dataset.__getitem__
    accessed_datasets = []

    def tracking_getitem(ds, args):
        accessed_datasets.append(ds.name)
        return orig_getitem(ds, args)

    with SPNDataReader(path) as reader:
        with patch.object(h5py.Dataset, "__getitem__", tracking_getitem):
            for i in range(15):
                sample = reader.get_sample(i)
                _assert_samples_equal(sample, expected[i])
                assert type(sample["label"]) is str

    # Only packed *_data datasets should be read from HDF5 during get_sample;
    # zero HDF5 reads should occur for 1D scalar columns or *_shapes/*_ptr.
    assert accessed_datasets
    assert set(accessed_datasets) == {"/petri_net_data", "/spn_steadypro_data"}


def test_multidim_unpacked_dataset_not_preloaded(tmp_path):
    path = tmp_path / "multidim_unpacked.hdf5"
    scalar_vals = np.arange(5, dtype=np.int64)
    matrix_vals = np.arange(15, dtype=np.float32).reshape(5, 3)

    with h5py.File(path, "w") as hf:
        hf.create_dataset("scalar_col", data=scalar_vals)
        hf.create_dataset("matrix_col", data=matrix_vals)

    with SPNDataReader(path, batch_size=2) as reader:
        assert len(reader) == 5
        assert isinstance(reader._scalar_datasets["scalar_col"], np.ndarray)
        assert isinstance(reader._scalar_datasets["matrix_col"], h5py.Dataset)

        iter_samples = list(reader)
        assert len(iter_samples) == 5
        for i in range(5):
            expected = {"scalar_col": scalar_vals[i], "matrix_col": matrix_vals[i]}
            _assert_samples_equal(iter_samples[i], expected)
            _assert_samples_equal(reader.get_sample(i), expected)


def test_shape_tuples_lazily_materialized(packed_hdf5_path):
    path, _ = packed_hdf5_path
    reader = SPNDataReader(path, batch_size=4)
    assert reader._shape_tuples_cache is None
    assert reader._shape_tuples is None

    with reader:
        # Entering context manager must not eagerly build shape tuples
        assert reader._shape_tuples_cache is None
        assert reader._shapes["spn_steadypro"].shape == (15, 1)
        assert reader._shapes["petri_net"].shape == (15, 2)

        # Random access via get_sample must not trigger _shape_tuples construction
        sample0 = reader.get_sample(0)
        sample14 = reader.get_sample(14)
        assert sample0["petri_net"].shape == tuple(reader._shapes["petri_net"][0])
        assert sample14["spn_steadypro"].shape == tuple(reader._shapes["spn_steadypro"][14])
        assert reader._shape_tuples_cache is None

        # Full iteration must not trigger _shape_tuples construction
        iter_samples = list(reader)
        assert len(iter_samples) == 15
        assert reader._shape_tuples_cache is None

        # Accessing _shape_tuples populates and caches the dict
        tuples = reader._shape_tuples
        assert reader._shape_tuples_cache is tuples
        assert reader._shape_tuples is tuples
        assert set(tuples.keys()) == {"petri_net", "spn_steadypro"}
        for key, shape_arr in reader._shapes.items():
            assert tuples[key] == [tuple(int(x) for x in row) for row in shape_arr]
            assert all(isinstance(t, tuple) and all(type(dim) is int for dim in t) for t in tuples[key])

    # Exiting clears the lazy cache and returns None
    assert reader._shape_tuples_cache is None
    assert reader._shape_tuples is None


def test_non_context_manager_iter_lazy_shapes_and_edge_cases(tmp_path):
    # Empty dataset outside context manager
    empty_path = tmp_path / "empty_noctx.hdf5"
    with h5py.File(empty_path, "w"):
        pass

    empty_reader = SPNDataReader(empty_path)
    assert list(empty_reader) == []
    assert empty_reader._shape_tuples_cache is None

    # 0-element 2D arrays and 1D packed arrays (N, 1) outside and inside context manager
    edge_path = tmp_path / "edge_shapes.hdf5"
    edge_samples = [
        {"mat": np.zeros((0, 2), dtype=np.float32), "vec": np.array([1.0, 2.0], dtype=np.float64)},
        {"mat": np.ones((2, 2), dtype=np.float32), "vec": np.zeros((0,), dtype=np.float64)},
        {"mat": np.zeros((0, 2), dtype=np.float32), "vec": np.array([3.5], dtype=np.float64)},
    ]
    with h5py.File(edge_path, "w") as hf:
        write_packed_hdf5(hf, edge_samples)

    reader = SPNDataReader(edge_path, batch_size=2)
    got_noctx = list(reader)
    assert reader._shape_tuples_cache is None
    assert len(got_noctx) == len(edge_samples)
    for actual, expected in zip(got_noctx, edge_samples):
        _assert_samples_equal(actual, expected)

    with reader:
        assert reader._shapes["vec"].shape == (3, 1)
        assert reader._shape_tuples_cache is None
        got_ctx = list(reader)
        assert reader._shape_tuples_cache is None
        for i, expected in enumerate(edge_samples):
            _assert_samples_equal(got_ctx[i], expected)
            _assert_samples_equal(reader.get_sample(i), expected)
        assert reader._shape_tuples_cache is None
        assert reader._shape_tuples["vec"] == [(2,), (0,), (1,)]
        assert reader._shape_tuples["mat"] == [(0, 2), (2, 2), (0, 2)]


@pytest.mark.parametrize("batch_size", [1, 4, 15])
def test_keys_projection_packed_file(packed_hdf5_path, batch_size):
    path, _ = packed_hdf5_path
    full_expected = [_baseline_read_packed_sample(path, i) for i in range(15)]
    projected_keys = ("petri_net", "label")
    expected = [{k: s[k] for k in projected_keys} for s in full_expected]

    # Context manager: iteration, random access, and re-entry
    reader = SPNDataReader(path, batch_size=batch_size, keys=(k for k in ["petri_net", "label", "petri_net"]))
    assert reader.keys == ("petri_net", "label")
    with reader:
        assert len(reader) == 15
        assert set(reader._data_datasets.keys()) == {"petri_net"}
        assert set(reader._scalar_datasets.keys()) == {"label"}
        iter_samples = list(reader)
        assert len(iter_samples) == 15
        for i in range(15):
            _assert_samples_equal(iter_samples[i], expected[i])
            _assert_samples_equal(reader.get_sample(i), expected[i])

    # Re-entering must preserve keys projection
    with reader:
        assert len(reader) == 15
        _assert_samples_equal(reader.get_sample(0), expected[0])

    # Non-context-manager: iteration and random access
    reader_noctx = SPNDataReader(path, batch_size=batch_size, keys=projected_keys)
    assert len(reader_noctx) == 15
    iter_samples_noctx = list(reader_noctx)
    assert len(iter_samples_noctx) == 15
    for i in range(15):
        _assert_samples_equal(iter_samples_noctx[i], expected[i])
        _assert_samples_equal(reader_noctx.get_sample(i), expected[i])


def test_keys_projection_legacy_file(legacy_hdf5_path):
    path, full_expected = legacy_hdf5_path
    expected = [{"petri_net": s["petri_net"]} for s in full_expected]

    with SPNDataReader(path, keys=["petri_net", "missing_field"]) as reader:
        assert len(reader) == len(expected)
        iter_samples = list(reader)
        assert len(iter_samples) == len(expected)
        for i in range(len(expected)):
            _assert_samples_equal(iter_samples[i], expected[i])
            _assert_samples_equal(reader.get_sample(i), expected[i])

    reader_noctx = SPNDataReader(path, keys=["petri_net", "missing_field"])
    assert len(reader_noctx) == len(expected)
    iter_samples_noctx = list(reader_noctx)
    for i in range(len(expected)):
        _assert_samples_equal(iter_samples_noctx[i], expected[i])
        _assert_samples_equal(reader_noctx.get_sample(i), expected[i])


def test_keys_projection_edge_cases(tmp_path, packed_hdf5_path):
    packed_path, _ = packed_hdf5_path

    # Missing keys, empty keys, internal suffix names, and 0-d datasets on packed file
    with SPNDataReader(packed_path, keys=["does_not_exist", "petri_net_data", "scalar_meta_0d"]) as reader:
        assert len(reader) == 15
        assert list(reader) == [{} for _ in range(15)]
        assert reader.get_sample(0) == {}
        with pytest.raises(IndexError):
            reader.get_sample(15)

    reader_noctx_missing = SPNDataReader(packed_path, keys=["does_not_exist", "petri_net_data", "scalar_meta_0d"])
    assert len(reader_noctx_missing) == 15
    assert reader_noctx_missing.get_sample(0) == {}
    assert list(reader_noctx_missing) == [{} for _ in range(15)]

    with SPNDataReader(packed_path, keys=[]) as reader:
        assert len(reader) == 15
        assert list(reader) == [{} for _ in range(15)]
        assert reader.get_sample(3) == {}

    # Empty HDF5 file with keys
    empty_path = tmp_path / "empty_keys.hdf5"
    with h5py.File(empty_path, "w"):
        pass

    with SPNDataReader(empty_path, keys=["petri_net"]) as reader:
        assert len(reader) == 0
        assert list(reader) == []
        with pytest.raises(IndexError):
            reader.get_sample(0)

    # Scalar-only packed file with keys (existing and missing)
    scalar_path = tmp_path / "scalar_only_keys.hdf5"
    with h5py.File(scalar_path, "w") as hf:
        hf.create_dataset("a", data=np.arange(5, dtype=np.int64))
        hf.create_dataset("b", data=[f"s_{i}" for i in range(5)], dtype=h5py.string_dtype(encoding="utf-8"))

    with SPNDataReader(scalar_path, batch_size=2, keys=["b"]) as reader:
        assert len(reader) == 5
        assert list(reader) == [{"b": f"s_{i}"} for i in range(5)]
        assert reader.get_sample(2) == {"b": "s_2"}

    with SPNDataReader(scalar_path, batch_size=2, keys=["missing"]) as reader:
        assert len(reader) == 5
        assert list(reader) == [{} for _ in range(5)]


@pytest.mark.parametrize("bad_keys", ["petri_net", b"petri_net", 123, ["petri_net", 42], [None], [b"petri_net"]])
def test_invalid_keys_validation(packed_hdf5_path, bad_keys):
    path, _ = packed_hdf5_path
    with pytest.raises(TypeError):
        SPNDataReader(path, keys=bad_keys)


def test_keys_projection_zero_hdf5_reads_on_unused_columns(packed_hdf5_path, legacy_hdf5_path):
    packed_path, _ = packed_hdf5_path
    legacy_path, _ = legacy_hdf5_path

    orig_getitem = h5py.Dataset.__getitem__
    accessed = []

    def tracking_getitem(ds, args):
        accessed.append(ds.name)
        return orig_getitem(ds, args)

    # Packed file: __enter__, __iter__, and get_sample inside context manager
    with patch.object(h5py.Dataset, "__getitem__", tracking_getitem):
        with SPNDataReader(packed_path, batch_size=4, keys=["petri_net"]) as reader:
            assert len(reader) == 15
            iter_samples = list(reader)
            assert len(iter_samples) == 15
            assert all(set(s.keys()) == {"petri_net"} for s in iter_samples)
            s0 = reader.get_sample(0)
            assert set(s0.keys()) == {"petri_net"}

    assert accessed
    assert set(accessed) <= {"/petri_net_ptr", "/petri_net_shapes", "/petri_net_data"}

    # Packed file: non-context-manager __iter__ and get_sample
    accessed.clear()
    with patch.object(h5py.Dataset, "__getitem__", tracking_getitem):
        reader_noctx = SPNDataReader(packed_path, batch_size=4, keys=["petri_net"])
        assert len(list(reader_noctx)) == 15
        assert set(reader_noctx.get_sample(1).keys()) == {"petri_net"}

    assert accessed
    assert set(accessed) <= {"/petri_net_ptr", "/petri_net_shapes", "/petri_net_data"}

    # Legacy file: __enter__, __iter__, and get_sample
    accessed.clear()
    with patch.object(h5py.Dataset, "__getitem__", tracking_getitem):
        with SPNDataReader(legacy_path, keys=["petri_net"]) as reader:
            assert len(list(reader)) == 6
            assert set(reader.get_sample(0).keys()) == {"petri_net"}

    assert accessed
    assert all(name.endswith("/petri_net") for name in accessed)


def test_packed_hdf5_int32_and_legacy_int64_reachability_round_trip(tmp_path):
    """write_packed_hdf5 stores int32 reachability arrays with int64 ptrs, and SPNDataReader reads both int32 and legacy int64."""
    from spn_datasets.generator.SPN import filter_spn
    from spn_datasets.utils.FileWriter import write_packed_hdf5

    petri_net = np.array(
        [
            [1, 0, 0, 0, 0, 1, 2],
            [0, 1, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
        ],
        dtype=np.int32,
    )

    samples_int32 = []
    for seed in range(4):
        np.random.seed(seed)
        res, ok = filter_spn(petri_net, place_upper_bound=10, marks_lower_limit=2, marks_upper_limit=500)
        assert ok is True
        samples_int32.append(res)

    int32_path = tmp_path / "packed_int32.hdf5"
    with h5py.File(int32_path, "w") as hf:
        write_packed_hdf5(hf, samples_int32)

    with h5py.File(int32_path, "r") as hf:
        for key in ("arr_vlist", "arr_edge", "arr_tranidx"):
            assert hf[f"{key}_data"].dtype == np.int32
            assert hf[f"{key}_ptr"].dtype == np.int64

    with SPNDataReader(int32_path, batch_size=2) as reader:
        assert len(reader) == len(samples_int32)
        for idx, (loaded, expected) in enumerate(zip(reader, samples_int32)):
            for key in ("arr_vlist", "arr_edge", "arr_tranidx"):
                assert loaded[key].dtype == np.int32
                np.testing.assert_array_equal(loaded[key], expected[key])
            direct = reader.get_sample(idx)
            for key in ("arr_vlist", "arr_edge", "arr_tranidx"):
                assert direct[key].dtype == np.int32
                np.testing.assert_array_equal(direct[key], expected[key])

    # Legacy int64 packed archive remains readable with exact values
    samples_int64 = [
        {
            **s,
            "arr_vlist": s["arr_vlist"].astype(np.int64),
            "arr_edge": s["arr_edge"].astype(np.int64),
            "arr_tranidx": s["arr_tranidx"].astype(np.int64),
        }
        for s in samples_int32
    ]
    legacy_int64_path = tmp_path / "packed_legacy_int64.hdf5"
    with h5py.File(legacy_int64_path, "w") as hf:
        write_packed_hdf5(hf, samples_int64)

    with h5py.File(legacy_int64_path, "r") as hf:
        for key in ("arr_vlist", "arr_edge", "arr_tranidx"):
            assert hf[f"{key}_data"].dtype == np.int64
            assert hf[f"{key}_ptr"].dtype == np.int64

    with SPNDataReader(legacy_int64_path, batch_size=2) as reader:
        assert len(reader) == len(samples_int64)
        for idx, (loaded, expected) in enumerate(zip(reader, samples_int64)):
            for key in ("arr_vlist", "arr_edge", "arr_tranidx"):
                assert loaded[key].dtype == np.int64
                np.testing.assert_array_equal(loaded[key], expected[key])
            direct = reader.get_sample(idx)
            for key in ("arr_vlist", "arr_edge", "arr_tranidx"):
                assert direct[key].dtype == np.int64
                np.testing.assert_array_equal(direct[key], expected[key])

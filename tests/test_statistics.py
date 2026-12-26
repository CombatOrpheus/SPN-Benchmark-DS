from pathlib import Path
import subprocess
import tempfile
import sys
import h5py
import numpy as np
import json


def create_dummy_hdf5_dataset(filepath, num_samples=5):
    """Creates a small HDF5 dataset for testing."""
    config = {
        "number_of_samples_to_generate": num_samples,
        "minimum_number_of_places": 5,
        "maximum_number_of_places": 10,
    }
    with h5py.File(filepath, "w") as hf:
        hf.attrs["generation_config"] = json.dumps(config)
        dataset_group = hf.create_group("dataset_samples")
        for i in range(num_samples):
            sample_group = dataset_group.create_group(f"sample_{i:07d}")
            places = np.random.randint(5, 11)
            transitions = np.random.randint(4, 9)
            states = np.random.randint(10, 51)
            petri_net = np.zeros((places, 2 * transitions + 1))
            arr_vlist = np.zeros((states, places))
            sample_group.create_dataset("petri_net", data=petri_net)
            sample_group.create_dataset("arr_vlist", data=arr_vlist)


def test_statistics_script_runs_successfully():
    """
    Tests that the generate_statistics.py script runs without errors
    and produces an HTML report.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_file = tmpdir / "test_dataset.hdf5"
        output_file = tmpdir / "report.html"

        create_dummy_hdf5_dataset(input_file)
        assert input_file.exists()

        script_path = Path(__file__).parent.parent / "src" / "spn_datasets" / "utils" / "generate_statistics.py"

        result = subprocess.run(
            [sys.executable, str(script_path), "--input", str(input_file), "--output", str(output_file)],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, f"Script failed with error:\n{result.stderr}"
        assert output_file.exists(), "The HTML report file was not created."

        with open(output_file, "r") as f:
            content = f.read()
            assert len(content) > 0, "The HTML report is empty."
            assert "SPN Dataset Statistical Report" in content, "Report title is missing."
            assert (
                '<div class="table-responsive" tabindex="0" role="region" aria-label="Generation Configuration">'
                in content
            ), "Responsive table wrapper is missing."
            assert "config-table" in content, "config-table class is missing."
            assert "overflow-wrap: anywhere" in content, "overflow-wrap: anywhere CSS rule is missing."
            assert "word-break: break-word" in content, "word-break: break-word CSS rule is missing."
            assert "overflow-x: auto" in content, "overflow-x: auto CSS fallback is missing."
            assert "@media (max-width: 576px)" in content, "Mobile media query is missing."
            assert "table-layout: fixed" in content, "table-layout: fixed CSS rule is missing."


def test_main_calls_generate_plots_and_create_config_table_once(monkeypatch, tmp_path):
    """Verifies main() invokes generate_plots and create_config_table exactly once."""
    from spn_datasets.utils import generate_statistics as gen_stats

    input_file = tmp_path / "test_dataset.hdf5"
    output_file = tmp_path / "report.html"
    create_dummy_hdf5_dataset(input_file, num_samples=3)

    plot_calls = []
    table_calls = []
    report_calls = []

    def fake_generate_plots(stats_df):
        plot_calls.append(len(stats_df))
        return {"places_dist": "data:image/png;base64,abc"}

    def fake_create_config_table(config):
        table_calls.append(config)
        return "<table></table>"

    def fake_generate_html_report(plots, config_table_html, output_path):
        report_calls.append((plots, config_table_html, output_path))

    monkeypatch.setattr(gen_stats, "generate_plots", fake_generate_plots)
    monkeypatch.setattr(gen_stats, "create_config_table", fake_create_config_table)
    monkeypatch.setattr(gen_stats, "generate_html_report", fake_generate_html_report)
    monkeypatch.setattr(
        sys, "argv", ["generate_statistics.py", "--input", str(input_file), "--output", str(output_file)]
    )

    gen_stats.main()

    assert len(plot_calls) == 1
    assert plot_calls[0] == 3
    assert len(table_calls) == 1
    assert len(report_calls) == 1


def test_load_data_unpacked_reads_shape_without_slicing(monkeypatch, tmp_path):
    """Verifies load_data reads unpacked HDF5 .shape metadata without decompressing datasets."""
    from spn_datasets.utils import generate_statistics as gen_stats

    input_file = tmp_path / "unpacked.hdf5"
    expected = [
        (6, 4, 12),
        (8, 0, 5),  # 1D petri_net -> transitions should be 0
        (3, 0, 7),  # zero-width 2D petri_net -> transitions should be 0 (not negative)
    ]

    with h5py.File(input_file, "w") as hf:
        hf.attrs["generation_config"] = json.dumps({"mode": "unpacked"})
        group = hf.create_group("dataset_samples")

        s0 = group.create_group("sample_0000000")
        s0.create_dataset("petri_net", data=np.zeros((6, 2 * 4 + 1)), compression="gzip")
        s0.create_dataset("arr_vlist", data=np.zeros((12, 6)), compression="gzip")

        s1 = group.create_group("sample_0000001")
        s1.create_dataset("petri_net", data=np.zeros((8,)), compression="gzip")
        s1.create_dataset("arr_vlist", data=np.zeros((5, 8)), compression="gzip")

        s2 = group.create_group("sample_0000002")
        s2.create_dataset("petri_net", data=np.zeros((3, 0)), compression="gzip")
        s2.create_dataset("arr_vlist", data=np.zeros((7, 3)), compression="gzip")

    def forbid_dataset_slicing(self, *args, **kwargs):
        raise AssertionError("HDF5 dataset __getitem__ should not be called for unpacked shape reads")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", forbid_dataset_slicing)

    stats_df, config = gen_stats.load_data(input_file)

    assert config == {"mode": "unpacked"}
    assert list(stats_df.columns) == ["places", "transitions", "states"]
    assert list(zip(stats_df["places"], stats_df["transitions"], stats_df["states"])) == expected


def test_load_data_packed_hdf5(tmp_path):
    """Verifies load_data reads all rows from packed HDF5 datasets written by FileWriter."""
    from spn_datasets.utils import FileWriter as FW
    from spn_datasets.utils import generate_statistics as gen_stats

    input_file = tmp_path / "packed.hdf5"
    output_file = tmp_path / "packed_report.html"
    config_in = {"number_of_samples_to_generate": 4, "format": "packed"}

    samples = []
    expected = [(5, 3, 15), (7, 5, 22), (9, 4, 30), (6, 0, 10)]
    for places, transitions, states in expected:
        samples.append(
            {
                "petri_net": np.zeros((places, 2 * transitions + 1), dtype=np.float32),
                "arr_vlist": np.zeros((states, places), dtype=np.int32),
            }
        )

    with h5py.File(input_file, "w") as hf:
        hf.attrs["generation_config"] = json.dumps(config_in)
        FW.write_packed_hdf5(hf, samples)

    stats_df, config_out = gen_stats.load_data(input_file)

    assert config_out == config_in
    assert list(stats_df.columns) == ["places", "transitions", "states"]
    assert len(stats_df) == len(expected)
    assert list(zip(stats_df["places"], stats_df["transitions"], stats_df["states"])) == expected

    script_path = Path(__file__).parent.parent / "src" / "spn_datasets" / "utils" / "generate_statistics.py"
    result = subprocess.run(
        [sys.executable, str(script_path), "--input", str(input_file), "--output", str(output_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Script failed on packed HDF5:\n{result.stderr}"
    assert output_file.exists()


def test_load_data_packed_hdf5_edge_cases(tmp_path):
    """Verifies packed HDF5 edge cases: missing shapes, zero rows, mismatched counts, and 1D/zero-width shapes."""
    from spn_datasets.utils import generate_statistics as gen_stats

    # 1. Missing arr_vlist_shapes
    missing_file = tmp_path / "missing.hdf5"
    with h5py.File(missing_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.array([[5, 9]]))
    df, _ = gen_stats.load_data(missing_file)
    assert df.empty

    # 2. Zero rows
    empty_file = tmp_path / "empty.hdf5"
    with h5py.File(empty_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.empty((0, 2), dtype=np.int64))
        hf.create_dataset("arr_vlist_shapes", data=np.empty((0, 2), dtype=np.int64))
    df, _ = gen_stats.load_data(empty_file)
    assert df.empty

    # 3. Mismatched row counts
    mismatch_file = tmp_path / "mismatch.hdf5"
    with h5py.File(mismatch_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.array([[5, 9], [6, 11]]))
        hf.create_dataset("arr_vlist_shapes", data=np.array([[10, 5]]))
    df, _ = gen_stats.load_data(mismatch_file)
    assert df.empty

    # 4. Zero-width petri_net_shapes produces 0 transitions (not negative)
    zero_width_file = tmp_path / "zero_width.hdf5"
    with h5py.File(zero_width_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.array([[5, 0], [6, 1], [7, 7]], dtype=np.uint64))
        hf.create_dataset("arr_vlist_shapes", data=np.array([[10, 5], [12, 6], [14, 7]], dtype=np.uint64))
    df, _ = gen_stats.load_data(zero_width_file)
    assert list(zip(df["places"], df["transitions"], df["states"])) == [(5, 0, 10), (6, 0, 12), (7, 3, 14)]

    # 5. 1D petri_net_shapes produces 0 transitions
    one_d_file = tmp_path / "one_d.hdf5"
    with h5py.File(one_d_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.array([4, 5], dtype=np.int64))
        hf.create_dataset("arr_vlist_shapes", data=np.array([10, 20], dtype=np.int64))
    df, _ = gen_stats.load_data(one_d_file)
    assert list(zip(df["places"], df["transitions"], df["states"])) == [(4, 0, 10), (5, 0, 20)]


def test_create_config_table_responsive_wrapper_and_empty_fallback():
    """Verifies create_config_table wraps non-empty tables in an accessible container and preserves empty fallback."""
    from spn_datasets.utils import generate_statistics as gen_stats

    empty_html = gen_stats.create_config_table({})
    assert empty_html == "<p>No configuration data found.</p>"
    assert "table-responsive" not in empty_html
    assert 'role="region"' not in empty_html

    config_html = gen_stats.create_config_table({"number_of_samples_to_generate": 100, "minimum_number_of_places": 5})
    assert config_html.startswith(
        '<div class="table-responsive" tabindex="0" role="region" aria-label="Generation Configuration">'
    )
    assert config_html.endswith("</div>")
    assert "config-table" in config_html
    assert "number_of_samples_to_generate" in config_html

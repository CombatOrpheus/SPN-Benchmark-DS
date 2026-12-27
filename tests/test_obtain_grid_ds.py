import pytest
from pathlib import Path
import shutil
import toml
import h5py
import json
import numpy as np

# Make sure the script can find the root modules
import sys

sys.path.append(str(Path(__file__).parent.parent.absolute() / "src"))
sys.path.append(str(Path(__file__).parent.parent.absolute()))

import SPNGenerate
from spn_datasets.utils import obtain_grid_ds as ObtainGridDS
from spn_datasets.utils import DataUtil as DU
from spn_datasets.utils.HDF5Reader import SPNDataReader


class TestObtainGridDS:
    """Test suite for ObtainGridDS.py"""

    def setup_method(self):
        """Set up a temporary directory for test artifacts."""
        self.temp_dir = Path("tests/temp_test_data")
        self.raw_data_loc = self.temp_dir / "raw"
        self.grid_temp_loc = self.temp_dir / "temp_grid"
        self.output_loc = self.temp_dir / "grid"

        # Clean up previous runs
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

        # Create directories
        self.raw_data_loc.mkdir(parents=True, exist_ok=True)
        self.grid_temp_loc.mkdir(parents=True, exist_ok=True)
        self.output_loc.mkdir(parents=True, exist_ok=True)

        # Define default configurations for tests
        self.spn_config = {
            "output_data_location": self.raw_data_loc,
            "output_file": "raw_spn_data.jsonl",
            "output_format": "jsonl",
            "number_of_samples_to_generate": 10,
            "number_of_parallel_jobs": 1,
            "minimum_number_of_places": 5,
            "maximum_number_of_places": 10,
            "minimum_number_of_transitions": 3,
            "maximum_number_of_transitions": 8,
            "place_upper_bound": 10,
            "marks_lower_limit": 4,
            "marks_upper_limit": 20,
            "enable_pruning": True,
            "enable_token_addition": True,
            "enable_transformations": False,
        }

        self.grid_config = {
            "raw_data_location": str(self.raw_data_loc / "data_jsonl" / self.spn_config["output_file"]),
            "temporary_grid_location": str(self.grid_temp_loc),
            "output_grid_location": str(self.output_loc),
            "accumulation_data": False,
            "places_grid_boundaries": [7, 9],
            "markings_grid_boundaries": [8, 12, 16],
            "samples_per_grid": 1,
            "lambda_variations_per_sample": 2,
            "output_format": "hdf5",
            "output_file": "grid_dataset.hdf5",
        }

    def teardown_method(self):
        """Tear down the temporary directory."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_scaffolding_creation(self):
        """Tests that the setup and teardown methods work."""
        assert self.temp_dir.exists()
        assert self.raw_data_loc.exists()
        assert self.grid_temp_loc.exists()
        assert self.output_loc.exists()

    def test_full_pipeline_execution(self):
        """
        Tests the full data generation and grid partitioning pipeline end-to-end.
        This test is expected to fail until the bug is fixed.
        """
        # --- Step 1: Generate Raw Data using SPNGenerate ---
        SPNGenerate.run_generation_from_config(self.spn_config)

        # Verify that the raw data file was created
        raw_data_output_path = Path(self.grid_config["raw_data_location"])
        assert raw_data_output_path.exists(), "Raw data file was not generated."

        # --- Step 2: Run ObtainGridDS with the generated data ---
        # ObtainGridDS.py is designed to be run as a script, so we'll call its main functions.
        ObtainGridDS.partition_data_into_grid(
            self.grid_config["temporary_grid_location"],
            self.grid_config["accumulation_data"],
            str(raw_data_output_path),
            self.grid_config,
        )

        processed_data = ObtainGridDS.sample_and_transform_data(self.grid_config)
        ObtainGridDS.package_dataset(self.grid_config, processed_data)

        # --- Step 3: Verify the final output ---
        final_output_path = self.output_loc / self.grid_config["output_file"]
        assert final_output_path.exists(), "Final grid dataset was not created."

        # Check per-cell JSONL staging (no per-sample data*.json files)
        assert list(self.grid_temp_loc.rglob("data*.json")) == []
        jsonl_files = list(self.grid_temp_loc.rglob(ObtainGridDS.CELL_DATA_FILENAME))
        assert len(jsonl_files) > 0

        # Check content of HDF5 file (must be packed, not legacy dataset_samples)
        if self.grid_config["output_format"] == "hdf5":
            with h5py.File(final_output_path, "r") as f:
                assert "dataset_samples" not in f
                assert "generation_config" in f.attrs
                assert f.attrs["total_samples_written"] > 0
                expected_count = int(f.attrs["total_samples_written"])

            with SPNDataReader(final_output_path) as reader:
                assert len(reader) == expected_count
                sample = reader.get_sample(0)
                assert "petri_net" in sample

    def test_get_grid_index(self):
        """Tests the get_grid_index function with various values."""
        boundaries = [10, 20, 30]
        # Test values within each bin
        assert ObtainGridDS.get_grid_index(5, boundaries) == 1
        assert ObtainGridDS.get_grid_index(10, boundaries) == 2
        assert ObtainGridDS.get_grid_index(15, boundaries) == 2
        assert ObtainGridDS.get_grid_index(20, boundaries) == 3
        assert ObtainGridDS.get_grid_index(25, boundaries) == 3
        # Test value on the upper boundary
        assert ObtainGridDS.get_grid_index(30, boundaries) == 4
        # Test value exceeding the upper boundary
        assert ObtainGridDS.get_grid_index(35, boundaries) == 4
        # Test with empty boundaries
        assert ObtainGridDS.get_grid_index(100, []) == 1

    def test_initialize_grid(self):
        """Tests that the grid directories are initialized correctly."""
        config = {"places_grid_boundaries": [10, 20], "markings_grid_boundaries": [15]}
        ObtainGridDS._initialize_grid(self.grid_temp_loc, False, config)

        # Expect 3 place bins (p1, p2, p3) and 2 marking bins (m1, m2)
        for i in range(1, 4):
            for j in range(1, 3):
                assert (Path(self.grid_temp_loc) / f"p{i}" / f"m{j}").exists()

    def test_partition_data_into_grid_logic(self):
        """Tests the partitioning logic specifically."""
        # Create a dummy raw data file
        raw_data = {
            "sample1": {"petri_net": [0] * 5, "arr_vlist": [0] * 5},  # p=5, m=5  -> p1, m1
            "sample2": {"petri_net": [0] * 8, "arr_vlist": [0] * 10},  # p=8, m=10 -> p1, m1
            "sample3": {"petri_net": [0] * 12, "arr_vlist": [0] * 20},  # p=12, m=20-> p2, m2
            "sample4": {"petri_net": [0] * 25, "arr_vlist": [0] * 30},  # p=25, m=30-> p3, m2
        }
        raw_data_path = self.temp_dir / "dummy_raw.jsonl"

        # Create a mock JSONL file
        with open(raw_data_path, "w") as f:
            f.write(json.dumps({}) + "\n")  # header
            for sample in raw_data.values():
                f.write(json.dumps(sample) + "\n")

        grid_config = {
            "raw_data_location": str(raw_data_path),
            "temporary_grid_location": str(self.grid_temp_loc),
            "accumulation_data": False,
            "places_grid_boundaries": [10, 20],
            "markings_grid_boundaries": [15],
        }

        ObtainGridDS.partition_data_into_grid(
            grid_config["temporary_grid_location"],
            grid_config["accumulation_data"],
            grid_config["raw_data_location"],
            grid_config,
        )

        # Regression check: no per-sample data*.json files are written
        assert list(self.grid_temp_loc.rglob("data*.json")) == []

        # Check that at most one JSONL file was created per populated cell with expected line counts
        p1_m1_files = list((self.grid_temp_loc / "p1" / "m1").iterdir())
        assert [p.name for p in p1_m1_files] == [ObtainGridDS.CELL_DATA_FILENAME]
        assert len((self.grid_temp_loc / "p1" / "m1" / ObtainGridDS.CELL_DATA_FILENAME).read_text().splitlines()) == 2

        p2_m2_files = list((self.grid_temp_loc / "p2" / "m2").iterdir())
        assert [p.name for p in p2_m2_files] == [ObtainGridDS.CELL_DATA_FILENAME]
        assert len((self.grid_temp_loc / "p2" / "m2" / ObtainGridDS.CELL_DATA_FILENAME).read_text().splitlines()) == 1

        p3_m2_files = list((self.grid_temp_loc / "p3" / "m2").iterdir())
        assert [p.name for p in p3_m2_files] == [ObtainGridDS.CELL_DATA_FILENAME]
        assert len((self.grid_temp_loc / "p3" / "m2" / ObtainGridDS.CELL_DATA_FILENAME).read_text().splitlines()) == 1

        # Check an empty cell
        assert len(list((self.grid_temp_loc / "p1" / "m2").iterdir())) == 0

        # Check config.json counts
        saved_config = DU.load_json_file(self.grid_temp_loc / "config.json")
        assert saved_config["json_count"][0][0] == 2
        assert saved_config["json_count"][1][1] == 1
        assert saved_config["json_count"][2][1] == 1
        assert saved_config["json_count"][0][1] == 0

    def test_partition_accumulate_and_overwrite_modes(self):
        """Tests that accumulate_data=True appends records and accumulate_data=False overwrites cell files."""
        batch1_path = self.temp_dir / "batch1.jsonl"
        batch2_path = self.temp_dir / "batch2.jsonl"

        with open(batch1_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({}) + "\n")
            f.write(json.dumps({"petri_net": [0] * 5, "arr_vlist": [0] * 5, "id": 1}) + "\n")
            f.write(json.dumps({"petri_net": [0] * 12, "arr_vlist": [0] * 20, "id": 2}) + "\n")

        with open(batch2_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({}) + "\n")
            f.write(json.dumps({"petri_net": [0] * 6, "arr_vlist": [0] * 6, "id": 3}) + "\n")

        grid_config = {
            "places_grid_boundaries": [10, 20],
            "markings_grid_boundaries": [15],
        }

        # Initial fresh run
        ObtainGridDS.partition_data_into_grid(self.grid_temp_loc, False, str(batch1_path), grid_config)
        # Accumulate second batch
        ObtainGridDS.partition_data_into_grid(self.grid_temp_loc, True, str(batch2_path), grid_config)

        p1_m1_lines = (self.grid_temp_loc / "p1" / "m1" / ObtainGridDS.CELL_DATA_FILENAME).read_text().splitlines()
        assert [json.loads(line)["id"] for line in p1_m1_lines] == [1, 3]
        p2_m2_lines = (self.grid_temp_loc / "p2" / "m2" / ObtainGridDS.CELL_DATA_FILENAME).read_text().splitlines()
        assert [json.loads(line)["id"] for line in p2_m2_lines] == [2]

        accum_config = DU.load_json_file(self.grid_temp_loc / "config.json")
        assert accum_config["json_count"][0][0] == 2
        assert accum_config["json_count"][1][1] == 1

        # Fresh overwrite run with only batch2 should reset counts and remove stale cell files
        ObtainGridDS.partition_data_into_grid(self.grid_temp_loc, False, str(batch2_path), grid_config)
        p1_m1_lines = (self.grid_temp_loc / "p1" / "m1" / ObtainGridDS.CELL_DATA_FILENAME).read_text().splitlines()
        assert [json.loads(line)["id"] for line in p1_m1_lines] == [3]
        assert not (self.grid_temp_loc / "p2" / "m2" / ObtainGridDS.CELL_DATA_FILENAME).exists()

        fresh_config = DU.load_json_file(self.grid_temp_loc / "config.json")
        assert fresh_config["json_count"][0][0] == 1
        assert fresh_config["json_count"][1][1] == 0

    def test_sample_from_jsonl_file_filters_and_reservoir_samples(self):
        """Tests DataUtil.sample_from_jsonl_file with spn_mu filtering and reservoir sampling."""
        jsonl_path = self.temp_dir / "cell_samples.jsonl"
        records = [
            {"id": 0, "spn_mu": -100.1},  # excluded
            {"id": 1, "spn_mu": -100.0},  # included
            {"id": 2, "spn_mu": 0.0},  # included
            {"id": 3, "spn_mu": 100.0},  # included
            {"id": 4, "spn_mu": 100.1},  # excluded
            {"id": 5, "spn_mu": 42.5},  # included
        ]
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        np.random.seed(42)
        sampled = DU.sample_from_jsonl_file(2, jsonl_path)
        assert len(sampled) == 2
        assert all(-100 <= rec["spn_mu"] <= 100 for rec in sampled)
        assert len({rec["id"] for rec in sampled}) == 2

        # Requesting more than available valid records returns all valid records
        all_valid = DU.sample_from_jsonl_file(10, jsonl_path)
        assert {rec["id"] for rec in all_valid} == {1, 2, 3, 5}

        # Missing file or non-positive count returns empty list
        assert DU.sample_from_jsonl_file(5, self.temp_dir / "missing.jsonl") == []
        assert DU.sample_from_jsonl_file(0, jsonl_path) == []

    def test_package_dataset_formats(self):
        """Tests that both packed HDF5 and JSONL packaging formats work."""
        dummy_data = [{"sample": i, "arr": np.array([i, i + 1], dtype=np.int64)} for i in range(5)]

        # Test HDF5
        hdf5_config = self.grid_config.copy()
        hdf5_config["output_format"] = "hdf5"
        hdf5_config["output_file"] = "test.hdf5"
        ObtainGridDS.package_dataset(hdf5_config, dummy_data)
        hdf5_path = self.output_loc / "test.hdf5"
        assert hdf5_path.exists()
        with h5py.File(hdf5_path, "r") as f:
            assert "dataset_samples" not in f
            assert "generation_config" in f.attrs
            assert f.attrs["total_samples_written"] == 5

        with SPNDataReader(hdf5_path) as reader:
            assert len(reader) == 5
            for i, rec in enumerate(reader):
                assert rec["sample"] == i
                np.testing.assert_array_equal(rec["arr"], np.array([i, i + 1], dtype=np.int64))

        # Test JSONL
        jsonl_config = self.grid_config.copy()
        jsonl_config["output_format"] = "jsonl"
        jsonl_config["output_file"] = "test.jsonl"
        ObtainGridDS.package_dataset(jsonl_config, dummy_data)
        jsonl_path = self.output_loc / "test.jsonl"
        assert jsonl_path.exists()
        with open(jsonl_path, "r") as f:
            lines = f.readlines()
            # 1 header line + 5 data lines
            assert len(lines) == 6

    def test_partition_skips_write_to_jsonl_and_json_dumps(self, monkeypatch):
        """Regression test: partition_data_into_grid passes raw lines without calling write_to_jsonl or json.dumps."""
        raw_data_path = self.temp_dir / "passthrough_raw.jsonl"
        records = [
            {"petri_net": [[1, 0]] * 5, "arr_vlist": [[0, 1]] * 6, "spn_mu": 1.25, "id": 1},
            {"petri_net": [[1, 0]] * 12, "arr_vlist": [[0, 1]] * 20, "spn_mu": -3.5, "id": 2},
        ]
        with open(raw_data_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"header": True}) + "\n")
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        grid_config = {
            "places_grid_boundaries": [10, 20],
            "markings_grid_boundaries": [15],
        }

        def fail_write_to_jsonl(*args, **kwargs):
            raise AssertionError("FileWriter.write_to_jsonl should not be called during partitioning")

        def fail_json_dumps(*args, **kwargs):
            raise AssertionError("json.dumps should not be called during partitioning")

        monkeypatch.setattr(ObtainGridDS.FW, "write_to_jsonl", fail_write_to_jsonl)
        monkeypatch.setattr(ObtainGridDS.json, "dumps", fail_json_dumps)

        ObtainGridDS.partition_data_into_grid(self.grid_temp_loc, False, str(raw_data_path), grid_config)

        p1_m1_lines = (self.grid_temp_loc / "p1" / "m1" / ObtainGridDS.CELL_DATA_FILENAME).read_text().splitlines()
        p2_m2_lines = (self.grid_temp_loc / "p2" / "m2" / ObtainGridDS.CELL_DATA_FILENAME).read_text().splitlines()
        assert [json.loads(line) for line in p1_m1_lines] == [records[0]]
        assert [json.loads(line) for line in p2_m2_lines] == [records[1]]

        saved_config = DU.load_json_file(self.grid_temp_loc / "config.json")
        assert saved_config["json_count"][0][0] == 1
        assert saved_config["json_count"][1][1] == 1

    def test_sample_from_jsonl_file_defers_json_loads_and_matches_baseline(self, monkeypatch):
        """Regression test: sample_from_jsonl_file parses at most k surviving lines and matches eager baseline."""
        jsonl_path = self.temp_dir / "deferred_samples.jsonl"
        records = [
            {
                "id": i,
                "petri_net": [[1, 0], [0, 1]],
                "arr_vlist": [[i, i + 1]],
                "spn_mu": float((i % 250) - 125),  # mix of valid [-100, 100] and invalid values
            }
            for i in range(100)
        ]
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        k = 5
        # Compute exact eager baseline result under fixed seed
        np.random.seed(12345)
        expected_reservoir = []
        valid_count = 0
        for rec in records:
            if -100 <= rec["spn_mu"] <= 100:
                valid_count += 1
                if len(expected_reservoir) < k:
                    expected_reservoir.append(rec)
                else:
                    idx = np.random.randint(0, valid_count)
                    if idx < k:
                        expected_reservoir[idx] = rec

        real_loads = json.loads
        loads_calls = 0

        def counting_loads(*args, **kwargs):
            nonlocal loads_calls
            loads_calls += 1
            return real_loads(*args, **kwargs)

        monkeypatch.setattr(DU.json, "loads", counting_loads)

        np.random.seed(12345)
        sampled = DU.sample_from_jsonl_file(k, jsonl_path)

        assert sampled == expected_reservoir
        assert loads_calls <= k

    def test_sample_from_jsonl_file_edge_cases_and_fallback(self):
        """Tests scientific notation, non-numeric, missing spn_mu, NaN/Inf, and malformed JSON behavior."""
        # 1. Scientific notation and NaN/Infinity filtering
        sci_path = self.temp_dir / "sci_samples.jsonl"
        with open(sci_path, "w", encoding="utf-8") as f:
            f.write('{"id": 1, "spn_mu": 1.5e-2}\n')  # valid: 0.015
            f.write('{"id": 2, "spn_mu": -1.0E+2}\n')  # valid: -100.0
            f.write('{"id": 3, "spn_mu": 1.0001e2}\n')  # excluded: 100.01
            f.write('{"id": 4, "spn_mu": -2.5e2}\n')  # excluded: -250.0
            f.write('{"id": 5, "spn_mu": NaN}\n')  # excluded via fallback
            f.write('{"id": 6, "spn_mu": Infinity}\n')  # excluded via fallback
            f.write('{"id": 7, "note": "\\"spn_mu\\": 5.0,", "spn_mu": 150.0}\n')  # excluded: real spn_mu is 150

        sampled = DU.sample_from_jsonl_file(10, sci_path)
        assert [rec["id"] for rec in sampled] == [1, 2]

        # 2. Non-numeric spn_mu raises TypeError (same as baseline)
        non_numeric_path = self.temp_dir / "non_numeric.jsonl"
        non_numeric_path.write_text('{"id": 1, "spn_mu": "not_a_number"}\n', encoding="utf-8")
        with pytest.raises(TypeError):
            DU.sample_from_jsonl_file(5, non_numeric_path)

        # 3. Missing spn_mu raises KeyError (same as baseline)
        missing_key_path = self.temp_dir / "missing_key.jsonl"
        missing_key_path.write_text('{"id": 1, "other": 42}\n', encoding="utf-8")
        with pytest.raises(KeyError):
            DU.sample_from_jsonl_file(5, missing_key_path)

        # 4. Invalid JSON raises json.JSONDecodeError (same as baseline)
        invalid_json_path = self.temp_dir / "invalid.jsonl"
        invalid_json_path.write_text('{"id": 1, "spn_mu": }\n', encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            DU.sample_from_jsonl_file(5, invalid_json_path)

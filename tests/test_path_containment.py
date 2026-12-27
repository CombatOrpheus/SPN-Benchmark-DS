import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

# Ensure root-level scripts are importable when invoked directly
ROOT_DIR = Path(__file__).parent.parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import SPNGenerate
import interactive_generator
from spn_datasets.utils import DataUtil as DU
from spn_datasets.utils import ExcelTools
from spn_datasets.utils import obtain_grid_ds
from spn_datasets.utils import visual_data


class TestResolveContainedPath:
    def test_valid_plain_and_nested_filenames(self, tmp_path):
        base = tmp_path / "out"
        base.mkdir()

        resolved = DU.resolve_contained_path(base, "spn_dataset.jsonl")
        assert resolved == (base / "spn_dataset.jsonl").resolve()

        nested = DU.resolve_contained_path(base, "nested/subdir/report.xlsx")
        assert nested == (base / "nested" / "subdir" / "report.xlsx").resolve()

        # Double dots inside a filename (not a traversal segment) remain allowed
        dots_in_name = DU.resolve_contained_path(base, "spn..dataset.out")
        assert dots_in_name == (base / "spn..dataset.out").resolve()

        # Single segment mode accepts plain filenames
        single = DU.resolve_contained_path(base, "DS1", allow_subdirectories=False)
        assert single == (base / "DS1").resolve()

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "   ",
            None,
            ".",
            "./",
            "..",
            "../outside.jsonl",
            "../../../canary_outside.jsonl",
            "nested/../../outside.jsonl",
            "..\\outside.jsonl",
            "nested\\..\\..\\outside.jsonl",
            "/tmp/evil.jsonl",
            "\\evil.jsonl",
            "C:\\evil.jsonl",
            "C:evil.jsonl",
            "bad\x00name.jsonl",
        ],
    )
    def test_rejects_traversal_absolute_and_empty_paths(self, tmp_path, bad_path):
        base = tmp_path / "out"
        base.mkdir()
        with pytest.raises(ValueError):
            DU.resolve_contained_path(base, bad_path)

    @pytest.mark.parametrize("bad_segment", ["a/b", "a\\b", "./a", "a/.", "../a", "/abs", ".", "..", ""])
    def test_single_segment_mode_rejects_separators_and_traversal(self, tmp_path, bad_segment):
        base = tmp_path / "out"
        base.mkdir()
        with pytest.raises(ValueError):
            DU.resolve_contained_path(base, bad_segment, allow_subdirectories=False)

    def test_rejects_symlink_file_and_directory_escapes(self, tmp_path):
        base = tmp_path / "out"
        outside = tmp_path / "outside"
        base.mkdir()
        outside.mkdir()

        # Symlink file pointing outside base
        outside_file = outside / "secret.jsonl"
        link_file = base / "link.jsonl"
        os.symlink(outside_file, link_file)
        with pytest.raises(ValueError):
            DU.resolve_contained_path(base, "link.jsonl")

        # Symlink directory pointing outside base
        link_dir = base / "escape_dir"
        os.symlink(outside, link_dir)
        with pytest.raises(ValueError):
            DU.resolve_contained_path(base, "escape_dir/evil.jsonl")


class TestSPNGenerateContainment:
    def _base_config(self, out_dir, output_file, output_format="jsonl", compression="none", report=False):
        return {
            "output_data_location": str(out_dir),
            "output_file": output_file,
            "output_format": output_format,
            "jsonl_compression": compression,
            "enable_statistics_report": report,
            "number_of_samples_to_generate": 1,
            "number_of_parallel_jobs": 1,
            "minimum_number_of_places": 5,
            "maximum_number_of_places": 6,
            "minimum_number_of_transitions": 4,
            "maximum_number_of_transitions": 6,
            "place_upper_bound": 10,
            "marks_lower_limit": 4,
            "marks_upper_limit": 50,
            "enable_pruning": True,
            "enable_token_addition": True,
            "enable_transformations": False,
        }

    @pytest.mark.parametrize(
        "bad_output_file",
        [
            "../../../canary_outside.jsonl",
            "../escape.hdf5",
            "/tmp/evil_spn.jsonl",
            "",
        ],
    )
    def test_rejects_bad_output_file_before_generation(self, tmp_path, bad_output_file):
        out_base = tmp_path / "nested" / "out"
        cfg = self._base_config(out_base, bad_output_file)

        with patch("SPNGenerate.DatasetGenerator.generate_dataset") as mock_gen:
            with pytest.raises(ValueError):
                SPNGenerate.run_generation_from_config(cfg)
            mock_gen.assert_not_called()

        assert not (tmp_path / "canary_outside.jsonl").exists()
        assert not (out_base / "data_jsonl").exists()

    def test_rejects_symlink_escape_on_suffix_adjusted_and_report_paths(self, tmp_path):
        out_base = tmp_path / "out"
        data_jsonl = out_base / "data_jsonl"
        outside = tmp_path / "outside"
        data_jsonl.mkdir(parents=True)
        outside.mkdir()

        # Symlink at suffix-adjusted .jsonl.gz target
        os.symlink(outside / "escaped.jsonl.gz", data_jsonl / "dataset.jsonl.gz")
        cfg_gz = self._base_config(out_base, "dataset.jsonl", output_format="jsonl", compression="gzip")
        with patch("SPNGenerate.DatasetGenerator.generate_dataset") as mock_gen:
            with pytest.raises(ValueError):
                SPNGenerate.run_generation_from_config(cfg_gz)
            mock_gen.assert_not_called()

        # Symlink at .html report target
        os.symlink(outside / "escaped.html", data_jsonl / "report_ds.html")
        cfg_report = self._base_config(out_base, "report_ds.jsonl", output_format="jsonl", report=True)
        with patch("SPNGenerate.DatasetGenerator.generate_dataset") as mock_gen:
            with pytest.raises(ValueError):
                SPNGenerate.run_generation_from_config(cfg_report)
            mock_gen.assert_not_called()

    def test_allows_normal_jsonl_and_compressed_outputs(self, tmp_path):
        out_base = tmp_path / "out"
        fake_samples = [{"petri_net": np.array([[1, 0, 0]]), "spn_mu": 1.0}]

        for compression, expected_name in [
            ("none", "spn_dataset.jsonl"),
            ("gzip", "spn_dataset.jsonl.gz"),
            ("zstandard", "spn_dataset.jsonl.zst"),
            ("lz4", "spn_dataset.jsonl.lz4"),
        ]:
            cfg = self._base_config(out_base, "spn_dataset.out", output_format="jsonl", compression=compression)
            with patch("SPNGenerate.DatasetGenerator.generate_dataset", return_value=fake_samples):
                SPNGenerate.run_generation_from_config(cfg)
            assert (out_base / "data_jsonl" / expected_name).exists()


class TestObtainGridDSContainment:
    @pytest.mark.parametrize("bad_output_file", ["../escape.hdf5", "../../escape.jsonl", "/tmp/evil.hdf5", ""])
    def test_package_dataset_rejects_traversal_and_absolute(self, tmp_path, bad_output_file):
        save_dir = tmp_path / "grid_out"
        cfg = {
            "output_grid_location": str(save_dir),
            "output_format": "jsonl",
            "output_file": bad_output_file,
        }
        with pytest.raises(ValueError):
            obtain_grid_ds.package_dataset(cfg, [{"sample": 1}])
        assert not save_dir.exists()

    def test_package_dataset_rejects_symlink_escape(self, tmp_path):
        save_dir = tmp_path / "grid_out"
        outside = tmp_path / "outside"
        save_dir.mkdir()
        outside.mkdir()
        os.symlink(outside / "evil.jsonl", save_dir / "link.jsonl")

        cfg = {
            "output_grid_location": str(save_dir),
            "output_format": "jsonl",
            "output_file": "link.jsonl",
        }
        with pytest.raises(ValueError):
            obtain_grid_ds.package_dataset(cfg, [{"sample": 1}])
        assert not (outside / "evil.jsonl").exists()

    def test_package_dataset_allows_normal_filename(self, tmp_path):
        save_dir = tmp_path / "grid_out"
        cfg = {
            "output_grid_location": str(save_dir),
            "output_format": "jsonl",
            "output_file": "grid_dataset.jsonl",
        }
        obtain_grid_ds.package_dataset(cfg, [{"sample": 1}])
        assert (save_dir / "grid_dataset.jsonl").exists()


class TestInteractiveGeneratorContainment:
    def test_configure_grid_scenario_reprompts_on_traversal_separators_and_absolute(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "temp_configs").mkdir()

        spn_defaults = {
            "number_of_samples_to_generate": 10,
            "number_of_parallel_jobs": 1,
            "minimum_number_of_places": 5,
            "maximum_number_of_places": 10,
            "minimum_number_of_transitions": 4,
            "maximum_number_of_transitions": 8,
            "place_upper_bound": 10,
            "marks_lower_limit": 4,
            "marks_upper_limit": 50,
            "enable_pruning": True,
            "enable_token_addition": True,
            "enable_transformations": False,
            "maximum_transformations_per_sample": 1,
            "visualization_output_location": "Pics",
        }
        grid_defaults = {
            "samples_per_grid": 1,
            "lambda_variations_per_sample": 2,
            "accumulation_data": False,
            "output_file": "grid_dataset.hdf5",
        }

        # Mock get_spn_generate_config to skip SPN prompts and focus on configure_grid_scenario
        fake_spn_cfg = dict(spn_defaults)
        fake_spn_cfg["output_data_location"] = str(tmp_path / "data" / "raw")
        fake_spn_cfg["output_file"] = "spn_dataset.jsonl"
        fake_spn_cfg["output_format"] = "jsonl"
        monkeypatch.setattr(interactive_generator, "get_spn_generate_config", lambda *args, **kwargs: fake_spn_cfg)

        responses = iter(
            [
                "5",  # num_place_bins
                "10",  # num_marking_bins
                "1",  # samples_per_grid
                "2",  # lambda_variations_per_sample
                "n",  # accumulation_data
                "../evil.hdf5",  # rejected: traversal
                "/tmp/evil.hdf5",  # rejected: absolute
                "subdir/evil.hdf5",  # rejected: path separator
                "valid_grid.hdf5",  # accepted
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(responses))

        interactive_generator.configure_grid_scenario(
            spn_defaults, grid_defaults, str(tmp_path / "data"), "grid", "scenario_1"
        )

        saved_grid_cfg = DU.load_toml_file(tmp_path / "temp_configs" / "scenario_1" / "PartitionGrid.toml")
        assert saved_grid_cfg["output_file"] == "valid_grid.hdf5"
        assert saved_grid_cfg["output_format"] == "hdf5"

    def test_get_spn_generate_config_random_mode_reprompts_on_unsafe_filename(self, tmp_path, monkeypatch):
        spn_defaults = {
            "number_of_samples_to_generate": 10,
            "number_of_parallel_jobs": 1,
            "minimum_number_of_places": 5,
            "maximum_number_of_places": 10,
            "minimum_number_of_transitions": 4,
            "maximum_number_of_transitions": 8,
            "place_upper_bound": 10,
            "marks_lower_limit": 4,
            "marks_upper_limit": 50,
            "enable_pruning": True,
            "enable_token_addition": True,
            "enable_transformations": False,
            "maximum_transformations_per_sample": 1,
            "visualization_output_location": "Pics",
        }
        responses = iter(
            [
                "../../escape.jsonl",  # rejected
                "/tmp/escape.jsonl",  # rejected
                "sub/escape.jsonl",  # rejected
                "safe_spn.jsonl",  # accepted
                "jsonl",  # output_format
                "[10]",  # dataset_sizes
                "",  # parallel jobs
                "",  # min places
                "",  # max places
                "",  # min trans
                "",  # max trans
                "",  # place upper bound
                "",  # marks lower
                "",  # marks upper
                "",  # pruning
                "",  # token addition
                "",  # transformations
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(responses))

        cfg = interactive_generator.get_spn_generate_config(spn_defaults, str(tmp_path / "data"), "random")
        assert cfg["output_file"] == "safe_spn.jsonl"


class TestExcelToolContainment:
    @pytest.mark.parametrize("bad_book", ["../evil.xlsx", "../../evil", "/tmp/evil.xlsx", ""])
    def test_rejects_traversal_and_absolute(self, tmp_path, bad_book):
        base = tmp_path / "excel_out"
        with pytest.raises(ValueError):
            ExcelTools.ExcelTool(base, bad_book, "Sheet1")

    def test_rejects_symlink_escape_before_and_after_suffix_normalization(self, tmp_path):
        base = tmp_path / "excel_out"
        outside = tmp_path / "outside"
        base.mkdir()
        outside.mkdir()

        os.symlink(outside / "evil.xlsx", base / "report.xlsx")
        with pytest.raises(ValueError):
            ExcelTools.ExcelTool(base, "report.xlsx", "Sheet1")
        with pytest.raises(ValueError):
            ExcelTools.ExcelTool(base, "report", "Sheet1")

    def test_allows_normal_workbook_and_writes_inside_base(self, tmp_path):
        base = tmp_path / "excel_out"
        tool = ExcelTools.ExcelTool(base, "report", "Sheet1")
        tool.write_xls([["a", "b"], [1, 2]])
        assert (base / "report.xlsx").exists()


class TestVisualDataContainment:
    @pytest.mark.parametrize(
        "dataset_type,dataset_name",
        [
            ("../outside", "DS1"),
            ("RandData", "../../outside"),
            ("/tmp/abs", "DS1"),
            ("RandData", "/tmp/abs"),
            ("Rand/Nested", "DS1"),
            ("RandData", "DS1/Nested"),
            ("Rand\\Nested", "DS1"),
            ("", "DS1"),
            ("RandData", ""),
        ],
    )
    def test_rejects_traversal_separators_and_absolute(self, tmp_path, monkeypatch, dataset_type, dataset_name):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError):
            visual_data.visualize_dataset(dataset_type, dataset_name, num_parallel_jobs=1)
        assert not (tmp_path / "Pics").exists()

    def test_rejects_symlink_escape_in_pics_and_data(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        (tmp_path / "Pics" / "RandData").mkdir(parents=True)
        os.symlink(outside, tmp_path / "Pics" / "RandData" / "DS1")

        with pytest.raises(ValueError):
            visual_data.visualize_dataset("RandData", "DS1", num_parallel_jobs=1)
        assert not (outside / "train_pics").exists()

    def test_allows_normal_dataset_identifiers(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        # Missing train_data.json/test_data.json returns cleanly after creating Pics dirs inside Pics/
        visual_data.visualize_dataset("RandData", "DS1", num_parallel_jobs=1)
        assert (tmp_path / "Pics" / "RandData" / "DS1" / "train_pics").is_dir()
        assert (tmp_path / "Pics" / "RandData" / "DS1" / "test_pics").is_dir()

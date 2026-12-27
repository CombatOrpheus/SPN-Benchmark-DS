#!/usr/bin/env python
"""
This script processes raw data to generate a grid-based dataset for GNN training.
It partitions the data into a grid, samples from each grid cell, and then
packages the data for use with DGL.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import numpy as np
import h5py
from tqdm import tqdm
from spn_datasets.utils import DataUtil as DU
from spn_datasets.utils import FileWriter as FW
from spn_datasets.generator import DataTransformation as dts

CELL_DATA_FILENAME = "samples.jsonl"


def get_grid_index(value, grid_boundaries):
    """Finds the index of the grid cell for a given value.

    Args:
        value (int): The value to find the grid cell for.
        grid_boundaries (list): A list of boundaries for the grid cells.

    Returns:
        int: The index of the grid cell.
    """
    for i, boundary in enumerate(grid_boundaries):
        if value < boundary:
            return i + 1
    return len(grid_boundaries) + 1


def _initialize_grid(grid_dir, accumulate_data, config):
    """Initializes the grid structure and configuration."""
    grid_dir = Path(grid_dir)
    config_path = grid_dir / "config.json"
    if config_path.exists() and accumulate_data:
        grid_config = DU.load_json_file(config_path)
    else:
        # Use boundaries from the main config, with fallbacks to the old hardcoded values
        row_p = config.get("places_grid_boundaries", [5 + 2 * (i + 1) for i in range(5)])
        col_m = config.get("markings_grid_boundaries", [4 + 4 * (i + 1) for i in range(10)])
        grid_config = {
            "row_p": row_p,
            "col_m": col_m,
            "json_count": np.zeros((len(row_p) + 1, len(col_m) + 1), dtype=int).tolist(),
        }

    # The number of directories is one more than the number of boundaries
    for i in range(len(grid_config["row_p"]) + 1):
        for j in range(len(grid_config["col_m"]) + 1):
            cell_dir = grid_dir / f"p{i+1}" / f"m{j+1}"
            DU.create_directory(cell_dir)
            if not accumulate_data:
                cell_file = cell_dir / CELL_DATA_FILENAME
                if cell_file.exists():
                    cell_file.unlink()

    return grid_config


def partition_data_into_grid(grid_dir, accumulate_data, raw_data_path, config):
    """Partitions raw data into a grid structure using one JSONL file per populated cell.

    Args:
        grid_dir (str): The directory to store the grid data.
        accumulate_data (bool): Whether to accumulate data or start fresh.
        raw_data_path (str): The path to the raw data JSONL file.
        config (dict): The configuration dictionary.
    """
    grid_dir = Path(grid_dir)
    grid_config = _initialize_grid(grid_dir, accumulate_data, config)
    row_p = grid_config["row_p"]
    col_m = grid_config["col_m"]
    dir_counts = np.asarray(grid_config["json_count"])

    # Stream raw lines alongside parsed dicts to avoid re-serializing unchanged records
    all_data_generator = DU.load_jsonl_file_with_raw(raw_data_path)
    file_mode = "a" if accumulate_data else "w"
    cell_handles = {}

    with ExitStack() as stack:
        for raw_line, data in all_data_generator:
            p_idx = get_grid_index(len(data["petri_net"]), row_p)
            m_idx = get_grid_index(len(data["arr_vlist"]), col_m)
            dir_counts[p_idx - 1, m_idx - 1] += 1

            cell_key = (p_idx, m_idx)
            handle = cell_handles.get(cell_key)
            if handle is None:
                save_path = grid_dir / f"p{p_idx}" / f"m{m_idx}" / CELL_DATA_FILENAME
                handle = stack.enter_context(open(save_path, file_mode, encoding="utf-8"))
                cell_handles[cell_key] = handle
            handle.write(raw_line + "\n")

    grid_config["json_count"] = dir_counts.tolist()
    DU.save_data_to_json_file(grid_dir / "config.json", grid_config)


def sample_and_transform_data(config):
    """Samples data from the grid and applies transformations."""
    grid_data_loc = Path(config["temporary_grid_location"])
    all_data = []

    # Use the length of the boundaries to determine the grid size
    num_place_bins = len(config.get("places_grid_boundaries", [5 + 2 * (i + 1) for i in range(5)])) + 1
    num_marking_bins = len(config.get("markings_grid_boundaries", [4 + 4 * (i + 1) for i in range(10)])) + 1

    for i in range(num_place_bins):
        for j in range(num_marking_bins):
            cell_file = grid_data_loc / f"p{i+1}" / f"m{j+1}" / CELL_DATA_FILENAME
            sampled_list = DU.sample_from_jsonl_file(config["samples_per_grid"], cell_file)
            all_data.extend(sampled_list)

    transformed_data = []
    for data in all_data:
        new_data = dts.generate_lambda_variations(data, config["lambda_variations_per_sample"])
        transformed_data.extend(new_data)

    return transformed_data


def package_dataset(config, data):
    """Saves the processed data into the specified format (HDF5 or JSON-L)."""
    save_dir = Path(config["output_grid_location"])
    output_format = config.get("output_format", "hdf5")
    output_file = config.get("output_file", f"grid_dataset.{output_format}")
    output_path = DU.resolve_contained_path(save_dir, output_file)

    DU.create_directory(save_dir)

    if output_format == "hdf5":
        with h5py.File(output_path, "w") as hf:
            hf.attrs["generation_config"] = json.dumps(config, cls=FW.NumpyEncoder)
            print(f"Writing {len(data)} samples to HDF5 (packed)...")
            FW.write_packed_hdf5(hf, data)
            hf.attrs["total_samples_written"] = len(data)
        print(f"HDF5 file '{output_path}' created successfully.")

    elif output_format == "jsonl":
        with open(output_path, "w") as f:
            f.write(json.dumps(config, cls=FW.NumpyEncoder) + "\n")

            print(f"Writing {len(data)} samples to JSONL...")
            for sample in tqdm(data, desc="Writing to JSONL"):
                FW.write_to_jsonl(f, sample)
        print(f"JSONL file '{output_path}' created successfully.")


def main():
    """Main function to generate the grid dataset."""
    parser = argparse.ArgumentParser(
        description="Process raw data to generate a grid-based dataset for GNN training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/DataConfig/PartitionGrid.toml",
        help="Path to config TOML file.",
    )
    args = parser.parse_args()
    config = DU.load_toml_file(args.config)

    partition_data_into_grid(
        config["temporary_grid_location"],
        config["accumulation_data"],
        config["raw_data_location"],
        config,  # Pass the full config
    )

    processed_data = sample_and_transform_data(config)

    package_dataset(config, processed_data)


if __name__ == "__main__":
    main()

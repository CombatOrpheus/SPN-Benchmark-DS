#!/usr/bin/env python
"""
This script generates Stochastic Petri Net (SPN) datasets and saves them to HDF5.
"""

import argparse
import json
from pathlib import Path
import h5py
from tqdm import tqdm
import numpy as np

from spn_datasets.generator.dataset_generator import DatasetGenerator, validate_dimension_bounds
from spn_datasets.utils import DataUtil as DU
from spn_datasets.utils import FileWriter as FW
from spn_datasets.utils import generate_statistics as gen_stats
from spn_datasets.generator import PetriGenerate as PeGen
from spn_datasets.generator import DataTransformation as DT
from spn_datasets.generator import SPN


def generate_single_spn(config):
    """Generates a single SPN sample.

    Args:
        config (dict): Configuration dictionary for SPN generation.

    Returns:
        dict or None: A dictionary containing the SPN data, or None if generation fails.
    """
    generation_method = config.get("generation_method", "random")
    if generation_method not in ("random", "p_invariant", "modular_refinement"):
        raise ValueError(
            f"Unknown generation_method '{generation_method}'. "
            "Expected 'random', 'p_invariant', or 'modular_refinement'."
        )

    validate_dimension_bounds(config)

    max_attempts = 100
    for _ in range(max_attempts):
        place_num = np.random.randint(config["minimum_number_of_places"], config["maximum_number_of_places"] + 1)
        trans_num = np.random.randint(
            config["minimum_number_of_transitions"], config["maximum_number_of_transitions"] + 1
        )

        if generation_method == "p_invariant":
            petri_matrix = PeGen.generate_p_invariant_petri_net(
                place_num,
                trans_num,
                config.get("place_upper_bound", 10),
                config.get("marks_upper_limit", 0),
                config.get("marks_lower_limit", 0),
            )
        elif generation_method == "modular_refinement":
            petri_matrix = PeGen.generate_modular_petri_net(
                place_num,
                trans_num,
                marks_lower_limit=config.get("marks_lower_limit", 0),
                marks_upper_limit=config.get("marks_upper_limit", 0),
                place_upper_bound=config.get("place_upper_bound", 10),
            )
        else:
            petri_matrix = PeGen.generate_random_petri_net(place_num, trans_num)
            if config.get("enable_pruning"):
                petri_matrix = PeGen.prune_petri_net(petri_matrix)
            if config.get("enable_token_addition"):
                petri_matrix = PeGen.add_tokens_randomly(petri_matrix)

        results, success = SPN.filter_spn(
            petri_matrix,
            config["place_upper_bound"],
            config["marks_lower_limit"],
            config["marks_upper_limit"],
        )
        if success:
            return results
    return None


def augment_single_spn(sample, config):
    """Wrapper for data transformation to be used with joblib.

    Args:
        sample (dict): The original SPN sample.
        config (dict): Configuration for augmentation.

    Returns:
        list: A list of augmented samples.
    """
    if not sample or "petri_net" not in sample:
        return []

    petri_net = np.asarray(sample["petri_net"], dtype="long")
    augmented_data = DT.generate_petri_net_variations(petri_net, config)

    if not augmented_data:
        return []

    max_transforms = config.get("maximum_transformations_per_sample", len(augmented_data))
    if len(augmented_data) > max_transforms:
        indices = np.random.choice(len(augmented_data), max_transforms, replace=False)
        return [augmented_data[i] for i in indices]
    return augmented_data


def setup_arg_parser():
    """Sets up the argument parser with organized groups."""
    parser = argparse.ArgumentParser(
        description="Generate Stochastic Petri Net (SPN) datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        argument_default=argparse.SUPPRESS,
    )

    # General arguments
    general_group = parser.add_argument_group("General")
    general_group.add_argument(
        "--config", type=str, default="config/DataConfig/SPNGenerate.toml", help="Path to config TOML file."
    )
    general_group.add_argument("--output_data_location", type=str, help="Save directory.")
    general_group.add_argument("--output_file", type=str, help="Output filename.")
    general_group.add_argument("--output_format", type=str, choices=["hdf5", "jsonl"], help="Output file format.")
    general_group.add_argument(
        "--jsonl_compression",
        type=str,
        choices=["none", "gzip", "zstandard", "lz4"],
        default="none",
        help="Compression type to use for jsonl output.",
    )
    general_group.add_argument("--number_of_samples_to_generate", type=int, help="Number of samples.")
    general_group.add_argument("--number_of_parallel_jobs", type=int, help="Number of parallel jobs.")

    # SPN structure arguments
    spn_structure_group = parser.add_argument_group("SPN Structure")
    spn_structure_group.add_argument("--minimum_number_of_places", type=int, help="Min number of places.")
    spn_structure_group.add_argument("--maximum_number_of_places", type=int, help="Max number of places.")
    spn_structure_group.add_argument("--minimum_number_of_transitions", type=int, help="Min number of transitions.")
    spn_structure_group.add_argument("--maximum_number_of_transitions", type=int, help="Max number of transitions.")
    spn_structure_group.add_argument("--place_upper_bound", type=int, help="Upper bound for places.")
    spn_structure_group.add_argument("--marks_lower_limit", type=int, help="Lower limit for markings.")
    spn_structure_group.add_argument("--marks_upper_limit", type=int, help="Upper limit for markings.")

    # Generation process arguments
    generation_process_group = parser.add_argument_group("Generation Process")
    generation_process_group.add_argument(
        "--generation_method",
        type=str,
        choices=["random", "p_invariant", "modular_refinement"],
        help="Petri net generation method ('random', 'p_invariant', or 'modular_refinement').",
    )
    generation_process_group.add_argument("--enable_pruning", action="store_true", help="Enable pruning.")
    generation_process_group.add_argument("--enable_token_addition", action="store_true", help="Enable adding tokens.")

    # Transformation arguments
    transformation_group = parser.add_argument_group("Transformation")
    transformation_group.add_argument("--enable_transformations", action="store_true", help="Enable augmentation.")
    transformation_group.add_argument(
        "--maximum_transformations_per_sample", type=int, help="Max number of transformations."
    )

    # Reporting arguments
    reporting_group = parser.add_argument_group("Reporting")
    reporting_group.add_argument(
        "--enable_statistics_report", action="store_true", help="Enable statistical report generation."
    )

    return parser


def load_config(args):
    """Loads configuration from TOML and overrides with command-line arguments."""
    config_path = Path(args.config)
    config = DU.load_toml_file(config_path) if config_path.exists() else {}
    for key, value in vars(args).items():
        if value is not None:
            config[key] = value
    return config


def run_generation_from_config(config):
    """Runs the SPN generation process from a configuration dictionary."""
    output_format = config.get("output_format", "hdf5")
    output_dir = Path(config["output_data_location"]) / f"data_{output_format}"
    resolved_output_dir = output_dir.resolve()
    output_path = DU.resolve_contained_path(output_dir, config["output_file"])

    compression = config.get("jsonl_compression", "none")
    if output_format == "jsonl":
        rel_output = output_path.relative_to(resolved_output_dir)
        if compression == "gzip":
            output_path = DU.resolve_contained_path(output_dir, rel_output.with_suffix(".jsonl.gz"))
        elif compression == "zstandard":
            output_path = DU.resolve_contained_path(output_dir, rel_output.with_suffix(".jsonl.zst"))
        elif compression == "lz4":
            output_path = DU.resolve_contained_path(output_dir, rel_output.with_suffix(".jsonl.lz4"))
        elif output_path.suffix != ".jsonl":
            output_path = DU.resolve_contained_path(output_dir, rel_output.with_suffix(".jsonl"))

    report_output_path = None
    if config.get("enable_statistics_report"):
        rel_output = output_path.relative_to(resolved_output_dir)
        report_output_path = DU.resolve_contained_path(output_dir, rel_output.with_suffix(".html"))

    DU.create_directory(output_dir)

    generator = DatasetGenerator(config)
    all_samples = generator.generate_dataset()

    if not all_samples:
        print("No samples were generated. Skipping file writing and reporting.")
        return

    # Re-verify containment right before writing in case filesystem state changed during generation
    output_path = DU.resolve_contained_path(output_dir, output_path.relative_to(resolved_output_dir))

    if output_format == "hdf5":
        with h5py.File(output_path, "w") as hf:
            hf.attrs["generation_config"] = json.dumps(config, cls=FW.NumpyEncoder)
            print(f"Writing {len(all_samples)} samples to HDF5 (packed)...")
            FW.write_packed_hdf5(hf, all_samples)
            hf.attrs["total_samples_written"] = len(all_samples)
        print(f"HDF5 file '{output_path}' created successfully.")
    elif output_format == "jsonl":
        if compression == "gzip":
            import gzip

            with gzip.open(output_path, "wt", encoding="utf-8") as f:
                f.write(json.dumps(config, cls=FW.NumpyEncoder) + "\n")
                for sample in tqdm(all_samples, desc="Writing to JSONL (gzip)"):
                    FW.write_to_jsonl(f, sample)
        elif compression == "zstandard":
            import zstandard as zstd

            cctx = zstd.ZstdCompressor(level=3)
            with open(output_path, "wb") as f:
                with cctx.stream_writer(f) as compressor:
                    compressor.write((json.dumps(config, cls=FW.NumpyEncoder) + "\n").encode("utf-8"))
                    for sample in tqdm(all_samples, desc="Writing to JSONL (zstandard)"):
                        FW.write_to_jsonl(compressor, sample)
        elif compression == "lz4":
            import lz4.frame

            with lz4.frame.open(output_path, "wb") as f:
                f.write((json.dumps(config, cls=FW.NumpyEncoder) + "\n").encode("utf-8"))
                for sample in tqdm(all_samples, desc="Writing to JSONL (lz4)"):
                    FW.write_to_jsonl(f, sample)
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(config, cls=FW.NumpyEncoder) + "\n")
                for sample in tqdm(all_samples, desc="Writing to JSONL"):
                    FW.write_to_jsonl(f, sample)
        print(f"JSONL file '{output_path}' created successfully.")

    if config.get("enable_statistics_report"):
        print("Generating statistical report...")
        report_output_path = DU.resolve_contained_path(output_dir, report_output_path.relative_to(resolved_output_dir))
        try:
            stats_df, report_config = gen_stats.load_data(output_path)
            if not stats_df.empty:
                plots = gen_stats.generate_plots(stats_df)
                config_table_html = gen_stats.create_config_table(report_config)
                gen_stats.generate_html_report(plots, config_table_html, report_output_path)
                print(f"Successfully generated report at: {report_output_path}")
            else:
                print("No data loaded. Skipping report generation.")
        except Exception as e:
            print(f"Error generating statistical report for {output_path}: {e}")


def main():
    """Main function to generate the SPN dataset."""
    parser = setup_arg_parser()
    args = parser.parse_args()
    config = load_config(args)
    run_generation_from_config(config)


if __name__ == "__main__":
    main()

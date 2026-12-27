#!/usr/bin/env python
"""
This script augments an existing SPN dataset based on a configuration file.
It applies specified transformations to each sample in the input dataset
and saves the newly generated variations to an output file.
"""

import argparse
from pathlib import Path
import json
import h5py
from tqdm import tqdm
from joblib import Parallel, delayed

from spn_datasets.generator import DataTransformation as DT
from spn_datasets.utils import DataUtil as DU
from spn_datasets.utils import FileWriter as FW
from spn_datasets.utils.HDF5Reader import SPNDataReader


def setup_arg_parser():
    """Sets up the argument parser."""
    parser = argparse.ArgumentParser(
        description="Augment an SPN dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the input dataset file (HDF5 or JSONL).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to save the augmented dataset file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the augmentation TOML configuration file.",
    )
    return parser


def load_dataset(filepath, keys=None):
    """Loads a dataset from an HDF5 or JSONL file, optionally projecting to specific keys."""
    filepath = Path(filepath)
    file_ext = filepath.suffix
    samples = []
    print(f"Loading dataset from {filepath}...")
    if file_ext == ".hdf5":
        with SPNDataReader(filepath, keys=keys) as reader:
            for sample in tqdm(reader, total=len(reader), desc="Loading HDF5 samples"):
                samples.append(sample)
    elif file_ext == ".jsonl":
        if keys is not None:
            if isinstance(keys, (str, bytes)):
                raise TypeError("keys must be an iterable of column names (str), not str or bytes.")
            key_set = set(keys)
            for k in key_set:
                if not isinstance(k, str):
                    raise TypeError(f"All keys must be strings, got {type(k).__name__}.")
        else:
            key_set = None
        with open(filepath, "r") as f:
            next(f)  # Skip config line
            for line in tqdm(f, desc="Loading JSONL samples"):
                sample = json.loads(line)
                if key_set is not None:
                    sample = {k: v for k, v in sample.items() if k in key_set}
                samples.append(sample)
    else:
        raise ValueError(f"Unsupported file type: {file_ext}")
    print(f"Loaded {len(samples)} samples.")
    return samples


def save_dataset(filepath, samples, config):
    """Saves a dataset to an HDF5 or JSONL file."""
    filepath = Path(filepath)
    file_ext = filepath.suffix
    output_dir = filepath.parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    print(f"Saving {len(samples)} augmented samples to {filepath}...")
    if file_ext == ".hdf5":
        with h5py.File(filepath, "w") as hf:
            hf.attrs["augmentation_config"] = json.dumps(config, cls=FW.NumpyEncoder)
            FW.write_packed_hdf5(hf, samples)
            hf.attrs["total_samples_written"] = len(samples)
    elif file_ext == ".jsonl":
        with open(filepath, "w") as f:
            f.write(json.dumps(config, cls=FW.NumpyEncoder) + "\n")
            for sample in tqdm(samples, desc="Writing to JSONL"):
                FW.write_to_jsonl(f, sample)
    else:
        raise ValueError(f"Unsupported file type: {file_ext}")
    print("Save complete.")


def augment_sample(sample, config):
    """Wrapper function to apply augmentation to a single sample."""
    if "petri_net" not in sample:
        return []
    return DT.generate_petri_net_variations(sample["petri_net"], config)


def main():
    """Main function to augment the dataset."""
    parser = setup_arg_parser()
    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}")
        return
    config = DU.load_toml_file(config_path)
    print(f"Augmentation config loaded from {config_path}")

    # Load dataset
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found at {input_path}")
        return
    input_samples = load_dataset(input_path, keys=("petri_net",))

    if not input_samples:
        print("No samples found in the input dataset. Exiting.")
        return

    # Augment samples in parallel
    print("Starting data augmentation...")
    parallel_jobs = config.get("number_of_parallel_jobs", 1)
    if parallel_jobs == 1:
        # Bolt Optimization: Avoid Joblib overhead for sequential execution
        augmented_lists = [augment_sample(sample, config) for sample in tqdm(input_samples, desc="Augmenting samples")]
    else:
        worker_config = {**config, "number_of_parallel_jobs": 1}
        augmented_lists = Parallel(n_jobs=parallel_jobs)(
            delayed(augment_sample)(
                (
                    {"petri_net": sample["petri_net"]}
                    if isinstance(sample, dict) and "petri_net" in sample and len(sample) > 1
                    else sample
                ),
                worker_config,
            )
            for sample in tqdm(input_samples, desc="Augmenting samples")
        )

    # Flatten the list of lists
    all_augmented_samples = [item for sublist in augmented_lists for item in sublist]
    print(f"Generated {len(all_augmented_samples)} new augmented samples.")

    # Save the new dataset
    save_dataset(args.output, all_augmented_samples, config)


if __name__ == "__main__":
    main()

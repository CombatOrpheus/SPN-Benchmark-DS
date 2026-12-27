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
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed, effective_n_jobs

from spn_datasets.generator import DataTransformation as DT
from spn_datasets.utils import DataUtil as DU
from spn_datasets.utils import FileWriter as FW
from spn_datasets.utils.HDF5Reader import SPNDataReader
from spn_datasets.utils.parallel_ipc import (
    DEFAULT_MIN_PARALLEL_AUGMENT_SAMPLES,
    _compute_chunk_sizes,
    _pack_samples,
    _seed_worker_rng,
    _unpack_samples,
)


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


def _augment_chunk(packed_chunk, config, seed=None):
    """Augments a packed chunk of SPN samples and packs the outputs for IPC transfer."""
    _seed_worker_rng(seed)
    samples = _unpack_samples(packed_chunk)
    augmented = []
    for sample in samples:
        augmented.extend(augment_sample(sample, config))
    return _pack_samples(augmented)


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
    effective_jobs = effective_n_jobs(parallel_jobs)
    min_parallel_augment_samples = config.get("min_parallel_augment_samples", DEFAULT_MIN_PARALLEL_AUGMENT_SAMPLES)
    if min_parallel_augment_samples is None:
        min_parallel_augment_samples = DEFAULT_MIN_PARALLEL_AUGMENT_SAMPLES
    parallel_batch_size = config.get("parallel_batch_size")

    if effective_jobs <= 1 or len(input_samples) < min_parallel_augment_samples:
        # Bolt Optimization: Avoid Joblib overhead for sequential execution or workloads below threshold
        all_augmented_samples = []
        for sample in tqdm(input_samples, desc="Augmenting samples"):
            all_augmented_samples.extend(augment_sample(sample, config))
    else:
        augmentation_inputs = [
            (
                {"petri_net": sample["petri_net"]}
                if isinstance(sample, dict) and "petri_net" in sample and len(sample) > 1
                else sample
            )
            for sample in input_samples
        ]
        chunk_sizes = _compute_chunk_sizes(len(augmentation_inputs), effective_jobs, parallel_batch_size)
        seed_seq = np.random.SeedSequence(config.get("random_seed"))
        child_seeds = [int(s.generate_state(1, dtype=np.uint32)[0]) for s in seed_seq.spawn(len(chunk_sizes))]
        worker_config = {**config, "number_of_parallel_jobs": 1}

        packed_input_chunks = []
        offset = 0
        for size in chunk_sizes:
            packed_input_chunks.append(_pack_samples(augmentation_inputs[offset : offset + size]))
            offset += size

        all_augmented_samples = []
        with Parallel(n_jobs=parallel_jobs, backend="loky", return_as="generator") as parallel:
            packed_outputs = parallel(
                delayed(_augment_chunk)(packed_chunk, worker_config, seed)
                for packed_chunk, seed in zip(packed_input_chunks, child_seeds)
            )
            for packed in tqdm(packed_outputs, total=len(packed_input_chunks), desc="Augmenting batches"):
                all_augmented_samples.extend(_unpack_samples(packed))

    print(f"Generated {len(all_augmented_samples)} new augmented samples.")

    # Save the new dataset
    save_dataset(args.output, all_augmented_samples, config)


if __name__ == "__main__":
    main()

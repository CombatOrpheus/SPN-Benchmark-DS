#!/usr/bin/env python
"""
This script generates visualizations for a given dataset.
It creates visual representations of the Petri nets and their corresponding
Stochastic Petri Nets (SPNs) for both the training and testing sets.
"""

from pathlib import Path
from spn_datasets.visualization import Visual
from spn_datasets.utils import DataUtil as DU


def visualize_dataset(dataset_type, dataset_name, num_parallel_jobs=-1):
    """Generates and saves visualizations for a dataset.

    Args:
        dataset_type (str): The type of the dataset (e.g., "RandData", "GridData").
        dataset_name (str): The name of the dataset (e.g., "DS1").
        num_parallel_jobs (int, optional): The number of parallel jobs to use
            for visualization. Defaults to -1 (using all available cores).
    """
    data_root = Path("Data")
    pics_root = Path("Pics")

    data_type_dir = DU.resolve_contained_path(data_root, dataset_type, allow_subdirectories=False)
    data_dataset_dir = DU.resolve_contained_path(data_type_dir, dataset_name, allow_subdirectories=False)
    data_dir = DU.resolve_contained_path(data_dataset_dir, "ori_data", allow_subdirectories=False)

    pics_type_dir = DU.resolve_contained_path(pics_root, dataset_type, allow_subdirectories=False)
    pictures_dir = DU.resolve_contained_path(pics_type_dir, dataset_name, allow_subdirectories=False)

    train_pics_dir = DU.resolve_contained_path(pictures_dir, "train_pics", allow_subdirectories=False)
    test_pics_dir = DU.resolve_contained_path(pictures_dir, "test_pics", allow_subdirectories=False)

    DU.create_directory(pictures_dir)
    DU.create_directory(train_pics_dir)
    DU.create_directory(test_pics_dir)

    train_data_path = data_dir / "train_data.json"
    test_data_path = data_dir / "test_data.json"

    if not train_data_path.exists() or not test_data_path.exists():
        print(f"Data not found for {dataset_type}/{dataset_name}. Skipping visualization.")
        return

    train_data = DU.load_json_file(train_data_path)
    test_data = DU.load_json_file(test_data_path)

    print(f"Visualizing training data for {dataset_name}...")
    Visual.visualize_dataset(train_data, train_pics_dir, num_parallel_jobs)

    print(f"Visualizing testing data for {dataset_name}...")
    Visual.visualize_dataset(test_data, test_pics_dir, num_parallel_jobs)

    print("Visualization complete.")


def main():
    """Main function to run the visualization script."""
    dataset_type = "RandData"
    dataset_name = "DS1"
    num_parallel_jobs = -1  # Use all available CPU cores

    visualize_dataset(dataset_type, dataset_name, num_parallel_jobs)


if __name__ == "__main__":
    main()

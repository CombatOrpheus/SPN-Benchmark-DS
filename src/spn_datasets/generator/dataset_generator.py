"""
This module provides the DatasetGenerator class for generating SPN datasets.
"""

from typing import Dict, List, Optional, Any
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm, trange

from spn_datasets.generator import DataTransformation as DT
from spn_datasets.generator import PetriGenerate as PeGen
from spn_datasets.generator import SPN


def validate_dimension_bounds(config: Dict[str, Any]) -> None:
    """Validates place and transition dimension bounds in a generation configuration.

    Args:
        config: A dictionary containing generation parameters.

    Raises:
        ValueError: If minimum place/transition counts are < 1 or maximum < minimum.
    """
    min_places = config["minimum_number_of_places"]
    max_places = config["maximum_number_of_places"]
    min_transitions = config["minimum_number_of_transitions"]
    max_transitions = config["maximum_number_of_transitions"]

    if min_places < 1:
        raise ValueError(f"minimum_number_of_places must be at least 1, got {min_places}.")
    if min_transitions < 1:
        raise ValueError(f"minimum_number_of_transitions must be at least 1, got {min_transitions}.")
    if max_places < min_places:
        raise ValueError(f"maximum_number_of_places ({max_places}) must be >= minimum_number_of_places ({min_places}).")
    if max_transitions < min_transitions:
        raise ValueError(
            f"maximum_number_of_transitions ({max_transitions}) must be >= minimum_number_of_transitions ({min_transitions})."
        )


class DatasetGenerator:
    """Generates and augments Stochastic Petri Net (SPN) datasets."""

    def __init__(self, config: Dict[str, Any]):
        """Initializes the generator with a configuration.

        Args:
            config: A dictionary containing generation parameters.
        """
        self.config = config

    def generate_single_spn(self) -> Optional[Dict[str, Any]]:
        """Generates a single valid SPN sample.

        Returns:
            A dictionary containing the SPN data, or None if generation fails.
        """
        generation_method = self.config.get("generation_method", "random")
        if generation_method not in ("random", "p_invariant", "modular_refinement"):
            raise ValueError(
                f"Unknown generation_method '{generation_method}'. "
                "Expected 'random', 'p_invariant', or 'modular_refinement'."
            )

        validate_dimension_bounds(self.config)

        max_attempts = 100
        for _ in range(max_attempts):
            place_num = np.random.randint(
                self.config["minimum_number_of_places"],
                self.config["maximum_number_of_places"] + 1,
            )
            trans_num = np.random.randint(
                self.config["minimum_number_of_transitions"],
                self.config["maximum_number_of_transitions"] + 1,
            )

            if generation_method == "p_invariant":
                petri_matrix = PeGen.generate_p_invariant_petri_net(
                    place_num,
                    trans_num,
                    self.config.get("place_upper_bound", 10),
                    self.config.get("marks_upper_limit", 0),
                    self.config.get("marks_lower_limit", 0),
                )
            elif generation_method == "modular_refinement":
                petri_matrix = PeGen.generate_modular_petri_net(
                    place_num,
                    trans_num,
                    marks_lower_limit=self.config.get("marks_lower_limit", 0),
                    marks_upper_limit=self.config.get("marks_upper_limit", 0),
                    place_upper_bound=self.config.get("place_upper_bound", 10),
                )
            else:
                petri_matrix = PeGen.generate_random_petri_net(place_num, trans_num)

                if self.config.get("enable_pruning"):
                    petri_matrix = PeGen.prune_petri_net(petri_matrix)

                if self.config.get("enable_token_addition"):
                    petri_matrix = PeGen.add_tokens_randomly(petri_matrix)

            results, success = SPN.filter_spn(
                petri_matrix,
                self.config["place_upper_bound"],
                self.config["marks_lower_limit"],
                self.config["marks_upper_limit"],
            )
            if success:
                return results
        return None

    def augment_single_spn(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Augments a single SPN sample.

        Args:
            sample: The original SPN sample.

        Returns:
            A list of augmented samples.
        """
        if not sample or "petri_net" not in sample:
            return []

        petri_net = np.asarray(sample["petri_net"], dtype="long")

        # Correctly call generate_petri_net_variations with config
        augmented_data = DT.generate_petri_net_variations(petri_net, self.config)

        if not augmented_data:
            return []

        max_transforms = self.config.get("maximum_transformations_per_sample", len(augmented_data))
        if len(augmented_data) > max_transforms:
            indices = np.random.choice(len(augmented_data), max_transforms, replace=False)
            return [augmented_data[i] for i in indices]
        return augmented_data

    def generate_dataset(self) -> List[Dict[str, Any]]:
        """Generates the full dataset based on the configuration.

        Returns:
            A list of all generated (and optionally augmented) samples.
        """
        num_samples = self.config["number_of_samples_to_generate"]
        n_jobs = self.config["number_of_parallel_jobs"]

        print(f"Generating {num_samples} initial SPN samples...")
        if n_jobs == 1:
            # Bolt Optimization: Avoid Joblib overhead for sequential execution
            initial_samples = [self.generate_single_spn() for _ in trange(num_samples)]
        else:
            initial_samples = Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(self.generate_single_spn)() for _ in trange(num_samples)
            )
        valid_samples = [s for s in initial_samples if s is not None]
        del initial_samples
        print(f"Generated {len(valid_samples)} valid initial samples.")

        all_samples = []
        if self.config.get("enable_transformations"):
            print("Augmenting samples...")
            augmentation_inputs = [
                {"petri_net": sample["petri_net"]} if isinstance(sample, dict) and "petri_net" in sample else sample
                for sample in valid_samples
            ]
            del valid_samples
            if n_jobs == 1:
                augmented_lists = [
                    self.augment_single_spn(sample) for sample in tqdm(augmentation_inputs, desc="Augmenting")
                ]
            else:
                worker_config = {**self.config, "number_of_parallel_jobs": 1}
                worker_generator = type(self)(worker_config)
                augmented_lists = Parallel(n_jobs=n_jobs, backend="loky")(
                    delayed(worker_generator.augment_single_spn)(sample)
                    for sample in tqdm(augmentation_inputs, desc="Augmenting")
                )
            for sample_list in augmented_lists:
                all_samples.extend(sample_list)
        else:
            all_samples = valid_samples

        return all_samples

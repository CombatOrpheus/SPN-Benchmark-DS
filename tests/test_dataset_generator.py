import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from spn_datasets.generator.dataset_generator import DatasetGenerator


class TestDatasetGenerator(unittest.TestCase):
    def setUp(self):
        self.config = {
            "minimum_number_of_places": 5,
            "maximum_number_of_places": 10,
            "minimum_number_of_transitions": 5,
            "maximum_number_of_transitions": 10,
            "place_upper_bound": 10,
            "marks_lower_limit": 4,
            "marks_upper_limit": 500,
            "number_of_samples_to_generate": 2,
            "number_of_parallel_jobs": 1,
            "enable_pruning": True,
            "enable_token_addition": True,
            "enable_transformations": True,
            "maximum_transformations_per_sample": 2,
        }
        self.generator = DatasetGenerator(self.config)

    @patch("spn_datasets.generator.dataset_generator.PeGen")
    @patch("spn_datasets.generator.dataset_generator.SPN")
    def test_generate_single_spn(self, mock_spn, mock_pegen):
        # Setup mocks
        mock_pegen.generate_random_petri_net.return_value = np.zeros((5, 11))
        mock_pegen.prune_petri_net.return_value = np.zeros((5, 11))
        mock_pegen.add_tokens_randomly.return_value = np.zeros((5, 11))

        # Mock successful generation
        mock_spn.filter_spn.return_value = ({"petri_net": [[0]]}, True)

        result = self.generator.generate_single_spn()
        self.assertIsNotNone(result)
        self.assertEqual(result, {"petri_net": [[0]]})

        # Mock failure
        mock_spn.filter_spn.return_value = ({}, False)
        result = self.generator.generate_single_spn()
        self.assertIsNone(result)

    @patch("spn_datasets.generator.dataset_generator.DT")
    def test_augment_single_spn(self, mock_dt):
        sample = {"petri_net": np.zeros((5, 11))}

        # Mock transformations
        mock_dt.generate_petri_net_variations.return_value = [
            {"petri_net": "var1"},
            {"petri_net": "var2"},
            {"petri_net": "var3"},
        ]

        # Test with limit
        self.config["maximum_transformations_per_sample"] = 2
        results = self.generator.augment_single_spn(sample)
        self.assertEqual(len(results), 2)

        # Test without limit (or larger limit)
        self.config["maximum_transformations_per_sample"] = 5
        results = self.generator.augment_single_spn(sample)
        self.assertEqual(len(results), 3)

        # Test empty
        mock_dt.generate_petri_net_variations.return_value = []
        results = self.generator.augment_single_spn(sample)
        self.assertEqual(len(results), 0)

    @patch("spn_datasets.generator.dataset_generator.DatasetGenerator.generate_single_spn")
    @patch("spn_datasets.generator.dataset_generator.DatasetGenerator.augment_single_spn")
    def test_generate_dataset(self, mock_augment, mock_generate):
        # We test with parallel_jobs=1 which goes through the new conditional code path
        mock_generate.side_effect = [{"sample": 1}, {"sample": 2}]
        mock_augment.side_effect = [[{"aug": 1}], [{"aug": 2}]]

        samples = self.generator.generate_dataset()
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples, [{"aug": 1}, {"aug": 2}])

        # Test without transformations
        self.generator.config["enable_transformations"] = False
        mock_generate.side_effect = [{"sample": 1}, {"sample": 2}]
        samples = self.generator.generate_dataset()
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples, [{"sample": 1}, {"sample": 2}])

    @patch("spn_datasets.generator.dataset_generator.PeGen")
    @patch("spn_datasets.generator.dataset_generator.SPN")
    def test_generate_single_spn_p_invariant_dispatch(self, mock_spn, mock_pegen):
        """Test that generation_method='p_invariant' dispatches to generate_p_invariant_petri_net without pruning."""
        cfg = dict(self.config)
        cfg["generation_method"] = "p_invariant"
        gen = DatasetGenerator(cfg)

        mock_pegen.generate_p_invariant_petri_net.return_value = np.zeros((5, 11), dtype=np.int32)
        mock_spn.filter_spn.return_value = ({"petri_net": [[0]]}, True)

        result = gen.generate_single_spn()
        self.assertIsNotNone(result)
        mock_pegen.generate_p_invariant_petri_net.assert_called_once()
        mock_pegen.generate_random_petri_net.assert_not_called()
        mock_pegen.prune_petri_net.assert_not_called()
        mock_pegen.add_tokens_randomly.assert_not_called()

    def test_generate_single_spn_invalid_method(self):
        """Test that an invalid generation_method raises ValueError."""
        cfg = dict(self.config)
        cfg["generation_method"] = "invalid_method"
        gen = DatasetGenerator(cfg)
        with self.assertRaises(ValueError):
            gen.generate_single_spn()

    def test_generate_dataset_p_invariant_zero_unbounded_rejections(self):
        """Test that DatasetGenerator with p_invariant produces 0 unbounded rejections in ArrivableGraph."""
        from spn_datasets.generator import ArrivableGraph as ArrGra

        cfg = {
            "minimum_number_of_places": 5,
            "maximum_number_of_places": 15,
            "minimum_number_of_transitions": 4,
            "maximum_number_of_transitions": 12,
            "place_upper_bound": 10,
            "marks_lower_limit": 4,
            "marks_upper_limit": 50,
            "number_of_samples_to_generate": 30,
            "number_of_parallel_jobs": 1,
            "generation_method": "p_invariant",
            "enable_pruning": True,
            "enable_token_addition": True,
            "enable_transformations": False,
        }
        gen = DatasetGenerator(cfg)

        unbounded_count = 0
        total_calls = 0
        orig_rg = ArrGra.generate_reachability_graph

        def wrapped_rg(*args, **kwargs):
            nonlocal unbounded_count, total_calls
            res = orig_rg(*args, **kwargs)
            total_calls += 1
            if not res[4]:
                unbounded_count += 1
            return res

        with patch.object(ArrGra, "generate_reachability_graph", side_effect=wrapped_rg):
            samples = gen.generate_dataset()

        self.assertEqual(len(samples), 30)
        self.assertGreater(total_calls, 0)
        self.assertEqual(unbounded_count, 0)
        for sample in samples:
            self.assertGreaterEqual(len(sample["arr_vlist"]), cfg["marks_lower_limit"])
            self.assertLessEqual(len(sample["arr_vlist"]), cfg["marks_upper_limit"])
            self.assertLessEqual(sample["max_tokens"], cfg["place_upper_bound"])
            self.assertIn("is_deadlock_free", sample)
            self.assertIn("is_reversible", sample)
            self.assertIn("is_safe", sample)

    def test_spn_generate_cli_and_single_spn_p_invariant(self):
        """Test SPNGenerate.py CLI argument parsing and generate_single_spn with p_invariant."""
        import SPNGenerate

        parser = SPNGenerate.setup_arg_parser()
        args = parser.parse_args(["--generation_method", "p_invariant"])
        self.assertEqual(args.generation_method, "p_invariant")

        args_rand = parser.parse_args(["--generation_method", "random"])
        self.assertEqual(args_rand.generation_method, "random")

        cfg = {
            "minimum_number_of_places": 5,
            "maximum_number_of_places": 10,
            "minimum_number_of_transitions": 4,
            "maximum_number_of_transitions": 10,
            "place_upper_bound": 10,
            "marks_lower_limit": 4,
            "marks_upper_limit": 50,
            "generation_method": "p_invariant",
            "enable_pruning": True,
            "enable_token_addition": True,
        }
        sample = SPNGenerate.generate_single_spn(cfg)
        self.assertIsNotNone(sample)
        self.assertIn("petri_net", sample)
        self.assertLessEqual(sample["max_tokens"], cfg["place_upper_bound"])

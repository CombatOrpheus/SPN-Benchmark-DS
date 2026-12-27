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

    @patch("spn_datasets.generator.dataset_generator.PeGen")
    @patch("spn_datasets.generator.dataset_generator.SPN")
    def test_generate_single_spn_modular_refinement_dispatch(self, mock_spn, mock_pegen):
        """Modular refinement dispatches to generate_modular_petri_net and skips random pruning/tokens."""
        cfg = dict(self.config)
        cfg["generation_method"] = "modular_refinement"
        gen = DatasetGenerator(cfg)

        mock_pegen.generate_modular_petri_net.return_value = np.zeros((5, 11), dtype=np.int32)
        mock_spn.filter_spn.return_value = ({"petri_net": [[0]]}, True)

        result = gen.generate_single_spn()
        self.assertEqual(result, {"petri_net": [[0]]})
        mock_pegen.generate_modular_petri_net.assert_called_once()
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

    def test_generate_single_spn_invalid_dimensions(self):
        """Non-positive or inverted dimension bounds must raise ValueError before sampling or calling Numba."""
        import SPNGenerate

        invalid_bounds = [
            (0, 0, 2, 2),
            (0, 2, 2, 2),
            (2, 2, 0, 0),
            (2, 2, 0, 2),
            (0, 0, 0, 0),
            (-1, 2, 2, 2),
            (-2, -1, 2, 2),
            (2, 2, -1, 2),
            (2, 2, -2, -1),
            (5, 3, 2, 4),
            (2, 4, 5, 3),
        ]

        for method in ("random", "p_invariant", "modular_refinement"):
            for min_p, max_p, min_t, max_t in invalid_bounds:
                cfg = dict(self.config)
                cfg["generation_method"] = method
                cfg["minimum_number_of_places"] = min_p
                cfg["maximum_number_of_places"] = max_p
                cfg["minimum_number_of_transitions"] = min_t
                cfg["maximum_number_of_transitions"] = max_t

                with self.subTest(method=method, bounds=(min_p, max_p, min_t, max_t)):
                    gen = DatasetGenerator(cfg)
                    with self.assertRaises(ValueError):
                        gen.generate_single_spn()
                    with self.assertRaises(ValueError):
                        SPNGenerate.generate_single_spn(cfg)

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

    def test_generate_single_spn_modular_refinement_end_to_end(self):
        """End-to-end DatasetGenerator with modular_refinement yields bounded, live, reversible SPNs."""
        np.random.seed(7)
        cfg = {
            "minimum_number_of_places": 5,
            "maximum_number_of_places": 12,
            "minimum_number_of_transitions": 4,
            "maximum_number_of_transitions": 10,
            "place_upper_bound": 10,
            "marks_lower_limit": 4,
            "marks_upper_limit": 50,
            "number_of_samples_to_generate": 15,
            "number_of_parallel_jobs": 1,
            "generation_method": "modular_refinement",
            "enable_pruning": True,
            "enable_token_addition": True,
            "enable_transformations": False,
        }
        gen = DatasetGenerator(cfg)
        samples = gen.generate_dataset()
        self.assertEqual(len(samples), 15)
        for sample in samples:
            mat = sample["petri_net"]
            num_places = mat.shape[0]
            num_transitions = (mat.shape[1] - 1) // 2
            self.assertGreaterEqual(num_places, cfg["minimum_number_of_places"])
            self.assertLessEqual(num_places, cfg["maximum_number_of_places"])
            self.assertGreaterEqual(num_transitions, cfg["minimum_number_of_transitions"])
            self.assertLessEqual(num_transitions, cfg["maximum_number_of_transitions"])
            self.assertTrue(sample["is_deadlock_free"])
            self.assertTrue(sample["is_reversible"])
            self.assertGreaterEqual(len(sample["arr_vlist"]), cfg["marks_lower_limit"])
            self.assertLessEqual(len(sample["arr_vlist"]), cfg["marks_upper_limit"])

    def test_spn_generate_cli_and_single_spn_modular(self):
        """SPNGenerate CLI parser and generate_single_spn support modular_refinement."""
        import SPNGenerate
        from spn_datasets.utils import DataUtil as DU

        toml_cfg = DU.load_toml_file("config/DataConfig/SPNGenerate.toml")
        self.assertEqual(toml_cfg.get("generation_method"), "modular_refinement")

        parser = SPNGenerate.setup_arg_parser()
        args = parser.parse_args(["--generation_method", "modular_refinement"])
        self.assertEqual(args.generation_method, "modular_refinement")

        np.random.seed(11)
        cfg = dict(toml_cfg)
        sample = SPNGenerate.generate_single_spn(cfg)
        self.assertIsNotNone(sample)
        self.assertTrue(sample["is_deadlock_free"])
        self.assertTrue(sample["is_reversible"])

    @patch("spn_datasets.generator.dataset_generator.PeGen")
    @patch("spn_datasets.generator.dataset_generator.SPN")
    def test_generate_single_spn_forwards_marking_limits(self, mock_spn, mock_pegen):
        """Verify DatasetGenerator.generate_single_spn forwards marks_lower_limit, marks_upper_limit, and place_upper_bound."""
        mock_spn.filter_spn.return_value = ({"petri_net": [[0]]}, True)

        cfg_pinv = dict(self.config)
        cfg_pinv["generation_method"] = "p_invariant"
        cfg_pinv["place_upper_bound"] = 25
        cfg_pinv["marks_lower_limit"] = 12
        cfg_pinv["marks_upper_limit"] = 150
        mock_pegen.generate_p_invariant_petri_net.return_value = np.zeros((5, 11), dtype=np.int32)
        gen_pinv = DatasetGenerator(cfg_pinv)
        self.assertIsNotNone(gen_pinv.generate_single_spn())
        args, _ = mock_pegen.generate_p_invariant_petri_net.call_args
        self.assertEqual(args[2], 25)
        self.assertEqual(args[3], 150)
        self.assertEqual(args[4], 12)

        cfg_mod = dict(cfg_pinv)
        cfg_mod["generation_method"] = "modular_refinement"
        mock_pegen.generate_modular_petri_net.return_value = np.zeros((5, 11), dtype=np.int32)
        gen_mod = DatasetGenerator(cfg_mod)
        self.assertIsNotNone(gen_mod.generate_single_spn())
        _, kwargs = mock_pegen.generate_modular_petri_net.call_args
        self.assertEqual(kwargs["marks_lower_limit"], 12)
        self.assertEqual(kwargs["marks_upper_limit"], 150)
        self.assertEqual(kwargs["place_upper_bound"], 25)

    def test_high_marking_floor_zero_dropped_samples(self):
        """Verify both structured methods drop 0 samples at marks_lower_limit=10 and 20."""
        import SPNGenerate

        for method in ("p_invariant", "modular_refinement"):
            for min_marks in (10, 20):
                np.random.seed(42)
                cfg = {
                    "minimum_number_of_places": 5,
                    "maximum_number_of_places": 15,
                    "minimum_number_of_transitions": 5,
                    "maximum_number_of_transitions": 15,
                    "place_upper_bound": 50,
                    "marks_lower_limit": min_marks,
                    "marks_upper_limit": 200,
                    "number_of_samples_to_generate": 30,
                    "number_of_parallel_jobs": 1,
                    "generation_method": method,
                    "enable_pruning": True,
                    "enable_token_addition": True,
                    "enable_transformations": False,
                }
                gen = DatasetGenerator(cfg)
                samples = [gen.generate_single_spn() for _ in range(30)]
                self.assertTrue(all(s is not None for s in samples), f"Dropped sample for {method} at {min_marks}")
                for s in samples:
                    self.assertGreaterEqual(len(s["arr_vlist"]), min_marks)
                    self.assertLessEqual(len(s["arr_vlist"]), 200)
                    self.assertLessEqual(s["max_tokens"], 50)

                cli_sample = SPNGenerate.generate_single_spn(cfg)
                self.assertIsNotNone(cli_sample)
                self.assertGreaterEqual(len(cli_sample["arr_vlist"]), min_marks)

    @patch("spn_datasets.generator.DataTransformation.Parallel")
    @patch("spn_datasets.generator.SPN.filter_spn")
    @patch("spn_datasets.generator.dataset_generator.Parallel")
    @patch("spn_datasets.generator.dataset_generator.DatasetGenerator.generate_single_spn")
    def test_generate_dataset_flat_parallelism_and_no_config_mutation(
        self, mock_generate, mock_outer_parallel, mock_filter_spn, mock_inner_parallel
    ):
        """Outer parallel augmentation passes a shallow copy with number_of_parallel_jobs=1 and never mutates config."""
        outer_n_jobs = []

        def fake_outer_parallel(n_jobs, backend="loky"):
            outer_n_jobs.append(n_jobs)

            def runner(tasks):
                return [fn(*args, **kwargs) for fn, args, kwargs in tasks]

            return runner

        mock_outer_parallel.side_effect = fake_outer_parallel
        base_net = np.array([[1, 0, 0, 1, 1], [0, 1, 1, 0, 0]])
        mock_generate.side_effect = [{"petri_net": base_net}, {"petri_net": base_net}]
        mock_filter_spn.side_effect = lambda m, *args: ({"petri_net": m}, True)

        cfg = dict(self.config)
        cfg["number_of_parallel_jobs"] = 4
        cfg["enable_add_edge"] = True
        cfg["enable_delete_edge"] = True
        cfg["min_parallel_candidates"] = 1
        cfg["maximum_transformations_per_sample"] = 2

        gen = DatasetGenerator(cfg)
        samples = gen.generate_dataset()

        self.assertEqual(outer_n_jobs, [4, 4])
        mock_inner_parallel.assert_not_called()
        self.assertEqual(cfg["number_of_parallel_jobs"], 4)
        self.assertEqual(gen.config["number_of_parallel_jobs"], 4)
        self.assertEqual(len(samples), 4)

    @patch("spn_datasets.generator.dataset_generator.Parallel")
    @patch("spn_datasets.generator.dataset_generator.DatasetGenerator.generate_single_spn")
    def test_generate_dataset_dispatches_only_petri_net_to_augmentation_workers(self, mock_generate, mock_parallel):
        """generate_dataset strips unused fields before dispatching samples to augmentation workers."""
        base_net = np.array([[1, 0, 0, 1, 1], [0, 1, 1, 0, 0]], dtype=np.int64)
        rich_sample = {
            "petri_net": base_net,
            "arr_vlist": np.zeros((50, 2), dtype=np.int64),
            "arr_edge": np.zeros((80, 2), dtype=np.int64),
            "arr_tranidx": np.zeros((80,), dtype=np.int64),
            "spn_steadypro": np.ones((50,), dtype=np.float64) / 50.0,
            "spn_mu": 1.25,
        }

        # Parallel path (n_jobs > 1)
        dispatched_parallel = []

        def fake_parallel(n_jobs, backend="loky"):
            def runner(tasks):
                results = []
                for fn, args, kwargs in tasks:
                    if args:
                        dispatched_parallel.append(args[0])
                        results.append([{"petri_net": args[0]["petri_net"]}])
                    else:
                        results.append(fn(*args, **kwargs))
                return results

            return runner

        mock_parallel.side_effect = fake_parallel
        mock_generate.side_effect = [dict(rich_sample), dict(rich_sample)]

        cfg_parallel = dict(self.config)
        cfg_parallel["number_of_parallel_jobs"] = 4
        cfg_parallel["enable_transformations"] = True
        gen_parallel = DatasetGenerator(cfg_parallel)
        out_parallel = gen_parallel.generate_dataset()

        self.assertEqual(len(out_parallel), 2)
        self.assertEqual(len(dispatched_parallel), 2)
        for payload in dispatched_parallel:
            self.assertEqual(set(payload.keys()), {"petri_net"})
            np.testing.assert_array_equal(payload["petri_net"], base_net)

        # Sequential path (n_jobs == 1)
        mock_generate.side_effect = [dict(rich_sample), dict(rich_sample)]
        dispatched_seq = []
        cfg_seq = dict(self.config)
        cfg_seq["number_of_parallel_jobs"] = 1
        cfg_seq["enable_transformations"] = True
        gen_seq = DatasetGenerator(cfg_seq)

        with patch.object(
            DatasetGenerator,
            "augment_single_spn",
            side_effect=lambda s: (dispatched_seq.append(s), [{"petri_net": s["petri_net"]}])[1],
        ):
            out_seq = gen_seq.generate_dataset()

        self.assertEqual(len(out_seq), 2)
        self.assertEqual(len(dispatched_seq), 2)
        for payload in dispatched_seq:
            self.assertEqual(set(payload.keys()), {"petri_net"})
            np.testing.assert_array_equal(payload["petri_net"], base_net)

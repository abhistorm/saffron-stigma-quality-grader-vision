import unittest

import numpy as np

from saffron_grader.evaluation import (
    accuracy, classification_report, confusion_matrix, detection_metrics,
    macro_f1, match_components, per_class_f1,
)
from saffron_grader.pipeline import featurise_trays, public_results, run_experiment
from saffron_grader.segmentation import segment_tray
from saffron_grader.synth import generate_trays


class TestEvaluation(unittest.TestCase):
    def test_confusion_matrix_counts(self):
        cm = confusion_matrix(np.array([0, 0, 1, 3]),
                              np.array([0, 1, 1, 3]))
        self.assertEqual(cm[0, 0], 1)
        self.assertEqual(cm[0, 1], 1)
        self.assertEqual(cm[3, 3], 1)
        self.assertEqual(cm.sum(), 4)

    def test_accuracy_perfect_and_zero(self):
        y = np.array([0, 1, 2, 3])
        self.assertEqual(accuracy(y, y), 1.0)
        self.assertEqual(accuracy(y, (y + 1) % 4), 0.0)

    def test_macro_f1_perfect(self):
        y = np.array([0, 1, 2, 3, 0, 1])
        self.assertAlmostEqual(macro_f1(y, y), 1.0)

    def test_per_class_f1_absent_class_zero(self):
        cm = confusion_matrix(np.array([0, 0]), np.array([0, 0]))
        f1 = per_class_f1(cm)
        self.assertEqual(f1[0], 1.0)
        self.assertEqual(f1[1], 0.0)

    def test_classification_report_keys(self):
        report = classification_report(np.array([0, 1, 2, 3]),
                                       np.array([0, 1, 2, 2]))
        for key in ("accuracy", "macro_f1", "per_class_f1",
                    "confusion_matrix", "support"):
            self.assertIn(key, report)
        self.assertEqual(report["support"], [1, 1, 1, 1])

    def test_detection_metrics_arithmetic(self):
        records = [
            {"tp": 16, "fp": 0, "fn": 0, "detected": 16, "true": 16},
            {"tp": 14, "fp": 1, "fn": 2, "detected": 15, "true": 16},
        ]
        metrics = detection_metrics(records)
        self.assertEqual(metrics["true_positives"], 30)
        self.assertAlmostEqual(metrics["precision"], round(30 / 31, 4))
        self.assertAlmostEqual(metrics["recall"], round(30 / 32, 4))
        self.assertEqual(metrics["exact_count_tray_fraction"], 0.5)
        self.assertEqual(metrics["mean_abs_count_error"], 0.5)

    def test_match_components_one_to_one(self):
        tray = generate_trays(1, seed=123)[0]
        _, components = segment_tray(tray.image)
        matches, fp, fn = match_components(tray, components)
        comp_idx = [c for c, _ in matches]
        thread_idx = [t for _, t in matches]
        self.assertEqual(len(comp_idx), len(set(comp_idx)))
        self.assertEqual(len(thread_idx), len(set(thread_idx)))
        self.assertEqual(len(matches) + fp, len(components))
        self.assertEqual(len(matches) + fn, len(tray.threads))

    def test_match_components_empty(self):
        tray = generate_trays(1, seed=123)[0]
        matches, fp, fn = match_components(tray, [])
        self.assertEqual((len(matches), fp, fn), (0, 0, 16))


class TestPipeline(unittest.TestCase):
    def test_featurise_trays_shapes(self):
        trays = generate_trays(2, seed=77)
        x, y, records = featurise_trays(trays)
        self.assertEqual(x.shape[0], len(y))
        self.assertEqual(x.shape[1], 18)
        self.assertEqual(len(records), 2)
        self.assertGreater(len(y), 24)

    def test_small_experiment_end_to_end(self):
        results = run_experiment(
            sizes={"train": 12, "validation": 4, "test": 5},
            epochs=25, verbose=False)
        public = public_results(results)
        self.assertTrue(public["synthetic_data"])
        self.assertTrue(public["split"]["tray_disjoint"])
        for split in ("validation", "test", "lighting_shift"):
            for model in ("mlp", "colour_rule_baseline"):
                acc = public["grading"][split][model]["accuracy"]
                self.assertGreaterEqual(acc, 0.0)
                self.assertLessEqual(acc, 1.0)
            self.assertGreater(public["detection"][split]["f1"], 0.8)
        # Even at this tiny scale the MLP should beat chance clearly.
        self.assertGreater(
            public["grading"]["test"]["mlp"]["accuracy"], 0.4)


if __name__ == "__main__":
    unittest.main()

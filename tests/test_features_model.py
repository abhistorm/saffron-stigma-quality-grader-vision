import unittest

import numpy as np

from saffron_grader.features import (
    FEATURE_NAMES, N_FEATURES, classify_pixels, estimate_background,
    extract_all, extract_features, white_balance,
)
from saffron_grader.model import ColourRuleBaseline, MLPGrader, StandardScaler
from saffron_grader.segmentation import segment_tray
from saffron_grader.synth import generate_trays, shifted_tray

IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tray = generate_trays(1, seed=123)[0]
        _, cls.components = segment_tray(cls.tray.image)
        cls.features = extract_all(cls.tray.image, cls.components)

    def test_feature_matrix_shape(self):
        self.assertEqual(self.features.shape,
                         (len(self.components), N_FEATURES))
        self.assertEqual(N_FEATURES, len(FEATURE_NAMES))

    def test_features_finite(self):
        self.assertTrue(np.isfinite(self.features).all())

    def test_colour_fractions_sum_to_one(self):
        total = (self.features[:, IDX["yellow_fraction"]]
                 + self.features[:, IDX["red_fraction"]]
                 + self.features[:, IDX["pale_fraction"]])
        np.testing.assert_allclose(total, 1.0, atol=1e-9)

    def test_yellow_fraction_in_unit_interval(self):
        y = self.features[:, IDX["yellow_fraction"]]
        self.assertTrue(((y >= 0) & (y <= 1)).all())

    def test_length_estimate_plausible(self):
        lengths = self.features[:, IDX["length_est"]]
        self.assertTrue(((lengths > 12) & (lengths < 85)).all())

    def test_classify_pure_colours(self):
        pixels = np.array([
            [168, 20, 30],    # deep red stigma
            [233, 179, 45],   # yellow style
            [219, 138, 126],  # pale pink
        ], dtype=float)
        classes = classify_pixels(pixels)
        self.assertTrue(classes["red"][0])
        self.assertTrue(classes["yellow"][1])
        self.assertTrue(classes["pale"][2])

    def test_white_balance_neutralises_tray_tint(self):
        background = np.array([236.0, 183.0, 132.0])  # warm-lit tray
        balanced = white_balance(background[None, :], background)[0]
        np.testing.assert_allclose(balanced, [216, 216, 216], atol=1e-6)

    def test_background_estimate_is_tray_like(self):
        bg = estimate_background(self.tray.image)
        self.assertTrue((bg > 180).all())

    def test_yellow_fraction_stable_under_shift(self):
        shifted = shifted_tray(self.tray)
        _, comps = segment_tray(shifted.image)
        feats = extract_all(shifted.image, comps)
        self.assertEqual(len(comps), len(self.components))
        diff = np.abs(feats[:, IDX["yellow_fraction"]]
                      - self.features[:, IDX["yellow_fraction"]])
        self.assertLess(diff.mean(), 0.05)

    def test_extract_single_matches_batch(self):
        single = extract_features(self.tray.image, self.components[0])
        np.testing.assert_allclose(single, self.features[0], atol=1e-9)

    def test_extract_all_empty(self):
        self.assertEqual(extract_all(self.tray.image, []).shape,
                         (0, N_FEATURES))


class TestModel(unittest.TestCase):
    def test_scaler_standardises(self):
        rng = np.random.default_rng(0)
        x = rng.normal(5, 2, (200, 4))
        scaler = StandardScaler()
        z = scaler.fit_transform(x)
        np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-9)

    def test_scaler_constant_column_safe(self):
        x = np.ones((10, 2))
        z = StandardScaler().fit_transform(x)
        self.assertTrue(np.isfinite(z).all())

    def test_mlp_gradient_check(self):
        rng = np.random.default_rng(2)
        mlp = MLPGrader(n_features=5, hidden=(6, 4), seed=3)
        x = rng.normal(size=(7, 5))
        y = rng.integers(0, 4, 7)
        _, grad_w, grad_b = mlp.loss_and_grads(x, y)
        eps = 1e-6
        for layer in range(len(mlp.weights)):
            for _ in range(4):
                i = rng.integers(0, mlp.weights[layer].shape[0])
                j = rng.integers(0, mlp.weights[layer].shape[1])
                original = mlp.weights[layer][i, j]
                mlp.weights[layer][i, j] = original + eps
                plus, _, _ = mlp.loss_and_grads(x, y)
                mlp.weights[layer][i, j] = original - eps
                minus, _, _ = mlp.loss_and_grads(x, y)
                mlp.weights[layer][i, j] = original
                numeric = (plus - minus) / (2 * eps)
                self.assertAlmostEqual(numeric, grad_w[layer][i, j],
                                       places=5)
            j = rng.integers(0, mlp.biases[layer].shape[0])
            original = mlp.biases[layer][j]
            mlp.biases[layer][j] = original + eps
            plus, _, _ = mlp.loss_and_grads(x, y)
            mlp.biases[layer][j] = original - eps
            minus, _, _ = mlp.loss_and_grads(x, y)
            mlp.biases[layer][j] = original
            self.assertAlmostEqual((plus - minus) / (2 * eps),
                                   grad_b[layer][j], places=5)

    def test_mlp_probabilities_sum_to_one(self):
        mlp = MLPGrader(n_features=6, seed=1)
        probs = mlp.predict_proba(np.random.default_rng(0).normal(size=(9, 6)))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)

    def test_mlp_learns_separable_problem(self):
        rng = np.random.default_rng(4)
        centres = np.eye(4) * 4
        x = np.vstack([c + rng.normal(0, 0.5, (60, 4)) for c in centres])
        y = np.repeat(np.arange(4), 60)
        mlp = MLPGrader(n_features=4, hidden=(32, 16), seed=5)
        mlp.fit(x, y, epochs=60)
        acc = (mlp.predict(x) == y).mean()
        self.assertGreater(acc, 0.95)
        self.assertLess(mlp.history_[-1], mlp.history_[0])

    def test_mlp_predict_in_range(self):
        mlp = MLPGrader(n_features=N_FEATURES, seed=1)
        pred = mlp.predict(np.zeros((5, N_FEATURES)))
        self.assertTrue(set(pred.tolist()) <= {0, 1, 2, 3})

    def _feature_row(self, yellow, pale, redness, length):
        row = np.zeros(N_FEATURES)
        row[IDX["yellow_fraction"]] = yellow
        row[IDX["pale_fraction"]] = pale
        row[IDX["mean_redness"]] = redness
        row[IDX["length_est"]] = length
        return row

    def test_baseline_pure_thread_is_grade_one(self):
        row = self._feature_row(0.0, 0.0, 0.55, 58)[None, :]
        self.assertEqual(ColourRuleBaseline().predict(row)[0], 0)

    def test_baseline_bad_thread_is_reject(self):
        row = self._feature_row(0.55, 0.4, 0.12, 30)[None, :]
        self.assertEqual(ColourRuleBaseline().predict(row)[0], 3)

    def test_baseline_monotonic_in_yellow(self):
        rows = np.stack([self._feature_row(y, 0.1, 0.4, 50)
                         for y in (0.0, 0.1, 0.25, 0.45)])
        grades = ColourRuleBaseline().predict(rows)
        self.assertTrue((np.diff(grades) >= 0).all())


if __name__ == "__main__":
    unittest.main()

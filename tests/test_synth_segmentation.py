import unittest

import numpy as np

from saffron_grader.segmentation import (
    closing, connected_components, dilate, erode, foreground_mask,
    opening, segment_tray,
)
from saffron_grader.synth import (
    GRADE_NAMES, apply_lighting_shift, generate_trays, render_tray,
    sample_thread_params, shifted_tray,
)


class TestSynth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trays = generate_trays(3, seed=123)

    def test_tray_shape_and_dtype(self):
        tray = self.trays[0]
        self.assertEqual(tray.image.shape, (256, 256, 3))
        self.assertEqual(tray.image.dtype, np.uint8)

    def test_sixteen_threads_per_tray(self):
        for tray in self.trays:
            self.assertEqual(len(tray.threads), 16)

    def test_grades_in_range(self):
        for tray in self.trays:
            self.assertTrue(set(tray.grades.tolist()) <= {0, 1, 2, 3})

    def test_grade_names(self):
        self.assertEqual(GRADE_NAMES,
                         ["Grade I", "Grade II", "Grade III", "Reject"])

    def test_deterministic_rendering(self):
        a = generate_trays(1, seed=5)[0]
        b = generate_trays(1, seed=5)[0]
        np.testing.assert_array_equal(a.image, b.image)
        np.testing.assert_array_equal(a.grades, b.grades)

    def test_different_seeds_differ(self):
        a = generate_trays(1, seed=5)[0]
        b = generate_trays(1, seed=6)[0]
        self.assertFalse(np.array_equal(a.image, b.image))

    def test_instance_mask_covers_threads(self):
        tray = self.trays[0]
        ids = set(np.unique(tray.instance_mask).tolist()) - {0}
        self.assertGreaterEqual(len(ids), 14)
        self.assertLessEqual(len(ids), 16)

    def test_grade_one_has_less_yellow_than_reject(self):
        rng = np.random.default_rng(0)
        yellow_i = [sample_thread_params(rng, 0)["yellow_fraction"]
                    for _ in range(300)]
        yellow_r = [sample_thread_params(rng, 3)["yellow_fraction"]
                    for _ in range(300)]
        self.assertLess(np.mean(yellow_i), np.mean(yellow_r))

    def test_reject_more_pale_and_shorter(self):
        rng = np.random.default_rng(1)
        pale_i = [sample_thread_params(rng, 0)["paleness"] for _ in range(300)]
        pale_r = [sample_thread_params(rng, 3)["paleness"] for _ in range(300)]
        len_i = [sample_thread_params(rng, 0)["length"] for _ in range(300)]
        len_r = [sample_thread_params(rng, 3)["length"] for _ in range(300)]
        self.assertLess(np.mean(pale_i), np.mean(pale_r))
        self.assertGreater(np.mean(len_i), np.mean(len_r))

    def test_lighting_shift_changes_pixels_keeps_truth(self):
        tray = self.trays[0]
        shifted = shifted_tray(tray)
        self.assertFalse(np.array_equal(tray.image, shifted.image))
        np.testing.assert_array_equal(tray.grades, shifted.grades)
        self.assertEqual(shifted.image.dtype, np.uint8)

    def test_lighting_shift_identity_params(self):
        img = self.trays[0].image
        out = apply_lighting_shift(img, gains=(1, 1, 1), gamma=1.0,
                                   brightness=0.0)
        np.testing.assert_array_equal(img, out)

    def test_render_tray_custom_size(self):
        tray = render_tray(np.random.default_rng(3), size=128, grid=2)
        self.assertEqual(tray.image.shape, (128, 128, 3))
        self.assertEqual(len(tray.threads), 4)


class TestSegmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tray = generate_trays(1, seed=123)[0]

    def test_foreground_fraction_reasonable(self):
        mask = foreground_mask(self.tray.image)
        frac = mask.mean()
        self.assertGreater(frac, 0.02)
        self.assertLess(frac, 0.30)

    def test_foreground_survives_lighting_shift(self):
        neutral = foreground_mask(self.tray.image)
        shifted = foreground_mask(shifted_tray(self.tray).image)
        iou = (neutral & shifted).sum() / (neutral | shifted).sum()
        self.assertGreater(iou, 0.85)

    def test_erode_shrinks_dilate_grows(self):
        mask = np.zeros((9, 9), dtype=bool)
        mask[2:7, 2:7] = True
        self.assertEqual(erode(mask).sum(), 9)
        self.assertEqual(dilate(mask).sum(), 49)

    def test_opening_removes_single_pixel(self):
        mask = np.zeros((9, 9), dtype=bool)
        mask[4, 4] = True
        mask[1:4, 1:4] = True
        opened = opening(mask)
        self.assertFalse(opened[4, 4])
        self.assertTrue(opened[2, 2])

    def test_closing_bridges_one_pixel_gap(self):
        mask = np.zeros((5, 9), dtype=bool)
        mask[2, 1:4] = True
        mask[2, 5:8] = True
        closed = closing(mask)
        self.assertTrue(closed[2, 4])

    def test_connected_components_counts_blobs(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[1:3, 1:3] = True
        mask[7:9, 7:9] = True
        labels, n = connected_components(mask)
        self.assertEqual(n, 2)
        self.assertEqual(set(np.unique(labels).tolist()), {0, 1, 2})

    def test_connected_components_diagonal_is_connected(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[1, 1] = mask[2, 2] = mask[3, 3] = True
        _, n = connected_components(mask)
        self.assertEqual(n, 1)

    def test_connected_components_empty(self):
        labels, n = connected_components(np.zeros((6, 6), dtype=bool))
        self.assertEqual(n, 0)
        self.assertEqual(labels.sum(), 0)

    def test_connected_components_u_shape_one_label(self):
        mask = np.zeros((6, 6), dtype=bool)
        mask[1:5, 1] = mask[1:5, 4] = True
        mask[4, 1:5] = True
        _, n = connected_components(mask)
        self.assertEqual(n, 1)

    def test_segment_tray_finds_most_threads(self):
        _, components = segment_tray(self.tray.image)
        self.assertGreaterEqual(len(components), 13)
        self.assertLessEqual(len(components), 19)

    def test_segment_tray_shifted_same_count(self):
        _, neutral = segment_tray(self.tray.image)
        _, shifted = segment_tray(shifted_tray(self.tray).image)
        self.assertEqual(len(neutral), len(shifted))

    def test_component_areas_within_filter(self):
        _, components = segment_tray(self.tray.image)
        for comp in components:
            self.assertGreaterEqual(comp.area, 55)
            self.assertLessEqual(comp.area, 1400)


if __name__ == "__main__":
    unittest.main()

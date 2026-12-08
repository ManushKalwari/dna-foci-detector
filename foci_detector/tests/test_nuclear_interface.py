import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.nuclear_interface import native_edge_crop, refine_nuclear_interfaces
from src.spot_detector import _extract_3d_candidates


class NuclearInterfaceTests(unittest.TestCase):
    spacing = (.4, .2, .2)

    def make_pair(self, notch=False):
        labels = np.zeros((14, 35, 42), dtype=np.int32)
        labels[2:9, 5:30, 4:21] = 1
        labels[5:12, 5:30, 21:38] = 2
        if notch:
            labels[5:9, 13:22, 19:21] = 2
        return labels

    def test_unrefined_interfaces_do_not_read_nuclear_pixels(self):
        single = self.make_pair(notch=True)
        single[single == 2] = 0
        axial_pair = np.zeros_like(single)
        axial_pair[1:6, 5:30, 5:30] = 1
        axial_pair[6:12, 5:30, 5:30] = 2
        for labels in (self.make_pair(), single, axial_pair):
            with self.subTest(pair=int(labels.max())):
                original = labels.copy()
                edge_crop = Mock()
                report = refine_nuclear_interfaces(labels, None, self.spacing, edge_crop)
                edge_crop.assert_not_called()
                self.assertEqual(report['flagged_pairs'], 0)
                np.testing.assert_array_equal(labels, original)

    def test_concavity_with_flat_signal_leaves_labels_intact(self):
        labels = self.make_pair(notch=True)
        original = labels.copy()
        report = refine_nuclear_interfaces(labels, np.zeros_like(labels), self.spacing)
        self.assertEqual(report['flagged_pairs'], 1)
        self.assertEqual(report['refined_pairs'], [])
        np.testing.assert_array_equal(labels, original)

    def test_stronger_local_edge_can_correct_a_concave_interface(self):
        labels = self.make_pair(notch=True)
        original = labels.copy()
        expected = self.make_pair()
        stain = np.zeros_like(labels, dtype=float)
        stain[..., 21:] = 1
        report = refine_nuclear_interfaces(labels, stain, self.spacing)
        self.assertEqual(len(report['refined_pairs']), 1)
        self.assertLess(np.count_nonzero(labels != expected), np.count_nonzero(original != expected))
        np.testing.assert_array_equal(labels > 0, original > 0)
        self.assertEqual(labels[6, 16, 20], 1)

    def test_native_crop_uses_selected_channel_z_trim_and_block_average(self):
        image = np.arange(8 * 2 * 6 * 6).reshape(8, 2, 6, 6)
        box = (slice(0, 2), slice(1, 2), slice(1, 2))
        with patch('src.nuclear_interface.nuclear_edge_strength',
                   side_effect=lambda pixels, spacing: pixels) as edges:
            result = native_edge_crop(image, 1, box, (2, 2, 2), self.spacing, 1)
        crop = image[2:6, 1, 2:4, 2:4]
        np.testing.assert_array_equal(edges.call_args.args[0], crop)
        np.testing.assert_array_equal(result[:, 0, 0], crop.reshape(2, -1).mean(axis=1))

    def test_nearby_larger_label_does_not_steal_focus(self):
        response = np.zeros((3, 9, 9))
        response[1, 4, 4] = 10
        labels = np.full(response.shape, 2, dtype=np.int32)
        labels[1, 4, 4] = 1
        radius = np.full_like(response, 2)
        with patch('src.spot_detector._local_prominence_features_3d',
                   return_value={'prominence': 10., 'snr': 10.}):
            spots, _ = _extract_3d_candidates(
                response, response, radius, labels, peak_mad_k=0, peak_percentile=None,
                boundary_erosion_px=0)
        self.assertEqual([(spot['z'], spot['y'], spot['x'], spot['label_id'])
                          for spot in spots], [(1, 4, 4, 1)])

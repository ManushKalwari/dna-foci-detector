import unittest

import numpy as np
from scipy import ndimage as ndi

from src.nuclear_surface import refine_nuclear_surfaces


class NuclearSurfaceTests(unittest.TestCase):
    def test_trims_unsupported_z_tails_and_preserves_a_single_weak_middle_slice(self):
        labels = np.zeros((17, 64, 64), dtype=np.int32)
        labels[1:16, 12:33, 10:30] = 1
        labels[3:15, 38:55, 38:55] = 2
        labels[9, 3:6, 4:7] = 1
        image = np.full(labels.shape, 40., dtype=np.float32)
        image[5:13, 12:33, 10:30] = 160
        image[9] = 40

        diagnostics = refine_nuclear_surfaces(labels, image, (.4, .2, .2), 1.3)

        np.testing.assert_array_equal(np.flatnonzero((labels == 1).any(axis=(1, 2))),
                                      np.arange(5, 13))
        self.assertEqual(ndi.label(labels == 1)[1], 1)
        self.assertFalse(np.any(labels == 2))
        self.assertTrue(diagnostics[1]['rejected'])

    def test_close_neighbors_keep_their_interiors_when_smoothed(self):
        labels = np.zeros((9, 36, 36), dtype=np.int32)
        labels[:, 8:27, 5:18] = 1
        labels[:, 8:27, 18:31] = 2
        image = np.where(labels != 0, 150., 40.)

        refine_nuclear_surfaces(labels, image, (.4, .2, .2), 1.3)

        self.assertTrue(np.all(labels[:, 11:24, 8:15] == 1))
        self.assertTrue(np.all(labels[:, 11:24, 21:28] == 2))
        self.assertEqual(ndi.label(labels == 1)[1], 1)
        self.assertEqual(ndi.label(labels == 2)[1], 1)

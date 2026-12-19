import csv
from pathlib import Path
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory

import numpy as np

from src.nucleolus import measure_nucleolus_proximity, segment_dark_regions
from src.utils import save_nucleolus_proximity_csv


SPACING = np.array((.4, .2, .2))


def dark_stack(shape, centers, width=.68):
    grid = np.indices(shape) * SPACING[:, None, None, None]
    dark = np.zeros(shape)
    for center in centers:
        relative = grid - (np.asarray(center) * SPACING)[:, None, None, None]
        dark = np.maximum(dark, 65 * np.exp(-np.sum(relative**2, axis=0) / (2 * width**2)))
    return (100 - dark).astype(np.float32)


def candidate(focus_id, nucleus_id, zyx):
    return SimpleNamespace(focus_id=focus_id, nucleus_id=nucleus_id, blob=(*zyx, 1.))


class NucleolusTests(unittest.TestCase):
    def test_refinement_rejects_a_dark_branch_cut_by_the_local_crop(self):
        from src.nucleolus import _refine_dark_boundaries
        shape = (17, 35, 70)
        z, y, x = np.ogrid[:17, :35, :70]
        radial = ((z - 8) * .4)**2 + ((y - 17) * .2)**2
        body = radial + ((x - 20) * .2)**2 < 1.4**2
        branch = (radial < .55**2) & (x >= 20) & (x < 60)
        labels = body.astype(np.int32)
        _refine_dark_boundaries(np.where(body | branch, 20., 100.),
                                np.ones(shape, bool), np.zeros(shape, bool), labels, SPACING)
        np.testing.assert_array_equal(labels > 0, body)

    def test_local_boundary_rejoins_two_basins_in_one_dark_object(self):
        from src.nucleolus import _refine_dark_boundaries
        shape = (17, 35, 35)
        z, y, x = np.ogrid[:17, :35, :35]
        body = ((z - 8) * .4)**2 + ((y - 17) * .2)**2 + ((x - 17) * .2)**2 < 1.7**2
        labels = np.where(body & (y < 17), 1, np.where(body & (y > 18), 2, 0)).astype(np.int32)
        _refine_dark_boundaries(np.where(body, 20., 100.), np.ones(shape, bool),
                                np.zeros(shape, bool), labels, SPACING)
        self.assertEqual(labels.max(), 1)
        self.assertEqual(labels[8, 17, 17], 1)
        self.assertEqual(labels[8, 22, 17], 1)

    def test_stack_separates_axially_overlapping_and_touching_regions(self):
        shape = (28, 49, 49)
        mask = np.ones(shape, dtype=bool)
        for centers in (((9, 24, 24), (17, 24, 24)), ((13, 24, 19), (13, 24, 29))):
            regions = segment_dark_regions(dark_stack(shape, centers), mask, SPACING)
            self.assertGreater(regions[centers[0]], 0)
            self.assertGreater(regions[centers[1]], 0)
            self.assertNotEqual(regions[centers[0]], regions[centers[1]])
            self.assertEqual(regions.max(), 2)

    def test_flat_noise_and_truncated_region(self):
        shape = (20, 45, 45)
        mask = np.ones(shape, dtype=bool)
        noise = np.random.default_rng(49).normal(100, 1, shape).astype(np.float32)
        for image in (np.full(shape, 100.), noise, dark_stack(shape, ((0, 22, 22),))):
            self.assertFalse(segment_dark_regions(image, mask, SPACING).any())

    def test_peripheral_dark_region_survives_a_thin_connection_to_the_rim(self):
        shape = (24, 48, 48)
        mask = np.ones(shape, dtype=bool)
        mask[:, :, :10] = False
        center = (12, 24, 15)
        image = dark_stack(shape, (center,), width=.78)
        image[11:14, 23:26, 10:15] = 34
        regions = segment_dark_regions(image, mask, SPACING)
        self.assertGreater(regions[center], 0)
        self.assertEqual(regions.max(), 1)
        self.assertFalse(regions[:, :, 10].any())

    def test_supported_region_can_reach_an_acquisition_end(self):
        shape = (24, 48, 48)
        center = (2, 24, 24)
        image = np.full((shape[0], 3, *shape[1:]), 100., dtype=np.float32)
        image[:, 2] = dark_stack(shape, (center,), width=.9)
        analysis = measure_nucleolus_proximity(
            image, np.ones(shape, dtype=np.int32), (1, 1, 1), 0, SPACING,
            ((0, (candidate(1, 1, center),)),),
        )
        regions = analysis.boundary_layer_data().compute()
        self.assertGreater(regions[center], 0)
        self.assertEqual(regions[0, 24, 24], regions[center])
        self.assertEqual(analysis.distances[0, 1].status, 'truncated')
        self.assertTrue(analysis.distances[0, 1].inside)

    def test_native_coordinates_channels_and_export(self):
        shape = (26, 48, 48)
        nuclei = np.ones((11, 24, 24), dtype=np.int32)
        nuclei[:, :, 18:] = 2
        image = np.full((26, 3, 48, 48), 100., dtype=np.float32)
        image[:, 2] = dark_stack(shape, ((11, 17, 17),))
        primary = (candidate(1, 1, (4, 8, 8)), candidate(2, 1, (4, 8, 14)),
                   candidate(3, 2, (4, 8, 21)))
        secondary = (candidate(1, 1, (4, 8, 8)),)
        groups = ((0, primary), (1, secondary))
        analysis = measure_nucleolus_proximity(image, nuclei, (2, 2, 2), 1, SPACING, groups)
        region = analysis.boundary_layer_data().compute()
        self.assertGreater(region[11, 17, 17], 0)
        self.assertEqual(analysis.distances[0, 1].distance_um, 0)
        self.assertTrue(analysis.distances[0, 1].inside)
        outside = analysis.distances[0, 2]
        self.assertFalse(outside.inside)
        from scipy import ndimage as ndi
        boundary = (region > 0) & (ndi.minimum_filter(region, size=3) != region)
        expected = np.linalg.norm((np.argwhere(boundary) - (10.5, 16.5, 28.5)) * SPACING, axis=1).min()
        self.assertAlmostEqual(outside.distance_um, expected)
        self.assertEqual(analysis.distances[0, 3].status, 'no_region')
        self.assertTrue(analysis.distances[1, 1].inside)
        missing = measure_nucleolus_proximity(image[:, :2], nuclei, (2, 2, 2), 1, SPACING, groups)
        self.assertEqual(missing.distances[0, 1].status, 'channel_unavailable')

        result = SimpleNamespace(file_path='sample.czi', spot_channel=0, secondary_spot_channel=1,
                                 spot_candidates=primary, secondary_spot_candidates=secondary,
                                 nucleolus_analysis=analysis)
        with TemporaryDirectory() as directory:
            def read_export(cutoff):
                path = Path(save_nucleolus_proximity_csv([result], cutoff, directory))
                self.assertTrue(path.read_bytes().startswith(b'\xef\xbb\xbf'))
                with path.open(encoding='utf-8-sig', newline='') as stream:
                    reader = csv.DictReader(stream)
                    self.assertIn('near_nucleolus', reader.fieldnames)
                    return list(reader)

            rows = read_export(outside.distance_um)
            self.assertEqual([row['foci_channel'] for row in rows], ['0', '0', '0', '1'])
            self.assertEqual(rows[1]['near_nucleolus'], 'True')
            self.assertEqual(rows[2]['near_nucleolus'], '')
            self.assertEqual(read_export(0)[1]['near_nucleolus'], 'False')
            result.spot_selection = SimpleNamespace(statuses=('excluded',) * 3)
            result.secondary_spot_candidates = ()
            self.assertEqual(read_export(.5), [])


if __name__ == '__main__':
    unittest.main()

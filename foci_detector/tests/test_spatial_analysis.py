import unittest
from types import SimpleNamespace

import numpy as np

from src.spatial_analysis import annotate_focus_distances, colocalize_candidates, size_bin


class SpatialAnalysisTests(unittest.TestCase):
    def test_bins_include_upper_boundary_and_report_missing_volume(self):
        cutoffs = (.05, .1)
        self.assertEqual([size_bin(value, cutoffs)[0]
                          for value in (.05, .051, .1, .101, None)], [0, 1, 1, 2, None])

    def test_calibrated_envelope_distance(self):
        labels = np.zeros((7, 9, 9), dtype=int)
        labels[1:6, 1:8, 1:8] = 1
        detections = [(1, (3, 4, 4, 1))]
        measurement = SimpleNamespace()
        annotate_focus_distances(detections, [measurement], labels, (.4, .1, .2))
        self.assertAlmostEqual(measurement.nuclear_envelope_distance_um, .3)

    def test_matches_maximize_pairs_and_respect_nucleus(self):
        def spot(identifier, x, nucleus=1):
            return SimpleNamespace(focus_id=identifier, nucleus_id=nucleus,
                                   measurement=dict(center_z_um=0, center_y_um=0, center_x_um=x))
        matches = colocalize_candidates(
            [spot(1, 0), spot(2, .4), spot(3, 0, 2)],
            [spot(1, .1), spot(2, -.2)], .35)
        self.assertEqual([(m['primary_candidate_id'], m['secondary_candidate_id'])
                          for m in matches], [(1, 2), (2, 1)])

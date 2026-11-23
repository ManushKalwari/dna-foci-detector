"""Physical size classes, nuclear distances, and cross-channel colocalization."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import binary_erosion, find_objects
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from src.memory import check_cancelled


@dataclass(frozen=True)
class SpatialAnalysisSettings:
    size_cutoffs_um3: tuple[float, ...] = ()
    envelope_cutoff_um: float | None = None
    colocalization_cutoff_um: float | None = None

    def __post_init__(self):
        cutoffs = tuple(float(value) for value in self.size_cutoffs_um3)
        if any(not math.isfinite(value) or value <= 0 for value in cutoffs):
            raise ValueError('Focus-size cutoffs must be positive finite volumes in µm³.')
        if tuple(sorted(set(cutoffs))) != cutoffs:
            raise ValueError('Focus-size cutoffs must be unique and strictly increasing.')
        object.__setattr__(self, 'size_cutoffs_um3', cutoffs)
        for name in ('envelope_cutoff_um',
                     'colocalization_cutoff_um'):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name.replace("_", " ")} must be positive, or disabled.')


def parse_size_cutoffs(text: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in text.split(',') if part.strip())
    return SpatialAnalysisSettings(size_cutoffs_um3=values).size_cutoffs_um3


def size_bin(volume_um3, cutoffs) -> tuple[int | None, str]:
    cutoffs = tuple(cutoffs)
    if volume_um3 is None or not math.isfinite(volume_um3) or volume_um3 <= 0:
        return None, 'volume unavailable'
    index = int(np.searchsorted(cutoffs, float(volume_um3), side='left'))
    if not cutoffs:
        return 0, 'all measured sizes'
    if index == 0:
        return index, f'≤ {cutoffs[0]:g} µm³'
    if index == len(cutoffs):
        return index, f'> {cutoffs[-1]:g} µm³'
    return index, f'({cutoffs[index - 1]:g}, {cutoffs[index]:g}] µm³'


def size_bin_definitions(cutoffs):
    cutoffs = tuple(cutoffs)
    if not cutoffs:
        return [(0, None, None, 'all measured sizes')]
    rows = [(0, None, cutoffs[0], f'≤ {cutoffs[0]:g} µm³')]
    for index in range(1, len(cutoffs)):
        rows.append((index, cutoffs[index - 1], cutoffs[index],
                     f'({cutoffs[index - 1]:g}, {cutoffs[index]:g}] µm³'))
    rows.append((len(cutoffs), cutoffs[-1], None, f'> {cutoffs[-1]:g} µm³'))
    return rows


def annotate_focus_distances(detections, measurements, nucleus_labels,
                             spacing_um_zyx):
    """Attach center-to-boundary distances without allocating full distance volumes."""
    spacing = np.asarray(spacing_um_zyx, dtype=float)
    if spacing.shape != (3,) or np.any(spacing <= 0) or not np.all(np.isfinite(spacing)):
        raise ValueError('Spatial analysis requires positive calibrated Z/Y/X spacing.')
    if len(detections) != len(measurements):
        raise ValueError('Detection/measurement alignment failed during spatial analysis.')
    boxes = find_objects(np.asarray(nucleus_labels))
    by_nucleus = {}
    for index, (nucleus_id, blob) in enumerate(detections):
        by_nucleus.setdefault(int(nucleus_id), []).append((index, np.asarray(blob[:3], float)))
    structure = np.ones((3, 3, 3), dtype=bool)
    for nucleus_id, entries in by_nucleus.items():
        check_cancelled()
        box = boxes[nucleus_id - 1] if 0 < nucleus_id <= len(boxes) else None
        if box is None:
            continue
        local = np.asarray(nucleus_labels[box]) == nucleus_id
        boundary = local & ~binary_erosion(local, structure=structure, border_value=0)
        offset = np.array([axis.start for axis in box], dtype=float)
        boundary_points = (np.argwhere(boundary) + offset) * spacing
        envelope_tree = cKDTree(boundary_points) if len(boundary_points) else None
        for index, center in entries:
            point = center * spacing
            measurement = measurements[index]
            if envelope_tree is not None:
                measurement.nuclear_envelope_distance_um = float(envelope_tree.query(point)[0])
    return measurements


def _candidate_center_um(candidate):
    record = candidate.measurement
    return np.array([record[f'center_{axis}_um'] for axis in 'zyx'], dtype=float)


def colocalize_candidates(primary, secondary, cutoff_um):
    """One-to-one, minimum-distance matching within each nucleus and cutoff."""
    if cutoff_um is None:
        return []
    cutoff_um = float(cutoff_um)
    if not math.isfinite(cutoff_um) or cutoff_um <= 0:
        raise ValueError('Colocalization cutoff must be positive and finite.')
    matches = []
    nuclei = sorted({candidate.nucleus_id for candidate in primary} |
                    {candidate.nucleus_id for candidate in secondary})
    for nucleus_id in nuclei:
        check_cancelled()
        left = [candidate for candidate in primary if candidate.nucleus_id == nucleus_id]
        right = [candidate for candidate in secondary if candidate.nucleus_id == nucleus_id]
        if not left or not right:
            continue
        distances = np.linalg.norm(
            np.asarray([_candidate_center_um(candidate) for candidate in left])[:, None, :] -
            np.asarray([_candidate_center_um(candidate) for candidate in right])[None, :, :], axis=2)
        eligible = distances <= cutoff_um
        costs = np.full(distances.shape, min(distances.shape) + 1, dtype=float)
        costs[eligible] = distances[eligible] / cutoff_um
        rows, columns = linear_sum_assignment(costs)
        for row, column in zip(rows, columns):
            distance = float(distances[row, column])
            if distance <= cutoff_um:
                matches.append(dict(
                    nucleus_id=int(nucleus_id),
                    primary_candidate_id=int(left[row].focus_id),
                    secondary_candidate_id=int(right[column].focus_id),
                    distance_um=distance,
                ))
    matches.sort(key=lambda item: (item['nucleus_id'], item['primary_candidate_id'],
                                   item['secondary_candidate_id']))
    for match_id, match in enumerate(matches, start=1):
        match['match_id'] = match_id
    return matches

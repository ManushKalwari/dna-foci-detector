"""Conservative refinement of concave interfaces between axially offset nuclei."""
import numpy as np
from scipy.ndimage import (
    binary_dilation, distance_transform_edt, find_objects, gaussian_filter,
    generate_binary_structure, label,
)
from skimage.morphology import convex_hull_image
from skimage.segmentation import watershed

from src.memory import check_cancelled


_FACE_NEIGHBORS = generate_binary_structure(3, 1)
_MAX_CROP_VOXELS = 2_000_000


def _adjacent_pairs(labels):
    """Collect touching instance pairs with plane-sized temporary arrays."""
    pairs = set()
    for z, plane in enumerate(labels):
        check_cancelled()
        neighbors = [(plane[:-1], plane[1:]), (plane[:, :-1], plane[:, 1:])]
        if z:
            neighbors.append((labels[z - 1], plane))
        for left, right in neighbors:
            contact = (left != right) & (left > 0) & (right > 0)
            if contact.any():
                values = np.column_stack((left[contact], right[contact]))
                values.sort(axis=1)
                pairs.update(map(tuple, np.unique(values, axis=0).tolist()))
    return pairs


def _concave_contact(first, second, xy_area):
    """Require a neighboring label to occupy a notch on consecutive XY slices."""
    consecutive = 0
    for left, right in zip(first, second):
        check_cancelled()
        qualifies = False
        if left.any() and right.any() and (binary_dilation(left) & right).any():
            for mask, neighbor in ((left, right), (right, left)):
                intrusion = convex_hull_image(mask) & ~mask & neighbor
                if np.count_nonzero(intrusion) >= max(0.2 / xy_area, 0.03 * mask.sum()):
                    qualifies = True
                    break
        consecutive = consecutive + 1 if qualifies else 0
        if consecutive >= 2:
            return True
    return False


def nuclear_edge_strength(image, spacing):
    """Smoothed gradient magnitude with derivatives in physical units."""
    image = np.asarray(image, dtype=np.float32)
    sigma = .3 / np.asarray(spacing)
    strength = np.zeros_like(image)
    for axis, step in enumerate(spacing):
        check_cancelled()
        order = [0, 0, 0]
        order[axis] = 1
        derivative = gaussian_filter(image, sigma, order=order) / step
        strength += derivative ** 2
    return np.sqrt(strength, out=strength)


def native_edge_crop(image, channel, box, scale, spacing, trim_z):
    """Read only this native crop and average its edge evidence onto the label grid."""
    offset = (trim_z, 0, 0)
    target = tuple(part.stop - part.start for part in box)
    shape = tuple(size * factor for size, factor in zip(target, scale))
    if np.prod(shape) > 8_000_000:
        return None
    starts = [(part.start + trim) * factor for part, trim, factor in zip(box, offset, scale)]
    stops = [min(limit, start + length)
             for limit, start, length in zip((image.shape[0], *image.shape[2:]), starts, shape)]
    pixels = np.empty(tuple(end - start for start, end in zip(starts, stops)), np.float32)
    for index, z in enumerate(range(starts[0], stops[0])):
        check_cancelled()
        plane = image[z, channel, starts[1]:stops[1], starts[2]:stops[2]]
        if hasattr(plane, 'compute'):
            plane = plane.compute(scheduler='synchronous')
        pixels[index] = plane
    edges = nuclear_edge_strength(pixels, spacing)
    padding = tuple((0, want - have) for want, have in zip(shape, edges.shape))
    if any(after for _, after in padding):
        edges = np.pad(edges, padding, mode='edge')
    return edges.reshape(target[0], scale[0], target[1], scale[1],
                         target[2], scale[2]).mean(axis=(1, 3, 5))


def _seam_score(first, second, edges, spacing):
    weighted_sum = area_sum = 0.
    for axis, step in enumerate(spacing):
        low = [slice(None)] * 3
        high = low.copy()
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low, high = tuple(low), tuple(high)
        seam = (first[low] & second[high]) | (second[low] & first[high])
        area = np.prod(spacing) / step
        weighted_sum += area * ((edges[low][seam] + edges[high][seam]) * .5).sum()
        area_sum += area * seam.sum()
    return weighted_sum / area_sum if area_sum else 0.


def refine_nuclear_interfaces(labels, nuclear_stack, spacing, edge_crop=None, min_volume_um3=0.):
    """Move only a thin seam, and only if the replacement has stronger image support."""
    spacing = np.asarray(spacing, dtype=float)
    voxel_volume = float(np.prod(spacing))
    pairs = _adjacent_pairs(labels)
    diagnostics = {'contact_pairs': len(pairs), 'flagged_pairs': 0, 'refined_pairs': []}
    if not pairs:
        return diagnostics
    boxes = find_objects(labels)
    refined_ids = set()
    for left_id, right_id in sorted(pairs):
        check_cancelled()
        if left_id in refined_ids or right_id in refined_ids:
            continue
        box = tuple(slice(max(0, min(a.start, b.start) - 1),
                          min(size, max(a.stop, b.stop) + 1))
                    for a, b, size in zip(boxes[left_id - 1], boxes[right_id - 1], labels.shape))
        if np.prod([part.stop - part.start for part in box]) > _MAX_CROP_VOXELS:
            continue
        local = labels[box]
        first, second = local == left_id, local == right_id
        if not _concave_contact(first, second, spacing[1] * spacing[2]):
            continue
        diagnostics['flagged_pairs'] += 1
        # Preserve each interior and allow changes only within 0.8 µm of the neighbor.
        seam_width = .8
        near_first = distance_transform_edt(~first, sampling=spacing) <= seam_width
        near_second = distance_transform_edt(~second, sampling=spacing) <= seam_width
        core1, core2 = first & ~near_second, second & ~near_first
        z1, z2 = np.nonzero(core1)[0], np.nonzero(core2)[0]
        if (not z1.size or not z2.size or
                min(np.ptp(z1), np.ptp(z2)) < 1 or
                abs(np.median(z1) - np.median(z2)) * spacing[0] < max(.6, spacing[0])):
            continue
        if edge_crop is None:
            edges = nuclear_edge_strength(nuclear_stack[box], spacing)
        else:
            try:
                edges = edge_crop(box)
            except (OSError, RuntimeError, ValueError, IndexError):
                # Refinement is optional. Keep the existing labels if a native crop fails.
                continue
            if edges is None:
                continue
        scale = float(np.percentile(edges[first | second], 95))
        if not np.isfinite(scale) or scale <= 0:
            continue
        markers = np.zeros(local.shape, dtype=np.uint8)
        markers[core1], markers[core2] = 1, 2
        proposed = watershed(edges, markers, mask=first | second, connectivity=_FACE_NEIGHBORS)
        new_first, new_second = proposed == 1, proposed == 2
        if np.any((first | second) & (proposed == 0)):
            continue
        changed = int(np.count_nonzero(first ^ new_first))
        if (not changed or changed > .15 * min(first.sum(), second.sum()) or
                min(new_first.sum(), new_second.sum()) * voxel_volume < min_volume_um3 or
                label(new_first)[1] != 1 or label(new_second)[1] != 1):
            continue
        original = _seam_score(first, second, edges, spacing)
        improved = _seam_score(new_first, new_second, edges, spacing)
        if improved < max(1.15 * original, original + .05 * scale):
            continue
        local[new_first], local[new_second] = left_id, right_id
        diagnostics['refined_pairs'].append((left_id, right_id, changed))
        refined_ids.update((left_id, right_id))
    return diagnostics

"""Refine Cellpose masks using calibrated, local 3D image evidence."""

import numpy as np
from scipy import ndimage as ndi

from src.memory import check_cancelled
from src.nuclear_interface import nuclear_edge_strength


def _slice_support(mask, local, pixels, spacing, reference, minimum_ratio):
    strong = np.zeros(len(mask), dtype=bool)
    weak = strong.copy()
    measured = strong.copy()
    for z, section in enumerate(mask):
        check_cancelled()
        if not section.any():
            continue
        distance = ndi.distance_transform_edt(~section, sampling=spacing[1:])
        shell = (distance >= .35) & (distance <= 1.5) & (local[z] == 0)
        if np.count_nonzero(shell) < 16:
            continue
        median, floor = reference[z]
        background = max(float(np.median(pixels[z][shell])), median)
        signal = float(np.median(pixels[z][section]))
        measured[z] = True
        strong[z] = signal - background > floor and signal >= minimum_ratio * background
        weak[z] = signal - background > .5 * floor and signal >= np.sqrt(minimum_ratio) * background

    # Bridge an isolated weak measurement only when supported on both sides.
    weak |= mask.any(axis=(1, 2)) & ~measured
    weak[1:-1] |= weak[:-2] & weak[2:] & mask[1:-1].any(axis=(1, 2))
    runs, count = ndi.label(weak)
    keep = np.zeros(len(mask), dtype=bool)
    min_planes = min(len(mask), max(2, int(np.ceil(.65 / spacing[0]))))
    for run in range(1, count + 1):
        member = runs == run
        if np.count_nonzero(strong & member) >= min_planes:
            keep |= member
    return keep if measured.any() else weak


def _coherent_volume(mask):
    """Remove small section islands without bridging disconnected cross-sections."""
    cleaned = mask.copy()
    for z, section in enumerate(mask):
        components, count = ndi.label(section, np.ones((3, 3)))
        if count <= 1:
            continue
        sizes = np.bincount(components.ravel())[1:]
        neighbors = np.zeros_like(section)
        if z:
            neighbors |= mask[z - 1]
        if z + 1 < len(mask):
            neighbors |= mask[z + 1]
        overlap = np.bincount(components[neighbors], minlength=count + 1)[1:]
        remove = (sizes < .2 * sizes.max()) & (overlap < .5 * sizes)
        cleaned[z] &= ~np.r_[False, remove][components]
    components, count = ndi.label(cleaned, np.ones((3, 3, 3)))
    if count > 1:
        largest = np.argmax(np.bincount(components.ravel())[1:]) + 1
        cleaned = components == largest
    return cleaned


def _edge_score(mask, edges):
    boundary = (mask ^ ndi.binary_erosion(mask))[1:-1, 1:-1, 1:-1]
    if not boundary.any():
        return 0.
    return float(np.mean(edges[1:-1, 1:-1, 1:-1][boundary]))


def _smooth_surface(mask, allowed, spacing, edges):
    # Negative values represent the interior. Bound the physical displacement
    # and keep acquisition faces and the ends of the supported Z interval fixed.
    signed = ndi.distance_transform_edt(~mask, sampling=spacing)
    signed -= ndi.distance_transform_edt(mask, sampling=spacing)
    smoothed = ndi.gaussian_filter(signed, .35 / spacing)
    movable = np.abs(signed) <= .55
    movable[[0, -1]] = False
    movable[:, [0, -1]] = False
    movable[:, :, [0, -1]] = False
    original_score = _edge_score(mask, edges)
    best = mask
    best_score = .90 * original_score
    for offset in (0., -.15, .15):
        proposal = np.where(movable, smoothed < offset, mask) & allowed
        score = _edge_score(proposal, edges)
        supported = (score >= best_score if offset == 0
                     else score > max(original_score, 1.05 * best_score))
        if proposal.any() and supported:
            best, best_score = proposal, score
    return best


def refine_nuclear_surfaces(labels, image, spacing, minimum_ratio, edge_crop=None):
    """Trim weak axial extensions and regularize each surviving instance in place."""
    spacing = np.asarray(spacing, dtype=float)
    pad = np.ceil(2. / spacing).astype(int)
    diagnostics = []
    # Frame-wide background guards against a dark stripe biasing the local shell.
    reference = []
    for plane, segmentation in zip(image, labels):
        sample = plane[::4, ::4]
        quiet = sample[segmentation[::4, ::4] == 0]
        if not quiet.size:
            quiet = sample.ravel()
        median = float(np.median(quiet))
        noise = float(np.median(np.abs(quiet.astype(float) - median)))
        reference.append((median, max(2.5 * noise, .05 * (np.percentile(sample, 95) - median))))

    for label_id, box in enumerate(ndi.find_objects(labels), 1):
        check_cancelled()
        if box is None:
            continue
        crop = tuple(slice(max(0, axis.start - amount), min(size, axis.stop + amount))
                     for axis, amount, size in zip(box, pad, labels.shape))
        local, pixels = labels[crop], image[crop]
        original = local == label_id
        keep = original.any(axis=(1, 2))
        if minimum_ratio:
            keep = _slice_support(original, local, pixels, spacing, reference[crop[0]], minimum_ratio)
        updated = _coherent_volume(original & keep[:, None, None])
        if updated.any():
            allowed = ((local == 0) | original) & keep[:, None, None]
            edges = edge_crop(crop) if edge_crop is not None else None
            if edges is None:
                edges = nuclear_edge_strength(pixels, spacing)
            updated = _coherent_volume(_smooth_surface(updated, allowed, spacing, edges))
        removed = int(np.count_nonzero(original & ~updated))
        added = int(np.count_nonzero(updated & ~original))
        if removed or added:
            diagnostics.append(dict(label_id=label_id, removed_voxels=removed, added_voxels=added,
                                    rejected=not updated.any()))
            local[original] = 0
            local[updated] = label_id
    return diagnostics

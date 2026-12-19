"""Segment dark nucleolar candidates on native Channel 2 and cache distances."""

from dataclasses import dataclass, field
import logging
from uuid import uuid4

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed

from src.foci_measurement import processed_to_native_center
from src.memory import DetectionCancelled, check_cancelled, report


NUCLEOLUS_CHANNEL = 2
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class NucleolusDistance:
    status: str
    nucleolus_id: int | None = None
    distance_um: float | None = None
    inside: bool | None = None


@dataclass
class NucleolusAnalysis:
    shape: tuple
    distances: dict = field(default_factory=dict)
    regions: list = field(default_factory=list)

    def boundary_layer_data(self):
        """Expose a single native-grid labels layer without densifying the stack."""
        import dask.array as da

        def render(block, block_info=None):
            location = np.asarray(block_info[None]['array-location'])
            start, stop = location.T
            output = np.zeros(block.shape, dtype=np.int32)
            for origin, labels, offset in self.regions:
                lo = np.maximum(start, origin)
                hi = np.minimum(stop, origin + labels.shape)
                if np.any(lo >= hi):
                    continue
                source = labels[_slices(lo - origin, hi - origin)]
                target = output[_slices(lo - start, hi - start)]
                np.add(source, offset, out=target, where=source > 0)
            return output

        return da.empty(self.shape, chunks=(1, 512, 512), dtype=np.uint8).map_blocks(
            render, name=f'nucleolus-labels-{uuid4().hex}', dtype=np.int32,
            meta=np.empty((0, 0, 0), dtype=np.int32))


def _slices(start, stop):
    return tuple(slice(a, b) for a, b in zip(start, stop))


def _masked_smooth(data, mask, sigma):
    weight = ndi.gaussian_filter(mask.astype(np.float32), sigma, mode='constant')
    smooth = ndi.gaussian_filter(data, sigma, mode='constant')
    np.divide(smooth, weight, out=smooth, where=mask)
    return smooth


def _local_background(data, mask, spacing):
    # Two box passes approximate Gaussian smoothing in linear time. Use a
    # shallower axial window so focal-plane intensity changes do not dominate.
    sigma_um = np.array((.65, 2., 2.))
    widths = 2 * np.maximum(1, np.rint(np.sqrt(1.5) * sigma_um / spacing).astype(int)) + 1
    weights = mask.astype(np.float32)
    baseline = data.copy()
    for _ in range(2):
        check_cancelled()
        ndi.uniform_filter(weights, widths, output=weights, mode='constant')
        ndi.uniform_filter(baseline, widths, output=baseline, mode='constant')
    np.divide(baseline, weights, out=baseline, where=mask)
    return baseline


def _seed_responses(data, nucleus, spacing):
    """Multiscale inverted DoG, with a shorter axial background window."""
    response = np.zeros(data.shape, dtype=np.float32)
    for radius in (.45, .85, 1.45):
        check_cancelled()
        narrow = _masked_smooth(data, nucleus, radius / spacing)
        wide_sigma = np.array((1.35, 1.9, 1.9)) * radius
        broad = _masked_smooth(data, nucleus, wide_sigma / spacing)
        contrast = (broad - narrow) / np.maximum(broad, 1e-6)
        np.maximum(response, contrast, out=response)
    return response


def _same_dark_interior(first, second, radius, other_radius, distance, spacing):
    length = np.linalg.norm((first - second) * spacing)
    if length < max(.75, .8 * (radius + other_radius)):
        return True
    samples = np.rint(np.linspace(first, second, int(np.ceil(length / .15)) + 1)).astype(int)
    smaller_radius = min(radius, other_radius)
    if np.min(distance[tuple(samples.T)]) >= .55 * smaller_radius:
        return True
    if length > 1.35 * (radius + other_radius):
        return False
    # Nearby peaks can share a substantial dark interior along a curved path.
    # Restrict the check to their neighborhood to avoid merging across rim tails.
    padding = np.ceil(smaller_radius / spacing).astype(int)
    low = np.maximum(0, np.minimum(first, second) - padding)
    high = np.minimum(distance.shape, np.maximum(first, second) + padding + 1)
    connected, _ = ndi.label(distance[_slices(low, high)] >= .35 * smaller_radius)
    return connected[tuple(first - low)] == connected[tuple(second - low)]


def _compact_centers(smooth, nucleus, cores, support, spacing, relative_noise):
    """Locate thick dark interiors independently of thin connections to the rim."""
    step = np.maximum(1, np.rint(.20 / spacing).astype(int))
    grid = tuple(slice(None, None, factor) for factor in step)
    coarse_spacing = spacing * step
    mask, dark_core = nucleus[grid], cores[grid]
    if not dark_core.any():
        return []
    # The native foreground is already smoothed before sampling to this grid.
    signal = smooth[grid].copy()
    coarse_data = np.where(mask, signal, 0)
    response = _seed_responses(coarse_data, mask, coarse_spacing)
    distance = ndi.distance_transform_edt(dark_core, sampling=coarse_spacing)
    # Dark structures connected to background still retain their inscribed radius.
    footprint = tuple(2 * np.maximum(1, np.ceil(.38 / coarse_spacing).astype(int)) + 1)
    maxima = (distance == ndi.maximum_filter(distance, size=footprint))
    points = np.argwhere(maxima & (distance >= .36) & (response >= .095))
    if not len(points):
        return []
    envelope = ndi.distance_transform_edt(mask, sampling=coarse_spacing)
    angles = np.arange(12) * (2 * np.pi / 12)
    directions = np.stack((np.sin(angles), np.cos(angles)), axis=1)
    selection = tuple(points.T)
    scores = distance[selection] * response[selection]
    candidates = []
    for index in np.argsort(-scores, kind='stable'):
        check_cancelled()
        if scores[index] < .12:
            break
        point = points[index]
        loc = tuple(point)
        radius = distance[loc]
        native = point * step
        # In noisier planes require a thicker or higher-contrast dark interior.
        noise = relative_noise[native[0]]
        if radius < min(.85, .36 + 4. * noise) or scores[index] < min(.20, .12 + .9 * noise):
            continue
        if min(native[0], len(nucleus) - 1 - native[0]) * spacing[0] < .30:
            continue
        if envelope[loc] < max(.28, .58 * radius):
            continue
        if any(_same_dark_interior(point, other, radius, size, distance, coarse_spacing)
               for other, size in candidates):
            continue
        # Require surrounding brighter nuclear material in most XY directions.
        # This allows one open side near the envelope while rejecting rim sheets.
        ring_radius = max(.7, 1.8 * radius)
        offsets = np.rint(directions * ring_radius / coarse_spacing[1:]).astype(int)
        ring = point[1:] + offsets
        valid = np.all((ring >= 0) & (ring < np.array(mask.shape[1:])), axis=1)
        ring = ring[valid]
        sample = (np.full(len(ring), point[0]), *ring.T)
        bright = mask[sample] & (signal[sample] > 1.28 * max(signal[loc], 1e-6))
        if np.count_nonzero(bright) < 7:
            continue
        if support[tuple(native)]:
            candidates.append((point, radius))
    return [(point * step, radius) for point, radius in candidates]


def _refine_dark_boundaries(image, nucleus, boundary, labels, spacing):
    """Recover a locally dark component and join basins sharing its interior."""
    radius = np.floor(.20 / spacing).astype(int)
    grid = np.ogrid[tuple(slice(-r, r + 1) for r in radius)]
    footprint = sum((axis * step) ** 2 for axis, step in zip(grid, spacing)) <= .20 ** 2
    counts = np.zeros(int(labels.max()) + 1, dtype=np.int64)
    for plane in labels:
        counts += np.bincount(plane.ravel(), minlength=len(counts))
    for index, box in enumerate(ndi.find_objects(labels), 1):
        check_cancelled()
        if box is None or not counts[index]:
            continue
        extent = np.array([axis.stop - axis.start for axis in box]) * spacing
        padding = np.ceil(np.clip(.55 * extent.max(), 1.8, 3.) / spacing).astype(int)
        crop = tuple(slice(max(0, s.start - p), min(n, s.stop + p))
                     for s, p, n in zip(box, padding, labels.shape))
        local = labels[crop]
        original = local == index
        mask = nucleus[crop]
        allowed = mask & ~boundary[crop]
        smooth = _masked_smooth(np.where(mask, image[crop], 0).astype(np.float32), mask, .20 / spacing)
        sample = smooth[mask]
        if np.ptp(sample) == 0:
            continue
        threshold = threshold_otsu(sample)
        dark, bright = sample[sample <= threshold], sample[sample > threshold]
        if bright.mean() - dark.mean() < .18 * max(bright.mean(), 1e-6):
            continue
        components, _ = ndi.label((smooth <= threshold) & allowed)
        overlap = np.bincount(components[original], minlength=2)
        overlap[0] = 0
        component = overlap.argmax()
        if overlap[component] < .65 * counts[index]:
            continue
        candidate = components == component
        touched, sizes = np.unique(local[candidate], return_counts=True)
        merge = touched[(touched != 0) & (sizes >= .8 * counts[touched])]
        owned = np.isin(local, np.r_[index, merge])
        if candidate.sum() > 2.5 * owned.sum():
            continue
        # Keep the crop's observed end slices and protect neighboring objects.
        closed = ndi.binary_closing(candidate, structure=footprint)
        candidate = ndi.binary_fill_holes(candidate | closed) & allowed
        candidate &= (local == 0) | owned
        # An artificial crop face cannot supply an observed contour.
        if any((part.start > 0 and np.take(candidate, 0, axis=axis).any())
               or (part.stop < labels.shape[axis] and np.take(candidate, -1, axis=axis).any())
               for axis, part in enumerate(crop)):
            continue
        if ndi.label(candidate)[1] != 1:
            continue
        # Joining is safe only when the affected basins are contained in this crop.
        if any(np.count_nonzero(local == other) != counts[other] for other in merge):
            continue
        local[owned] = 0
        local[candidate] = index
        counts[merge] = 0
        counts[index] = np.count_nonzero(candidate)
    kept = np.flatnonzero(counts[1:]) + 1
    mapping = np.zeros(len(counts), dtype=labels.dtype)
    mapping[kept] = np.arange(1, len(kept) + 1)
    for plane in labels:
        plane[:] = mapping[plane]


def segment_dark_regions(image, nucleus, spacing_um, *, acquisition_ends=(False, False)):
    """Return local IDs for interior dark regions in one native 3D nucleus crop."""
    spacing = np.asarray(spacing_um)
    labels = np.zeros(nucleus.shape, dtype=np.int32)
    interior = ndi.binary_erosion(nucleus)
    if not interior.any():
        return labels
    values = image[nucleus]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite Channel 2 intensities in nuclear crop')
    if values.min() == values.max():
        return labels
    del values
    data = np.where(nucleus, image, 0).astype(np.float32, copy=False)
    smooth = _masked_smooth(data, nucleus, .20 / spacing)
    p5, p95 = np.percentile(smooth[interior], [5, 95])
    if p95 <= p5:
        return labels
    background = _local_background(data, nucleus, spacing)
    dark = background - smooth
    support = np.zeros_like(nucleus)
    cores = np.zeros_like(nucleus)
    relative_noise = np.zeros(len(nucleus))
    for z, inner in enumerate(interior):
        check_cancelled()
        sample = inner if inner.any() else nucleus[z]
        if not sample.any():
            continue
        residual = data[z][sample] - smooth[z][sample]
        raw_noise = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        relative_noise[z] = raw_noise / max(float(np.median(background[z][sample])), 1e-6)
        # Relative contrast tolerates changes in fluorescence across Z. The
        # absolute noise floor prevents seeds in dim, nearly flat background.
        contrast_floor = .05 * (p95 - p5)
        support[z] = nucleus[z] & (dark[z] > .26 * background[z]) & (dark[z] > contrast_floor)
        cores[z] = nucleus[z] & (dark[z] > .45 * background[z])
        cores[z] &= dark[z] > max(1.5 * raw_noise, contrast_floor)

    # Keep broad, unambiguous cores as full markers. Use independently validated
    # DoG and distance peaks when a core is connected to the rim or crop end.
    core_labels, _ = ndi.label(cores)
    core_widths = 2 * np.floor(.30 / spacing).astype(int) + 1
    solid_cores = ndi.minimum_filter(cores, size=core_widths, mode='constant')
    rim_widths = 2 * np.ceil(.35 / spacing).astype(int) + 1
    away_from_rim = ndi.minimum_filter(nucleus, size=rim_widths, mode='constant')
    voxel_volume = np.prod(spacing)
    marker_id = 0
    for index, box in enumerate(ndi.find_objects(core_labels), 1):
        check_cancelled()
        if box[0].start == 0 or box[0].stop == nucleus.shape[0]:
            continue
        core = core_labels[box] == index
        core_size = np.count_nonzero(core)
        if core_size * voxel_volume < .10 or not np.any(core & solid_cores[box]):
            continue
        # Dark sheets along the nuclear rim and small texture peaks can look
        # like holes in one slice but lack a compact interior core in 3D.
        if np.count_nonzero(core & away_from_rim[box]) < .8 * core_size:
            continue
        marker_id += 1
        labels[box][core & interior[box]] = marker_id
    centers = _compact_centers(smooth, nucleus, cores, support, spacing, relative_noise)
    del core_labels, solid_cores, away_from_rim, data, smooth, cores
    for point, radius in centers:
        check_cancelled()
        loc = tuple(point)
        if not interior[loc] or labels[loc]:
            continue
        marker_id += 1
        half_width = np.ceil(.55 * radius / spacing).astype(int)
        low = np.maximum(0, point - half_width)
        high = np.minimum(nucleus.shape, point + half_width + 1)
        box = _slices(low, high)
        grid = np.ogrid[tuple(slice(a - center, b - center)
                              for a, b, center in zip(low, high, point))]
        ball = sum((axis * pitch) ** 2 for axis, pitch in zip(grid, spacing)) <= (.55 * radius) ** 2
        seed = ball & support[box] & interior[box] & (labels[box] == 0)
        labels[box][seed] = marker_id
    if not marker_id:
        return labels
    # Give the nuclear rim its own marker so weak connections to the rim
    # cannot claim a dark interior region as part of the nuclear background.
    rim_marker = marker_id + 1
    boundary = nucleus & ~interior
    # True acquisition end faces lack an observed exterior. Let the basin
    # reach those faces so that proximity can be reported as truncated.
    for z, clipped in zip((0, -1), acquisition_ends):
        if clipped:
            boundary[z] &= ~ndi.binary_erosion(nucleus[z])
    labels[support & boundary] = rim_marker
    np.maximum(background, 1e-6, out=background)
    np.divide(dark, background, out=dark, where=support)
    del background
    basins = watershed(-dark, labels, mask=support)
    labels.fill(0)
    next_id = 1
    for index, box in enumerate(ndi.find_objects(basins), 1):
        if index == rim_marker or box is None or box[0].stop - box[0].start < 2:
            continue
        region = basins[box] == index
        if region.sum() * voxel_volume < .2 or np.any(region & boundary[box]):
            continue
        # Fill enclosed unlabeled pockets in 3D. Keep openings to the
        # exterior and voxels assigned to other watershed regions.
        enclosed = ndi.binary_fill_holes(region) & (basins[box] == 0) & interior[box]
        region |= enclosed
        labels[box][region] = next_id
        next_id += 1
    _refine_dark_boundaries(image, nucleus, boundary, labels, spacing)
    return labels


def _read_crop(image, start, stop):
    crop = np.empty(stop - start, dtype=np.float32)
    yx = _slices(start[1:], stop[1:])
    for i, z in enumerate(range(start[0], stop[0])):
        check_cancelled()
        plane = image[(z, NUCLEOLUS_CHANNEL, *yx)]
        if hasattr(plane, 'compute'):
            plane = plane.compute(scheduler='synchronous')
        crop[i] = plane
    return crop


def measure_nucleolus_proximity(image, nucleus_labels, scale, trim, spacing_um, channel_candidates):
    shape = (image.shape[0], *image.shape[2:])
    analysis = NucleolusAnalysis(shape)
    by_nucleus = {}
    for channel, candidates in channel_candidates:
        for candidate in candidates:
            by_nucleus.setdefault(candidate.nucleus_id, []).append(((channel, candidate.focus_id), candidate))
    if image.shape[1] <= NUCLEOLUS_CHANNEL:
        analysis.distances.update((key, NucleolusDistance('channel_unavailable'))
                                  for group in by_nucleus.values() for key, _ in group)
        return analysis

    spacing = np.asarray(spacing_um)
    scale = np.asarray(scale)
    offset = np.array((trim, 0, 0))
    display_offset = 0
    boxes = ndi.find_objects(nucleus_labels)
    for nucleus_id, box in enumerate(boxes, 1):
        if box is None:
            continue
        report(f'Segmenting nucleoli in nucleus {nucleus_id}/{len(boxes)}')
        start = (np.array([part.start for part in box]) + offset) * scale
        stop = np.minimum((np.array([part.stop for part in box]) + offset) * scale, shape)
        axes = [np.arange(a, b) // step - shift
                for a, b, step, shift in zip(start, stop, scale, offset)]
        group = by_nucleus.get(nucleus_id, ())
        try:
            mask = nucleus_labels[np.ix_(*axes)] == nucleus_id
            acquisition_ends = (start[0] == trim * scale[0],
                                stop[0] == min(shape[0], (nucleus_labels.shape[0] + trim) * scale[0]))
            labels = segment_dark_regions(_read_crop(image, start, stop), mask, spacing,
                                          acquisition_ends=acquisition_ends)
            count = int(labels.max())
            truncated = {int(region_id) for z, clipped in zip((0, -1), acquisition_ends)
                         if clipped for region_id in np.unique(labels[z]) if region_id}
            if count and group:
                # Include interfaces between adjacent watershed labels as each region's boundary.
                boundary = ((ndi.minimum_filter(labels, size=3) != labels) |
                            (ndi.maximum_filter(labels, size=3) != labels)) & (labels > 0)
                points = np.argwhere(boundary)
                tree = cKDTree(points * spacing)
            for key, candidate in group:
                record = NucleolusDistance('no_region')
                if count:
                    center = processed_to_native_center(candidate.blob[:3], scale, trim) - start
                    voxel = np.floor(center + .5).astype(int)
                    inside_id = (int(labels[tuple(voxel)])
                                 if np.all((voxel >= 0) & (voxel < labels.shape)) else 0)
                    if inside_id:
                        record = NucleolusDistance('truncated' if inside_id in truncated else 'ok',
                                                   inside_id, 0., True)
                    else:
                        distance, index = tree.query(center * spacing)
                        region_id = int(labels[tuple(points[index])])
                        record = NucleolusDistance('truncated' if region_id in truncated else 'ok', region_id,
                                                   float(distance), False)
                analysis.distances[key] = record
            if count:
                footprint = labels > 0
                occupied = [np.flatnonzero(footprint.any(axis=other_axes))
                            for other_axes in ((1, 2), (0, 2), (0, 1))]
                lo = np.array([axis[0] for axis in occupied])
                hi = np.array([axis[-1] + 1 for axis in occupied])
                analysis.regions.append((start + lo, labels[_slices(lo, hi)].copy(), display_offset))
                display_offset += count
        except DetectionCancelled:
            raise
        except Exception:
            LOGGER.exception('Nucleolus analysis failed for nucleus %s', nucleus_id)
            analysis.distances.update((key, NucleolusDistance('segmentation_failed')) for key, _ in group)
    return analysis

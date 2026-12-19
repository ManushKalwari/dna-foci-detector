import os
import traceback
import signal
from dataclasses import dataclass
from threading import Event
from pathlib import Path
from typing import Sequence

os.environ.setdefault('QT_API', 'pyside6')

import napari
import numpy as np
from napari.qt import get_qapp
from napari.qt.threading import thread_worker, FunctionWorker
from napari.utils.notifications import show_info, show_error, show_warning
from qtpy.QtCore import QObject, QSignalBlocker, Qt, Signal, QTimer
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel,
    QVBoxLayout, QTextEdit, QWidget, QPushButton, QFileDialog,
)

from src.controls import DetectionControls
from src.obsidian import FloatingControls, PreviewControls, load_inter, register_obsidian, style_chrome
from src.spot_detector import run_detection
from src.foci_measurement import focus_numbers_within_nuclei
from src.spot_selection import (
    SpotSearchSettings, apply_spot_selection, apply_secondary_selection,
    accepted_candidates, refresh_colocalization, selection_warnings,
    candidate_analysis_record,
)
from src.spatial_analysis import size_bin_definitions
from src.utils import (
    save_counts_csv, save_focus_measurements_csv, save_size_bin_counts_csv,
    save_spatial_analysis_csv, save_colocalization_csv, save_nucleolus_proximity_csv,
    SUPPORTED_IMAGE_EXTENSIONS, lazy_stack, image_voxel_size_um, open_image,
    image_channel_labels,
)
from src.memory import DetectionCancelled, ImageWorkspace, check_cancelled, using_workspace
from src.cellpose_backend import segmentation_session
from src.preview import prepare_3d_preview


# Create the Qt application before decorators construct widgets.
qt_app = get_qapp()
state = {}


class ProgressSignals(QObject):
    status = Signal(str)


progress_signals = ProgressSignals()


@dataclass
class BatchOutcome:
    results: list
    failures: list


@dataclass
class ChannelPreview:
    path: Path
    image: object
    labels: tuple
    limits: tuple
    workspace: ImageWorkspace


def mask_needs_review(result):
    diagnostics = getattr(result, 'segmentation_diagnostics', None) or {}
    return bool(diagnostics.get('mask_review_required') or diagnostics.get('diameter_clamped_for_memory'))


class DetectionWorker(FunctionWorker):
    """Honor Napari's shutdown/cancel request inside the detection pipeline."""
    def __init__(self, function, *args, **kwargs):
        self.cancel_event = kwargs.setdefault('cancel_event', Event())
        super().__init__(function, *args, **kwargs)

    def quit(self):
        self.cancel_event.set()
        super().quit()


@thread_worker(progress=True, ignore_errors=True, worker_class=DetectionWorker)
@segmentation_session()
def run_batch_detection(file_paths, cancel_event,
                        voxel_size_overrides=None, segmentation_settings=None, spot_search_settings=None,
                        spot_size_limits=None, channel_settings=None,
                        colocalization_cutoff_um=None, nucleolus_enabled=False):
    results = []
    failures = []
    voxel_size_overrides = voxel_size_overrides or {}
    segmentation_settings = dict(segmentation_settings or {})
    segmentation_settings["backend"] = "cellpose"
    for i, file_path in enumerate(file_paths):
        def progress(message):
            if cancel_event.is_set():
                raise DetectionCancelled('Detection cancelled.')
            progress_signals.status.emit(
                f"File {i + 1}/{len(file_paths)} ({Path(file_path).name}): {message}")
        try:
            progress('Starting detection')
            nuclear, primary, secondary = (
                channel_settings[Path(file_path).resolve()] if channel_settings is not None
                else (2, 1, None))
            result = run_detection(str(file_path), progress_callback=progress,
                                   cancel_event=cancel_event,
                                   smart_downsample=True,
                                   segmentation_settings=segmentation_settings,
                                   spot_search_settings=spot_search_settings,
                                   spot_size_limits=spot_size_limits,
                                   roi_channel=nuclear, spot_channel=primary,
                                   secondary_spot_channel=secondary,
                                   colocalization_cutoff_um=colocalization_cutoff_um,
                                   nucleolus_enabled=nucleolus_enabled,
                                   voxel_size_override_um_zyx=voxel_size_overrides.get(
                                       str(Path(file_path).resolve())))
        except DetectionCancelled:
            # Normal cancellation is not a detection failure or a Qt error.
            return None
        except Exception as error:
            if cancel_event.is_set():
                return None
            reason = f"{type(error).__name__}: {error}"
            failures.append((str(Path(file_path).resolve()), reason))
            traceback.print_exception(type(error), error, error.__traceback__)
            progress(f"Skipped: {reason}")
            continue
        results.append(result)
    return BatchOutcome(results, failures)


def _native_points(blobs, result):
    points = np.asarray(blobs, dtype=float).reshape(-1, 4)[:, :3].copy()
    points[:, 0] += getattr(result, 'trimmed_z_planes', 0)
    scale = np.asarray(getattr(result, 'processing_scale_zyx', (1, 1, 1)))
    return (points + .5) * scale - .5


def _candidate_features(candidates, settings=None, matched_ids=()):
    names = ('focus_id', 'nucleus_id', 'watershed_volume_um3',
             'watershed_equivalent_diameter_um', 'gaussian_fwhm_z_um',
             'gaussian_fwhm_y_um', 'gaussian_fwhm_x_um', 'gaussian_halfmax_volume_um3',
             'gaussian_fit_r2', 'measurement_status', 'qc_flags')
    features = {name: [c.measurement.get(name) for c in candidates] for name in names}
    features['candidate_id'] = [c.focus_id for c in candidates]
    features['focus_id'] = list(focus_numbers_within_nuclei(c.nucleus_id for c in candidates))
    features['typical_xy_width_um'] = [c.width_um for c in candidates]
    if settings is not None:
        matched_ids = set(matched_ids)
        records = [candidate_analysis_record(
            candidate, settings.size_cutoffs_um3, settings.envelope_cutoff_um)
            for candidate in candidates]
        for name in ('size_bin', 'nuclear_envelope_distance_um', 'near_nuclear_envelope'):
            features[name] = [record.get(name) for record in records]
        features['colocalized'] = [candidate.focus_id in matched_ids
                                   for candidate in candidates]
    return features


def current_size_limits():
    return controls.size_limits()


def current_search_settings():
    return controls.search_settings()


def current_spatial_settings():
    return controls.spatial_settings()


def refresh_controls():
    previews = state.get('channel_previews', ())
    busy = bool(state.get('busy'))
    floating_controls.set_busy(busy, detecting=busy and state.get('channel_worker') is None)
    roles = state.get('channel_roles', {})
    channel_error = ''
    if not state.get('busy'):
        for preview in previews:
            nuclear, primary, secondary = roles[preview.path]
            if nuclear is None or primary is None:
                channel_error = f'Choose nuclear and primary foci channels for {preview.path.name}.'
                break
            if nuclear == primary or secondary in (nuclear, primary):
                channel_error = f'Choose distinct channels for {preview.path.name}.'
                break
    changed = ('completed_channels' in state and roles != state['completed_channels'])
    valid = controls.refresh_state(state.get('completed_search'), state.get('completed_channels'),
                                  bool(state.get('results')),
                                  state.get('busy', False),
                                  preview_loading=state.get('preview_worker') is not None,
                                  preview_open=state.get('preview_viewer') is not None,
                                  channel_error=channel_error, has_inputs=bool(previews),
                                  channels_changed=changed,
                                  nucleolus_changed=('completed_nucleolus' in state and
                                                     controls.measure_nucleolus.isChecked() !=
                                                     state['completed_nucleolus']))
    if state.get('showing_channel_preview'):
        controls.preview_button.setEnabled(False)
        controls.review_channels.hide()
    return valid


def spot_controls_changed(*_):
    refresh_controls()


def channel_roles_changed(*_):
    path = controls.preview_file.currentData()
    if path in state.get('channel_roles', {}):
        state['channel_roles'][path] = controls.channel_settings()
    refresh_controls()


def update_selection_report():
    results = state.get('results', [])
    lines = [state.get('batch_report_base', '')]
    if results:
        lines.append('\nSpots after watershed-volume filtering:')
    for result in results:
        if getattr(result, 'spot_candidates', None) is None:
            continue
        statuses = result.spot_selection.statuses
        minimum = result.spot_selection.limits.min_volume_um3
        rule = f'volume > {minimum:g} µm³' if minimum is not None else 'volume filter off'
        lines.append(f'{result.file_stem}: {statuses.count("accepted")} counted / '
                     f'{len(statuses)} detected; {rule}; '
                     f'{statuses.count("below_volume_limit")} below or equal to limit; '
                     f'{statuses.count("volume_unavailable")} without valid volume.')
        lines.append('  ' + ', '.join(f'nucleus {i}: {count} spots'
                                     for i, count in result.nucleus_counts.items()))
        settings = current_spatial_settings()
        accepted = accepted_candidates(result)
        for nucleus_id in sorted(result.nucleus_counts):
            nucleus_candidates = [candidate for candidate in result.spot_candidates
                                  if candidate.nucleus_id == nucleus_id]
            bin_parts = []
            for _, lower, upper, label in size_bin_definitions(settings.size_cutoffs_um3):
                count = 0
                for candidate in nucleus_candidates:
                    volume = candidate.measurement.get('watershed_volume_um3')
                    if volume is None or not np.isfinite(volume) or volume <= 0:
                        continue
                    if (lower is None or volume > lower) and (upper is None or volume <= upper):
                        count += 1
                bin_parts.append(f'{label}: {count}')
            lines.append(f'  nucleus {nucleus_id} size bins: ' + '; '.join(bin_parts))
        envelope_near = sum(
            candidate_analysis_record(candidate, settings.size_cutoffs_um3,
                                      settings.envelope_cutoff_um)['near_nuclear_envelope'] is True
            for candidate in accepted)
        lines.append(f'  near nuclear envelope: {envelope_near}')
        if getattr(result, 'secondary_spot_channel', None) is not None:
            secondary = accepted_candidates(result, secondary=True)
            lines.append(f'  channel {result.secondary_spot_channel}: {len(secondary)} counted; '
                         f'{len(getattr(result, "colocalization_matches", None) or [])} '
                         'one-to-one colocalized pairs')
        searched = result.spot_search_diagnostics.get('searched_width_um')
        if searched and searched[0] is not None:
            lines.append(f'  Completed approximate search: {searched[0]:.3g} to {searched[1]:.3g} µm')
        consolidation = result.spot_search_diagnostics.get('z_consolidation', {})
        if consolidation.get('enabled'):
            lines.append(f'  Cross-Z consolidation: {consolidation["removed_count"]} repeated peaks removed '
                         f'before measurement ({consolidation["input_candidates"]} to '
                         f'{consolidation["retained_candidates"]} candidate centers).')
        lines.extend('  ' + message for message in selection_warnings(result))
    batch_report.setPlainText('\n'.join(lines).strip())


def update_spot_selection(*_):
    refresh_controls()
    try:
        limits = current_size_limits()
    except ValueError:
        refresh_controls()
        return
    results = state.get('results', [])
    try:
        spatial = current_spatial_settings()
    except ValueError:
        refresh_controls()
        return
    for result in results:
        if getattr(result, 'spot_candidates', None) is not None:
            apply_spot_selection(result, limits)
            apply_secondary_selection(result, limits)
            refresh_colocalization(result, spatial.colocalization_cutoff_um)
    if not results:
        return
    result = results[-1]
    candidates = getattr(result, 'spot_candidates', None)
    if candidates is None:
        return
    for status, key in (('accepted', 'accepted_layer'), ('size_uncertain', 'uncertain_layer')):
        selected = [c for c, value in zip(candidates, result.spot_selection.statuses)
                    if status == 'accepted' and value == 'accepted']
        layer = state.get(key)
        if layer is not None:
            layer.data = _native_points([c.blob for c in selected], result)
            matched = {match['primary_candidate_id'] for match in
                       (getattr(result, 'colocalization_matches', None) or [])}
            layer.features = _candidate_features(selected, spatial, matched)
    secondary_layer = state.get('secondary_layer')
    if secondary_layer is not None:
        secondary = accepted_candidates(result, secondary=True)
        secondary_layer.data = _native_points([candidate.blob for candidate in secondary], result)
        matched = {match['secondary_candidate_id'] for match in
                   (getattr(result, 'colocalization_matches', None) or [])}
        secondary_layer.features = _candidate_features(secondary, spatial, matched)
    accepted = len(result.blobs_filtered)
    controls.counts.setText(f'{result.file_stem}: {accepted} counted / {len(candidates)} detected.')
    controls.counts.show()
    viewer.text_overlay.text = (f'{result.file_stem}: {accepted} counted / {len(candidates)} detected across Z\n'
                               'Use the Z slider to inspect other slices')
    viewer.status = f'{result.file_stem}: {accepted} counted / {len(candidates)} detected'
    update_3d_spots()
    update_selection_report()


def update_display_view(*_):
    selection = controls.stain_view.currentText()
    for role, image, spots in state.get('stain_layers', []):
        visible = selection in ('Both', role)
        if image is not None:
            image.visible = visible
        spots.visible = visible and controls.show_spots.isChecked()
    boundary = state.get('boundary_layer')
    if boundary is not None:
        boundary.visible = controls.show_boundary.isChecked()


@thread_worker(ignore_errors=True, worker_class=DetectionWorker)
def build_3d_preview(result, cancel_event):
    return prepare_3d_preview(result, cancel_event)


def update_3d_spots():
    preview = state.get('preview_viewer')
    result = state.get('preview_source')
    layer = state.get('preview_spots')
    if preview is None or result is None or layer is None:
        return
    candidates = getattr(result, 'spot_candidates', None)
    if candidates is not None:
        selected = [c for c, status in zip(candidates, result.spot_selection.statuses)
                    if status == 'accepted']
        points = _native_points([c.blob for c in selected], result)
        features = _candidate_features(selected)
    else:
        points = _native_points(result.blobs_filtered, result)
        features = {'focus_id': np.arange(1, len(points) + 1)}
    layer.data = points * np.asarray(result.voxel_size_um_zyx)
    layer.features = features
    shell = state.get('preview_shell')
    if shell is not None:
        shell.set_count(len(points))


def close_3d_preview():
    worker = state.pop('preview_worker', None)
    if worker is not None:
        worker.quit()
    preview = state.pop('preview_viewer', None)
    state.pop('preview_shell', None)
    state.pop('preview_spots', None)
    state.pop('preview_source', None)
    if preview is not None:
        try:
            preview.close()
        except RuntimeError:
            pass
    try:
        refresh_controls()
        main_window = getattr(viewer.window, '_qt_window', None)
        if main_window is not None:
            main_window.raise_()
            main_window.activateWindow()
    except RuntimeError:
        pass


def toggle_3d_preview():
    if state.get('preview_viewer') is not None:
        close_3d_preview()
        return
    if state.get('busy') or state.get('preview_worker') is not None or not state.get('results'):
        return
    result = state['results'][-1]
    worker = build_3d_preview(result, cancel_event=Event())
    state['preview_worker'] = worker
    refresh_controls()
    viewer.status = 'Preparing the processed 3D preview...'

    def on_ready(data):
        if (worker.cancel_event.is_set() or not state.get('results')
                or state['results'][-1] is not result):
            return
        preview = None
        try:
            preview = napari.Viewer(title=f'{result.file_stem}: 3D preview · Foci Detection',
                                    ndisplay=3, show=False,
                                    axis_labels=('Z (µm)', 'Y (µm)', 'X (µm)'))
            preview.theme = 'obsidian'
            style_chrome(preview)
            state['preview_viewer'] = preview
            state['preview_source'] = result
            preview.add_image(data.nuclei, name='Nuclei (3D preview)', colormap='green',
                              contrast_limits=(0., 1.), rendering='mip', blending='additive',
                              scale=data.spacing_um, translate=data.origin_um)
            preview.add_image(data.foci, name='Foci (3D preview)', colormap='magenta',
                              contrast_limits=result.processed_foci_limits or (0., 1.),
                              rendering='mip', blending='additive',
                              scale=data.spacing_um, translate=data.origin_um)
            preview.add_labels(data.labels, name='Nuclear masks (3D preview)', opacity=.08,
                               scale=data.spacing_um, translate=data.origin_um)
            state['preview_spots'] = preview.add_points(
                np.empty((0, 3)), ndim=3, name='Counted spots', size=.25,
                face_color='red', border_color='white', canvas_size_limits=(5, 15),
                features={'focus_id': np.empty(0, dtype=int)},
                text={'string': '   {focus_id:.0f}', 'color': 'white', 'size': 12})
            preview.scale_bar.visible = True
            preview.scale_bar.unit = 'um'
            preview.reset_view()

            def on_closed(*_):
                if state.get('preview_viewer') is preview:
                    state.pop('preview_viewer', None)
                    state.pop('preview_shell', None)
                    state.pop('preview_spots', None)
                    state.pop('preview_source', None)
                    try:
                        refresh_controls()
                    except RuntimeError:
                        pass
            preview_window = getattr(preview.window, '_qt_window', None)
            if isinstance(preview_window, QWidget):
                preview_window.destroyed.connect(on_closed)
            preview.show()
            state['preview_shell'] = PreviewControls(preview, close_3d_preview)
            update_3d_spots()
        except Exception as error:
            close_3d_preview()
            show_error(f'Could not open 3D preview: {error}')

    def on_error(error):
        if not worker.cancel_event.is_set():
            show_error(f'Could not prepare 3D preview: {error}')

    def on_finished():
        if state.get('preview_worker') is worker:
            state.pop('preview_worker', None)
            try:
                refresh_controls()
            except RuntimeError:
                pass

    worker.returned.connect(on_ready)
    worker.errored.connect(on_error)
    worker.finished.connect(on_finished)
    worker.start()


def show_results(results):
    state['showing_channel_preview'] = False
    state.pop('input_layers', None)
    close_3d_preview()
    # Clear old layers before releasing their disk mappings.
    viewer.layers.clear()
    state['results'] = results
    last = results[-1]
    scale = np.asarray(getattr(last, 'processing_scale_zyx', (1, 1, 1)), dtype=float)
    trim = getattr(last, 'trimmed_z_planes', 0)
    translate = (scale - 1) / 2 + np.array([trim, 0, 0]) * scale
    transform = dict(scale=tuple(scale), translate=tuple(translate))
    primary = getattr(last, 'spot_channel', 1)
    secondary = getattr(last, 'secondary_spot_channel', None)
    processed_channels = {channel for channel, attr in (
        (primary, 'processed_foci'), (secondary, 'processed_secondary_foci'))
        if channel is not None and getattr(last, attr, None) is not None}
    image = getattr(last, 'img', None)
    if image is not None:
        source = getattr(last, 'file_path', None)
        labels = next((preview.labels for preview in state.get('channel_previews', ())
                       if source is not None and preview.path == Path(source).resolve()), ())
        limits = getattr(last, 'contrast_limits', None)
        for channel in range(image.shape[1]):
            if channel in processed_channels:
                continue
            viewer.add_image(lazy_stack(image[:, channel], last._workspace),
                             name=labels[channel] if channel < len(labels) else f'Channel {channel}',
                             colormap='gray', visible=False,
                             contrast_limits=limits[channel] if limits is not None else None)
    state['boundary_layer'] = viewer.add_labels(
        lazy_stack(last.roi_labels_3d, last._workspace),
        name='Nuclear boundary', opacity=.6, **transform)
    state['boundary_layer'].contour = 3
    nucleoli = getattr(last, 'nucleolus_analysis', None)
    if nucleoli is not None and nucleoli.regions:
        boundary = viewer.add_labels(nucleoli.boundary_layer_data(),
                                     name='Nucleolus boundaries', opacity=.8)
        boundary.contour = 7
    state['stain_layers'] = []
    state.pop('uncertain_layer', None)
    state.pop('secondary_layer', None)
    for role, channel, attr, key, color in (
        ('Primary', primary, 'processed_foci', 'accepted_layer', 'magenta'),
        ('Secondary', secondary, 'processed_secondary_foci', 'secondary_layer', 'cyan'),
    ):
        if channel is None:
            continue
        name = f'Channel {channel}'
        stack = getattr(last, attr, None)
        image = None
        if stack is not None:
            image = viewer.add_image(
                lazy_stack(stack, last._workspace), name=name, colormap=color,
                contrast_limits=(0., 1.), rendering='mip', blending='additive', **transform)
        spots = viewer.add_points(
            np.empty((0, 3)), name=f'{name} spots', size=10, face_color=color,
            border_color='white', border_width=.1, canvas_size_limits=(10, 30),
            out_of_slice_display=False, ndim=3,
            features={'focus_id': np.empty(0, dtype=int)},
            text={'string': '   {focus_id:.0f}', 'color': 'white', 'size': 12,
                  'anchor': 'upper_left', 'scaling': False, 'visible': True})
        state[key] = spots
        state['stain_layers'].append((role, image, spots))
    controls.set_secondary_view_available(secondary is not None)
    if getattr(last, 'spot_candidates', None) is not None:
        update_spot_selection()
    else:
        state['accepted_layer'].data = _native_points(last.blobs_filtered, last)
        measurements = getattr(last, 'focus_measurements', None) or []
        if len(measurements) == len(last.blobs_filtered):
            records = [m.to_record() for m in measurements]
            names = ('focus_id', 'nucleus_id', 'watershed_volume_um3')
            features = {name: [r.get(name) for r in records] for name in names}
            features['focus_id'] = list(focus_numbers_within_nuclei(r['nucleus_id'] for r in records))
            state['accepted_layer'].features = features
        else:
            state['accepted_layer'].features = {
                'focus_id': np.arange(1, len(last.blobs_filtered) + 1, dtype=int)}
        viewer.text_overlay.text = f'{last.file_stem}: {len(last.blobs_filtered)} spots across all Z slices'
    update_display_view()
    points = state['accepted_layer'].data
    if len(points):
        slices, counts = np.unique(points[:, 0], return_counts=True)
        initial_z = float(slices[np.argmax(counts)])
    else:
        initial_z = last.img.shape[0] // 2
    viewer.dims.set_point(0, initial_z)


def request_voxel_size(file_path):
    """Ask for physical spacing only when a file has no usable metadata."""
    dialog = QDialog(viewer.window._qt_window)
    dialog.setWindowTitle('Missing voxel-size metadata')
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel(
        f'{Path(file_path).name} does not contain valid physical voxel sizes.\n'
        'Enter the Z, Y, and X size of one voxel in micrometres.'
    ))
    form = QFormLayout()
    fields = []
    for axis in 'ZYX':
        field = QDoubleSpinBox()
        field.setDecimals(6)
        field.setRange(0.0, 1000.0)
        field.setSingleStep(0.01)
        field.setSpecialValueText('Required')
        form.addRow(f'Voxel {axis} (µm)', field)
        fields.append(field)
    layout.addLayout(form)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    ok_button = buttons.button(QDialogButtonBox.Ok)
    ok_button.setEnabled(False)

    def update_ok_button():
        ok_button.setEnabled(all(field.value() > 0 for field in fields))

    for field in fields:
        field.valueChanged.connect(update_ok_button)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if dialog.exec() != QDialog.Accepted:
        return None
    return tuple(field.value() for field in fields)


def collect_voxel_size_overrides(paths):
    """Return per-file manual calibration, or None when the user cancels."""
    overrides = {}
    for file_path in paths:
        try:
            spacing = image_voxel_size_um(file_path)
        except Exception:
            # Let the worker report unreadable files and continue the batch.
            continue
        if spacing is None:
            manual = request_voxel_size(file_path)
            if manual is None:
                return None
            overrides[str(Path(file_path).resolve())] = manual
    return overrides


def start_detection(paths, segmentation_settings=None, spot_search_settings=None):
    if state.get("busy"):
        show_info("Detection is already running. See the status bar for progress.")
        return
    if not paths:
        show_info("Please select LSM or CZI files.")
        return
    unsupported = [str(p) for p in paths
                   if Path(p).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS]
    if unsupported:
        show_error(f"Unsupported file type: {unsupported[0]}")
        return
    if not refresh_controls():
        return
    try:
        search = (SpotSearchSettings(**spot_search_settings) if isinstance(spot_search_settings, dict)
                  else spot_search_settings or current_search_settings())
        segmentation_settings = dict(segmentation_settings or controls.segmentation_settings())
        segmentation_settings["backend"] = "cellpose"
        channels = state.get('channel_roles')
        channels = dict(channels) if channels else None
        spatial = current_spatial_settings()
        nucleolus_enabled = controls.measure_nucleolus.isChecked()
    except ValueError as error:
        show_error(str(error))
        return
    voxel_size_overrides = collect_voxel_size_overrides(paths)
    if voxel_size_overrides is None:
        show_info('Detection cancelled: voxel-size calibration was not provided.')
        return
    state["busy"] = True
    close_3d_preview()
    file_button.setEnabled(False)
    settings_dock.hide()
    refresh_controls()
    viewer.status = f"Processing {len(paths)} file(s)..."
    cancel_event = Event()
    state['cancel_event'] = cancel_event
    worker = run_batch_detection(paths, cancel_event=cancel_event,
                                 segmentation_settings=segmentation_settings,
                                 spot_search_settings=search,
                                 spot_size_limits=current_size_limits(),
                                 channel_settings=channels,
                                 colocalization_cutoff_um=spatial.colocalization_cutoff_um,
                                 nucleolus_enabled=nucleolus_enabled,
                                 voxel_size_overrides=voxel_size_overrides)
    state["worker"] = worker

    def on_done(outcome):
        if cancel_event.is_set() or outcome is None:
            return
        try:
            state['failures'] = outcome.failures
            if outcome.results:
                state['completed_search'] = search
                state['completed_channels'] = channels
                state['completed_nucleolus'] = nucleolus_enabled
                show_results(outcome.results)
            else:
                viewer.layers.clear()
                state.pop('stain_layers', None)
                state.pop('boundary_layer', None)
                state.pop('secondary_layer', None)
                controls.set_secondary_view_available(False)
                state.pop('accepted_layer', None)
                state.pop('uncertain_layer', None)
                state.pop('results', None)
                state.pop('completed_search', None)
                state.pop('completed_channels', None)
                controls.counts.setText('No images processed successfully.')
                controls.counts.show()
                viewer.text_overlay.text = 'No images processed successfully. See Batch report.'
                if state.get('channel_previews'):
                    show_channel_preview()
            summary = (f"Batch complete: {len(outcome.results)}/{len(paths)} images processed; "
                       f"{len(outcome.failures)} skipped.")
            reviews = [result for result in outcome.results
                       if mask_needs_review(result)]
            if reviews:
                summary += f' {len(reviews)} mask(s) need review.'
            details = [summary]
            for result in outcome.results:
                diagnostics = getattr(result, 'segmentation_diagnostics', None)
                if diagnostics:
                    details.append(
                        f"{result.file_stem}: {result.nucleus_count} nuclei, "
                        f"Cellpose {diagnostics['model']} ({diagnostics.get('mode', '3d')}), "
                        f"diameter {diagnostics['diameter_um']:.1f} µm, "
                        f"{diagnostics['total_seconds']:.1f} s, "
                        f"helper peak {diagnostics['helper_peak_memory_bytes']/1024**3:.2f} GiB")
                    removed = diagnostics.get('rejected_small_instances', [])
                    if removed:
                        details.append(f"  Excluded {len(removed)} small objects below "
                                       f"{diagnostics['min_volume_um3']:g} µm³: " +
                                       ', '.join(f"{item['volume_um3']:.1f} µm³" for item in removed))
                    unsupported = diagnostics.get('rejected_low_support_instances', [])
                    if unsupported:
                        details.append(f'  Excluded {len(unsupported)} masks without sufficient local nuclear signal.')
                    if diagnostics.get('diameter_clamped_for_memory'):
                        details.append('  Review mask: the automatic diameter was increased to '
                                       'keep CPU inference within the memory budget.')
                    if diagnostics.get('signal_support_unavailable'):
                        details.append('  Review mask: local background was unavailable for some instances.')
                    interfaces = diagnostics.get('nuclear_interfaces', {})
                    if interfaces.get('flagged_pairs'):
                        details.append(
                            f"  Nuclear interfaces: {interfaces['flagged_pairs']} concave contacts checked, "
                            f"{len(interfaces['refined_pairs'])} refined.")
            if outcome.failures:
                details.append('\nSkipped files:')
                details.extend(f"{path}\n  {reason}" for path, reason in outcome.failures)
            state['batch_report_base'] = '\n'.join(details)
            update_selection_report()
            refresh_controls()
            viewer.status = summary
            if not outcome.results:
                show_error(summary + '\nSee Batch report for filenames and reasons.')
            elif outcome.failures or reviews:
                show_warning(summary + '\nSee Batch report for filenames and reasons.')
            else:
                show_info(summary)
        except Exception as error:
            on_error(error)

    def on_error(error):
        if cancel_event.is_set():
            return
        viewer.status = "Detection failed"
        traceback.print_exception(type(error), error, error.__traceback__)
        show_error(f"Detection failed: {error}")

    def on_finished():
        state["busy"] = False
        try:
            file_button.setEnabled(True)
            refresh_controls()
        except RuntimeError:
            pass  # The widget may already have been deleted during shutdown.
        state.pop("worker", None)

    worker.returned.connect(on_done)
    worker.errored.connect(on_error)
    worker.finished.connect(on_finished)
    worker.start()


@thread_worker(ignore_errors=True, worker_class=DetectionWorker)
def load_channel_previews(paths, cancel_event):
    previews, failures = [], []
    for path in paths:
        workspace = ImageWorkspace()
        workspace.cancel_event = cancel_event
        try:
            with using_workspace(workspace):
                check_cancelled()
                image = open_image(path)
                labels = image_channel_labels(path, image.shape[1])
                limits = []
                stride = max(1, max(image.shape[-2:]) // 256)
                for channel in range(image.shape[1]):
                    check_cancelled()
                    plane = image[image.shape[0] // 2, channel, ::stride, ::stride]
                    if hasattr(plane, 'compute'):
                        plane = plane.compute(scheduler='synchronous')
                    values = np.asarray(plane)
                    values = values[np.isfinite(values)]
                    low, high = np.percentile(values, (1, 99.8)) if values.size else (0., 1.)
                    limits.append((float(low), float(high if high > low else low + 1)))
            previews.append(ChannelPreview(path, image, labels, tuple(limits), workspace))
        except DetectionCancelled:
            workspace.close()
            return [], []
        except Exception as error:
            workspace.close()
            failures.append(f'{path.name}: {error}')
    return previews, failures


def show_selected_input_channel(event):
    layers = state.get('input_layers', ())
    selected = event.value
    if not any(layer is selected for layer in layers):
        return
    for layer in layers:
        layer.visible = layer is selected
    viewer.status = f'Previewing {selected.name}'


def show_channel_preview(*_):
    index = controls.preview_file.currentIndex()
    previews = state.get('channel_previews', ())
    if not 0 <= index < len(previews):
        return
    preview = previews[index]
    state['showing_channel_preview'] = True
    close_3d_preview()
    state.pop('input_layers', None)
    viewer.layers.clear()
    for key in ('stain_layers', 'boundary_layer', 'accepted_layer', 'secondary_layer'):
        state.pop(key, None)
    controls.set_secondary_view_available(False)
    controls.set_channels(preview.labels, state['channel_roles'][preview.path])
    state['input_layers'] = [
        viewer.add_image(lazy_stack(preview.image[:, channel], preview.workspace),
                         name=label, colormap='gray', visible=channel == 0,
                         contrast_limits=preview.limits[channel])
        for channel, label in enumerate(preview.labels)
    ]
    if state['input_layers']:
        viewer.layers.selection.active = state['input_layers'][0]
    viewer.dims.set_point(0, preview.image.shape[0] // 2)
    viewer.reset_view()
    viewer.text_overlay.text = f'Channel preview: {preview.path.name}'
    viewer.status = f'{preview.path.name} · {len(preview.labels)} channels'
    refresh_controls()


def open_channel_previews(paths):
    if state.get('busy'):
        return
    paths = list(dict.fromkeys(Path(path).resolve() for path in paths))
    if not paths:
        return
    event = Event()
    worker = load_channel_previews(paths, cancel_event=event)
    state.update(busy=True, channel_worker=worker)
    file_button.setEnabled(False)
    viewer.status = 'Opening channel previews…'
    refresh_controls()

    def loaded(outcome):
        if event.is_set():
            return
        previews, failures = outcome
        if previews:
            close_3d_preview()
            viewer.layers.clear()
            for key in ('results', 'completed_channels', 'completed_search', 'batch_report_base'):
                state.pop(key, None)
            state['channel_previews'] = previews
            state['channel_roles'] = {preview.path: (None, None, None) for preview in previews}
            with QSignalBlocker(controls.preview_file):
                controls.preview_file.clear()
                for preview in previews:
                    controls.preview_file.addItem(preview.path.name, preview.path)
                    controls.preview_file.setItemData(controls.preview_file.count() - 1,
                                                      str(preview.path), Qt.ToolTipRole)
            controls.preview_file.show()
            controls.counts.clear()
            controls.counts.hide()
            show_channel_preview()
            settings_dock.show()
        if failures:
            message = '\n'.join(failures)
            batch_report.setPlainText(message)
            show_warning(message)
        elif previews:
            batch_report.clear()

    def finished():
        state.pop('channel_worker', None)
        state['busy'] = False
        if not event.is_set():
            file_button.setEnabled(True)
            refresh_controls()

    worker.returned.connect(loaded)
    worker.errored.connect(lambda error: show_error(f'Could not open previews: {error}'))
    worker.finished.connect(finished)
    worker.start()


def detect_spots(file_path: Sequence[Path]):
    open_channel_previews(file_path)


def choose_files():
    paths, _ = QFileDialog.getOpenFileNames(qt_window, 'Open microscopy images', '',
                                           'Microscopy images (*.lsm *.czi)')
    if paths:
        detect_spots(paths)


def handle_file_drop(viewer, paths):
    images = [p for p in paths if Path(p).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]
    if not images:
        show_info("No LSM or CZI files detected.")
        return
    open_channel_previews(images)


def export_csv():
    if "results" not in state:
        show_info("Run detection first.")
        return
    if state.get("busy") or not refresh_controls():
        return
    try:
        update_spot_selection()
        counts_path = save_counts_csv(state["results"])
        measurements_path = save_focus_measurements_csv(state["results"])
        spatial = current_spatial_settings()
        analysis_paths = [save_size_bin_counts_csv(state['results'], spatial),
                          save_spatial_analysis_csv(state['results'], spatial),
                          save_colocalization_csv(state['results'])]
        if any(getattr(result, 'nucleolus_analysis', None) is not None
               for result in state['results']):
            analysis_paths.append(save_nucleolus_proximity_csv(
                state['results'], controls.nucleolus_cutoff.value()))
        viewer.status = "Detection and spatial analysis CSV files saved"
        detected = counted = 0
        for result in state['results']:
            selection = getattr(result, 'spot_selection', None)
            if selection is not None:
                statuses = selection.statuses
                detected += len(statuses)
                counted += statuses.count('accepted')
            else:
                count = len(result.blobs_filtered)
                detected += count
                counted += count
        path_list = '\n'.join([counts_path, measurements_path, *analysis_paths])
        message = (f"CSV files saved at:\n{path_list}\n"
                   f"Count CSV: {counted} spots after volume filtering.\n"
                   f"Measurement CSV: the same {counted} spots shown in the viewer.")
        if detected and not counted:
            message += '\nNo candidates passed the current volume filter. Lower the limit or set it to zero to keep all.'
        reviews = [result.file_stem for result in state['results']
                   if mask_needs_review(result)]
        if reviews:
            message += '\nThese exported images have masks flagged for review: ' + ', '.join(reviews)
            show_warning(message)
        else:
            show_info(message)
    except Exception as error:
        show_error(f"Export failed: {error}")


# Slice viewing requests only the selected native-resolution Z plane.
register_obsidian()
get_qapp()
load_inter()
viewer = napari.Viewer(title='Foci Detection', ndisplay=2, show=False)
viewer.theme = 'obsidian'
def update_status(message):
    event = state.get('cancel_event')
    if event is None or not event.is_set():
        viewer.status = message


progress_signals.status.connect(update_status)
viewer.text_overlay.visible = False
viewer.text_overlay.text = "Choose or drop .lsm or .czi files to preview channels"
qt_window = getattr(viewer.window, '_qt_window', None)
if qt_window is not None:
    qt_window.setAcceptDrops(True)


file_button = QPushButton()
file_button.clicked.connect(choose_files)
export_button = QPushButton()
export_button.clicked.connect(export_csv)
controls = DetectionControls(export_button)
controls.changed.connect(spot_controls_changed)
controls.volume_changed.connect(update_spot_selection)
controls.analysis_changed.connect(update_spot_selection)
controls.channel_changed.connect(channel_roles_changed)
controls.view_changed.connect(update_display_view)
controls.preview_button.clicked.connect(toggle_3d_preview)
controls.preview_file.currentIndexChanged.connect(show_channel_preview)
viewer.layers.selection.events.active.connect(show_selected_input_channel)
controls.review_channels.clicked.connect(show_channel_preview)
controls.run_button.clicked.connect(lambda: start_detection(
    [preview.path for preview in state.get('channel_previews', ())]))
files_dock = viewer.window.add_dock_widget(controls.files, name='Files', area='left')
settings_dock = viewer.window.add_dock_widget(controls, name='Detection settings', area='right')
settings_dock.setMinimumWidth(330)
settings_dock.hide()
batch_report = QTextEdit()
batch_report.setObjectName('obsidianReport')
batch_report.setReadOnly(True)
batch_report.setPlaceholderText('Batch results and skipped-file reasons will appear here.')
report_dock = viewer.window.add_dock_widget(batch_report, name='Batch report', area='bottom')
report_dock.hide()
style_chrome(viewer, files_dock, settings_dock, report_dock)
floating_controls = FloatingControls(viewer, file_button, export_button, controls.run_button,
                                     settings_dock, report_dock, lambda: request_stop(),
                                     lambda paths: handle_file_drop(viewer, paths))
if isinstance(qt_window, QWidget):
    for sequence, button in (('Ctrl+E', export_button), ('Ctrl+Return', controls.run_button)):
        QShortcut(QKeySequence(sequence), qt_window).activated.connect(button.click)


def request_stop():
    close_3d_preview()
    channel_worker = state.get('channel_worker')
    if channel_worker is not None:
        channel_worker.quit()
    event = state.get('cancel_event')
    if event is not None:
        event.set()
    worker = state.get('worker')
    if worker is not None:
        worker.quit()


def main():
    # Qt's native event loop otherwise delays Python's Ctrl+C handling.
    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(100)
    previous_handler = signal.getsignal(signal.SIGINT)

    def interrupt(signum, frame):
        request_stop()
        viewer.close()

    signal.signal(signal.SIGINT, interrupt)
    try:
        viewer.show()
        napari.run()
    finally:
        request_stop()
        heartbeat.stop()
        signal.signal(signal.SIGINT, previous_handler)
        state.pop('results', None)


if qt_window is not None:
    qt_window.destroyed.connect(lambda *_: request_stop())

if __name__ == "__main__":
    main()

"""Application controls with automatic or custom spot search sizes."""
from qtpy.QtCore import QSignalBlocker, Qt, Signal
from qtpy.QtWidgets import (
    QWidget, QScrollArea, QHBoxLayout, QVBoxLayout, QFormLayout, QFrame, QLabel,
    QComboBox, QDoubleSpinBox, QPushButton, QToolButton, QLineEdit, QCheckBox, QSizePolicy,
)

from src.spot_selection import SpotSearchSettings, SpotSizeLimits
from src.spatial_analysis import SpatialAnalysisSettings, parse_size_cutoffs


class DetectionControls(QScrollArea):
    changed = Signal()
    view_changed = Signal()
    volume_changed = Signal()
    channel_changed = Signal()
    analysis_changed = Signal()

    def __init__(self, export_widget):
        super().__init__()
        self.setObjectName('obsidianSettings')
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName('obsidianSettingsContent')
        self.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        def section(title):
            box = QFrame()
            box.setObjectName('obsidianSection')
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(12, 10, 12, 10)
            box_layout.setSpacing(8)
            heading = QLabel(title)
            heading.setObjectName('obsidianHeading')
            box_layout.addWidget(heading)
            layout.addWidget(box)
            return box, box_layout

        def fields(parent, *items):
            row = QHBoxLayout()
            row.setSpacing(10)
            for title, widget in items:
                column = QVBoxLayout()
                column.setSpacing(4)
                label = QLabel(title)
                label.setObjectName('obsidianFieldLabel')
                label.setBuddy(widget)
                widget.setAccessibleName(title)
                if isinstance(widget, QComboBox):
                    widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
                column.addWidget(label)
                column.addWidget(widget)
                row.addLayout(column, 1)
            parent.addLayout(row)

        def disclosure(parent, title):
            button = QToolButton()
            button.setObjectName('obsidianDisclosure')
            button.setText(title)
            button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.setCheckable(True)
            button.setArrowType(Qt.RightArrow)
            panel = QWidget()
            panel.hide()
            body = QVBoxLayout(panel)
            body.setContentsMargins(0, 0, 0, 0)
            body.setSpacing(8)
            button.toggled.connect(panel.setVisible)
            button.toggled.connect(
                lambda open_: button.setArrowType(Qt.DownArrow if open_ else Qt.RightArrow))
            parent.addWidget(button)
            parent.addWidget(panel)
            return body

        def number(value, minimum=0., maximum=1000.):
            field = QDoubleSpinBox()
            field.setDecimals(3)
            field.setRange(minimum, maximum)
            field.setSingleStep(.1)
            field.setValue(value)
            field.setKeyboardTracking(False)
            return field

        self.files = QWidget()
        self.files.setObjectName('obsidianFiles')
        images = QVBoxLayout(self.files)
        images.setContentsMargins(10, 10, 10, 8)
        images.addWidget(QLabel('Files'))
        self.preview_file = QComboBox()
        self.preview_file.hide()
        images.addWidget(self.preview_file)
        self.review_channels = QPushButton('Review channels')
        self.review_channels.hide()
        self.review_channels.setEnabled(False)
        images.addWidget(self.review_channels)

        self.nuclei_group, channels = section('Channels')
        self.nuclear_channel = QComboBox()
        self.primary_channel = QComboBox()
        self.secondary_channel = QComboBox()
        self.set_channels(())
        fields(channels, ('Nuclear segmentation', self.nuclear_channel))
        fields(channels, ('Primary foci', self.primary_channel),
               ('Secondary foci', self.secondary_channel))

        self.error = QLabel()
        self.error.setStyleSheet('color: #ff9b9b;')
        self.error.setWordWrap(True)
        channels.addWidget(self.error)
        self.pending = QLabel()
        self.pending.setWordWrap(True)
        self.pending.setStyleSheet('color: #ffd580;')
        channels.addWidget(self.pending)

        self.spots_group, spots = section('Detection')
        self.model = QComboBox()
        self.model.addItems(['cyto3', 'nuclei'])
        self.diameter = number(0.)
        self.diameter.setSpecialValueText('Automatic')
        self.diameter.setToolTip('Approximate nucleus diameter in µm. Zero estimates it automatically.')
        self.method = QComboBox()
        self.method.addItems(['3D volume', 'XY slices linked in Z'])
        self.minimum_volume = number(100., maximum=1000000.)
        self.minimum_volume.setSpecialValueText('Keep all objects')
        self.size_mode = QComboBox()
        self.size_mode.addItems(['Automatic', 'Custom range'])
        self.size_mode.setToolTip('Choose automatic spot search or set an approximate XY width range.')
        self.minimum_spot_volume = number(.2, maximum=1000000.)
        self.minimum_spot_volume.setKeyboardTracking(True)
        self.minimum_spot_volume.setSpecialValueText('Off (keep all)')
        self.minimum_spot_volume.setToolTip(
            'Count only spots with measured watershed volume strictly greater than this value. '
            'Updates existing results immediately. Zero disables this filter. '
            'Missing or invalid volumes are not counted while the filter is enabled.')
        fields(spots, ('Spot search', self.size_mode), ('Min. spot volume (µm³)', self.minimum_spot_volume))
        self.custom_range = QWidget()
        custom_layout = QVBoxLayout(self.custom_range)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        self.minimum_size = number(.2, minimum=.001)
        self.maximum_size = number(10., minimum=.001)
        fields(custom_layout, ('Min. XY width (µm)', self.minimum_size),
               ('Max. XY width (µm)', self.maximum_size))
        tooltip = ('Approximate XY spot sizes to search for, in micrometres. '
                   'Run detection after changing this range. '
                   'Search sizes are not exact watershed dimensions.')
        for field in (self.minimum_size, self.maximum_size):
            field.setToolTip(tooltip)
        spots.addWidget(self.custom_range)
        self.custom_range.hide()
        advanced = disclosure(spots, 'Nuclear segmentation settings')
        fields(advanced, ('Cellpose model', self.model), ('Nucleus diameter (µm)', self.diameter))
        fields(advanced, ('Cellpose method', self.method),
               ('Min. nuclear volume (µm³)', self.minimum_volume))

        analysis = disclosure(spots, 'Spatial measurements')
        self.size_cutoffs = QLineEdit('0.05, 0.1, 0.2')
        self.size_cutoffs.setToolTip(
            'Comma-separated watershed-volume boundaries. Produces non-overlapping size bins.')
        self.envelope_cutoff = number(.5, maximum=1000.)
        self.envelope_cutoff.setSpecialValueText('Off')
        self.colocalization_cutoff = number(.5, maximum=1000.)
        self.colocalization_cutoff.setSpecialValueText('Off')
        self.envelope_cutoff.setToolTip('Maximum 3D distance to the nuclear envelope.')
        self.colocalization_cutoff.setToolTip(
            'Maximum 3D distance for one-to-one matches between foci channels within each nucleus.')
        fields(analysis, ('Size cutoffs (µm³)', self.size_cutoffs))
        fields(analysis, ('Envelope distance (µm)', self.envelope_cutoff),
               ('Colocalization (µm)', self.colocalization_cutoff))
        self.measure_nucleolus = QCheckBox('Nucleolus proximity')
        self.measure_nucleolus.setToolTip('Segment nucleoli from Channel 2 and measure focus proximity.')
        self.nucleolus_cutoff = number(.5, maximum=1000.)
        self.nucleolus_cutoff.setSuffix(' µm')
        self.nucleolus_cutoff.setEnabled(False)
        self.nucleolus_cutoff.setAccessibleName('Nucleolus distance (µm)')
        self.nucleolus_cutoff.setToolTip('Maximum 3D distance to a nucleolus, in µm.')
        self.measure_nucleolus.toggled.connect(self.nucleolus_cutoff.setEnabled)
        self.measure_nucleolus.toggled.connect(lambda *_: self.analysis_changed.emit())
        nucleolus_row = QHBoxLayout()
        nucleolus_row.addWidget(self.measure_nucleolus, 1)
        nucleolus_row.addWidget(self.nucleolus_cutoff, 1)
        analysis.addLayout(nucleolus_row)
        self.run_button = QPushButton('Run detection')

        _, review = section('View')
        view_form = QFormLayout()
        self.stain_view = QComboBox()
        self.stain_view.addItems(['Both', 'Primary', 'Secondary'])
        view_form.addRow('Stains', self.stain_view)
        self.stain_view_label = view_form.labelForField(self.stain_view)
        self.show_spots = QCheckBox('Show spots')
        self.show_boundary = QCheckBox('Nuclear outline')
        self.show_spots.setChecked(True)
        self.show_boundary.setChecked(True)
        self.set_secondary_view_available(False)
        review.addLayout(view_form)
        overlays = QHBoxLayout()
        overlays.addWidget(self.show_spots, 1)
        overlays.addWidget(self.show_boundary, 1)
        review.addLayout(overlays)
        self.preview_button = QPushButton('View in 3D')
        self.preview_button.setToolTip(
            'Open a separate, smaller processed 3D preview. Drag to rotate and scroll to zoom. '
            'The slice view and all measurements stay unchanged.')
        review.addWidget(self.preview_button)
        self.counts = QLabel()
        self.counts.hide()
        self.counts.setWordWrap(True)
        review.addWidget(self.counts)
        self.export_widget = export_widget
        layout.addStretch()

        self.size_mode.currentTextChanged.connect(self._mode_changed)
        self.minimum_size.valueChanged.connect(lambda *_: self.changed.emit())
        self.maximum_size.valueChanged.connect(lambda *_: self.changed.emit())
        self.stain_view.currentTextChanged.connect(lambda *_: self.view_changed.emit())
        self.show_spots.toggled.connect(lambda *_: self.view_changed.emit())
        self.show_boundary.toggled.connect(lambda *_: self.view_changed.emit())
        self.minimum_spot_volume.valueChanged.connect(lambda *_: self.volume_changed.emit())
        self.primary_channel.currentIndexChanged.connect(lambda *_: self.channel_changed.emit())
        self.secondary_channel.currentIndexChanged.connect(lambda *_: self.channel_changed.emit())
        self.nuclear_channel.currentIndexChanged.connect(lambda *_: self.channel_changed.emit())
        self.size_cutoffs.textChanged.connect(lambda *_: self.analysis_changed.emit())
        self.envelope_cutoff.valueChanged.connect(lambda *_: self.analysis_changed.emit())
        self.colocalization_cutoff.valueChanged.connect(lambda *_: self.analysis_changed.emit())
        self.refresh_state()

    def set_secondary_view_available(self, available):
        self.stain_view.setVisible(available)
        self.stain_view_label.setVisible(available)
        self.stain_view.setCurrentText('Both')

    def _mode_changed(self, *_):
        custom = self.size_mode.currentText() == 'Custom range'
        self.custom_range.setVisible(custom)
        self.changed.emit()

    def search_settings(self):
        if self.size_mode.currentText() == 'Automatic':
            return SpotSearchSettings()
        return SpotSearchSettings(self.minimum_size.value(), self.maximum_size.value())

    def segmentation_settings(self):
        return dict(backend='cellpose', model=self.model.currentText(),
                    diameter_um=self.diameter.value() or None,
                    mode='3d' if self.method.currentText() == '3D volume' else 'stitched',
                    min_volume_um3=self.minimum_volume.value())

    def size_limits(self):
        return SpotSizeLimits(min_volume_um3=self.minimum_spot_volume.value() or None)

    def set_channels(self, labels, roles=(None, None, None)):
        menus = (self.nuclear_channel, self.primary_channel, self.secondary_channel)
        blockers = [QSignalBlocker(menu) for menu in menus]
        for menu, placeholder, role in zip(menus, ('Select channel', 'Select channel', 'Off'), roles):
            menu.clear()
            menu.addItem(placeholder, None)
            for index, label in enumerate(labels):
                menu.addItem(label, index)
            menu.setCurrentIndex(menu.findData(role) if role is not None else 0)
        del blockers

    def channel_settings(self):
        return tuple(menu.currentData() for menu in
                     (self.nuclear_channel, self.primary_channel, self.secondary_channel))

    def spatial_settings(self):
        return SpatialAnalysisSettings(
            size_cutoffs_um3=parse_size_cutoffs(self.size_cutoffs.text()),
            envelope_cutoff_um=self.envelope_cutoff.value() or None,
            colocalization_cutoff_um=self.colocalization_cutoff.value() or None,
        )

    def refresh_state(self, completed_search=None, completed_channels=None,
                      has_results=False, busy=False,
                      preview_loading=False, preview_open=False, channel_error='',
                      has_inputs=False, channels_changed=False, nucleolus_changed=False):
        try:
            selected = self.search_settings()
            self.spatial_settings()
            error = channel_error
        except ValueError as exc:
            selected = None
            error = str(exc)
        self.error.setText(error)
        self.error.setVisible(bool(error))
        pending = (not error and has_results and
                   ((completed_search is not None and selected != completed_search) or
                    channels_changed or nucleolus_changed))
        if channels_changed:
            reason = 'Detection channels changed.'
        elif nucleolus_changed:
            reason = 'Nucleolus analysis setting changed.'
        else:
            reason = 'Search range changed.'
        self.pending.setText(f'{reason} Run detection again.' if pending else '')
        self.pending.setVisible(bool(pending))
        self.run_button.setEnabled(has_inputs and not error and not busy)
        self.preview_file.setEnabled(not busy)
        self.review_channels.setVisible(has_inputs and has_results)
        self.review_channels.setEnabled(has_inputs and has_results and not busy)
        self.export_widget.setEnabled(not error and has_results and not busy)
        self.nuclei_group.setEnabled(not busy)
        self.spots_group.setEnabled(not busy)
        self.preview_button.setText('Preparing 3D...' if preview_loading else
                                    'Back to slices' if preview_open else 'View in 3D')
        self.preview_button.setEnabled(has_results and not busy and not preview_loading)
        return not bool(error)

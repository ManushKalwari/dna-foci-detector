"""Presentation shell for the Napari viewer."""

import ctypes
import os
from pathlib import Path
import sys

from napari.utils.theme import get_theme, register_theme
from qtpy.QtCore import QEvent, QObject, QPoint, QTimer, Qt
from qtpy.QtGui import QFont, QFontDatabase, QIcon, QPainter, QPixmap
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import (
    QApplication, QDockWidget, QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QToolButton, QWidget,
)


_ASSETS = Path(__file__).resolve().parents[1] / 'assets'
_COLORS = dict(canvas='#000000', background='#09090B', foreground='#111114',
               primary='#1C1C21', secondary='#26262C', text='#F4F4F5', icon='#A1A1AA',
               current='#26262C', highlight='#303036')
_ICONS = {
    'open': '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h7a2 2 0 0 1 2 2v1M3 7v11a1 1 0 0 0 1 1h14a2 2 0 0 0 2-1l2-7H6l-3 7"/>',
    'export': '<path d="M12 3v12m-4-4 4 4 4-4M4 16v4h16v-4"/>',
    'settings': '<path d="M4 6h16M4 12h16M4 18h16"/><path stroke-width="3" d="M8 4v4m8 2v4m-6 2v4"/>',
    'run': '<path d="m9 5 11 7-11 7z"/>',
    'back': '<path d="M20 12H4m7-7-7 7 7 7"/>',
    'spinner': '<path d="M12 4a8 8 0 1 1-8 8"/>',
    'report': '<path d="M6 3h8l4 4v14H6zM14 3v5h4M9 12h6m-6 4h6"/>',
    'stop': '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    'fit': '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>',
    'cube': '<path d="m12 3 9 5v8l-9 5-9-5V8zm0 9 9-4m-9 4L3 8m9 4v9"/>',
    'plane': '<rect x="4" y="5" width="16" height="14" rx="2"/>',
    'roll': '<path d="M20 10a8 8 0 1 0-2 8m2-13v5h-5"/>',
    'transpose': '<path d="M4 8h16l-4-4m4 12H4l4 4"/>',
    'trash': '<path d="M4 6h16M9 6V3h6v3m3 0-1 14H7L6 6m4 4v6m4-6v6"/>',
}


def register_obsidian():
    base = get_theme('dark')
    colors = {key: type(getattr(base, key))(value) for key, value in _COLORS.items()}
    copy_theme = getattr(base, 'model_copy', None) or base.copy
    theme = copy_theme(update={**colors, 'id': 'obsidian', 'label': 'Obsidian',
                              'font_size': '10pt'})
    register_theme('obsidian', theme, 'dna_foci')


def load_inter():
    family = None
    for weight in ('Regular', 'Medium', 'SemiBold'):
        file = _ASSETS / 'fonts' / f'Inter-{weight}.ttf'
        if file.is_file():
            font_id = QFontDatabase.addApplicationFont(str(file))
            families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
            if families and family is None:
                family = families[0]
    QApplication.instance().setFont(QFont(family or 'Segoe UI Variable Text', 10))


def _icon(name, color, rotation=0):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
           f'fill="none" stroke="{color}" stroke-width="1.65" stroke-linecap="round" '
           f'stroke-linejoin="round">{_ICONS[name]}</svg>')
    pixmap = QPixmap(36, 36)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    if rotation:
        painter.translate(18, 18)
        painter.rotate(rotation)
        painter.translate(-18, -18)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    icon = QIcon(pixmap)
    if name == 'spinner':
        icon.addPixmap(pixmap, QIcon.Disabled)
    return icon


def _style_button(button, icon, label, *, show_text=False, primary=False):
    button.setText(label if show_text else '')
    button.setAccessibleName(label)
    button.setToolTip(label)
    button.setFocusPolicy(Qt.NoFocus)
    button.setIcon(_icon(icon, '#09090B' if primary else '#F4F4F5'))


def hide_dock_title(dock):
    if not isinstance(dock, QDockWidget):
        return
    title = QWidget(dock)
    title.setFixedHeight(0)
    dock.setTitleBarWidget(title)
    # Napari 0.6.6 installs a new title bar each time a dock is shown.
    dock.visibilityChanged.connect(lambda visible: dock.setTitleBarWidget(title) if visible else None)


def _dark_title_bar(window):
    if sys.platform != 'win32' or sys.getwindowsversion().build < 19041:
        return
    # A pointer-sized HWND matters on 64-bit Windows.
    enabled = ctypes.c_int(1)
    hwnd = ctypes.c_void_p(int(window.winId()))
    ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(enabled), 4)


class _FloatingBar(QObject):
    def __init__(self, viewer):
        window = viewer.window
        qt_window = getattr(window, '_qt_window', None)
        super().__init__(qt_window if isinstance(qt_window, QMainWindow) else None)
        self.window = qt_window
        qt_viewer = getattr(window, '_qt_viewer', None)
        canvas = getattr(getattr(qt_viewer, 'canvas', None), 'native', None)
        self.canvas = canvas if isinstance(canvas, QWidget) else None
        self.use_tool = (self.canvas is not None and isinstance(self.window, QMainWindow)
                         and os.getenv('DNA_FOCI_FLOATING_BAR', '').lower() == 'tool')
        if self.use_tool:
            self.bar = QFrame(self.window, Qt.Tool | Qt.FramelessWindowHint)
            self.bar.setAttribute(Qt.WA_TranslucentBackground)
            self.bar.setAttribute(Qt.WA_ShowWithoutActivating)
        else:
            self.bar = QFrame(self.canvas)
        self.bar.setObjectName('obsidianBar')
        self.layout = QHBoxLayout(self.bar)
        self.layout.setContentsMargins(10, 8, 10, 8)
        self.layout.setSpacing(7)

    def attach(self, viewer):
        self.bar.setStyleSheet((_ASSETS / 'obsidian.qss').read_text(encoding='utf-8'))
        if self.canvas is None:
            dock = viewer.window.add_dock_widget(self.bar, name='Actions', area='bottom')
            hide_dock_title(dock)
        else:
            self.reposition()
        QApplication.instance().installEventFilter(self)
        if isinstance(self.window, QMainWindow):
            self.window.statusBar().hide()
            _dark_title_bar(self.window)

    def reposition(self):
        self.bar.adjustSize()
        x = max(0, (self.canvas.width() - self.bar.width()) // 2)
        y = max(0, self.canvas.height() - self.bar.height() - 24)
        point = QPoint(x, y)
        if self.use_tool:
            point = self.canvas.mapToGlobal(point)
        self.bar.move(point)
        if self.canvas.isVisible() and (not self.use_tool or not self.window.isMinimized()):
            self.bar.show()
            self.bar.raise_()
        elif self.use_tool:
            self.bar.hide()

    def eventFilter(self, watched, event):
        if self.canvas is not None and (watched is self.canvas or (self.use_tool and watched is self.window)):
            if event.type() in (QEvent.Resize, QEvent.Show, QEvent.Move, QEvent.WindowStateChange):
                self.reposition()
            elif self.use_tool and event.type() == QEvent.Hide:
                self.bar.hide()
        return False


class FloatingControls(_FloatingBar):
    def __init__(self, viewer, file_button, export_button, run_button, settings, report, cancel, drop_files):
        super().__init__(viewer)
        self.drop_files = drop_files
        self.file_button = file_button
        self.export_button = export_button
        _style_button(file_button, 'open', 'Open', show_text=True)
        _style_button(export_button, 'export', 'Export CSV', show_text=True)
        settings_button = QPushButton()
        _style_button(settings_button, 'settings', 'Detection settings')
        settings_button.setCheckable(True)
        settings_button.toggled.connect(settings.setVisible)
        settings.visibilityChanged.connect(settings_button.setChecked)
        report_button = QPushButton()
        _style_button(report_button, 'report', 'Batch report')
        report_button.clicked.connect(lambda: report.setVisible(not report.isVisible()))
        self.stop_button = QPushButton()
        _style_button(self.stop_button, 'stop', 'Cancel current operation')
        self.stop_button.clicked.connect(cancel)
        self.stop_button.hide()
        _style_button(run_button, 'run', 'Run detection', primary=True)
        run_button.setObjectName('obsidianRun')
        run_button.setFixedSize(34, 34)
        self.run_button = run_button
        self.play_icon = run_button.icon()
        self.spinner_frames = [_icon('spinner', '#FFFFFF', angle) for angle in range(0, 360, 30)]
        self.spinner_index = 0
        self.spinner_timer = QTimer(self)
        self.spinner_timer.setInterval(65)
        self.spinner_timer.timeout.connect(self._advance_spinner)
        self.status = QLabel()
        self.status.setObjectName('obsidianStatus')
        self.status.setFixedWidth(164)
        self.set_status('No file open')
        for button in (file_button, export_button, report_button, settings_button, self.stop_button):
            button.setProperty('ghost', True)
        for widget in (file_button, export_button, self.status, report_button,
                       settings_button, self.stop_button, run_button):
            self.layout.addWidget(widget)
        self.attach(viewer)
        viewer.events.status.connect(self._on_status)
        if isinstance(self.window, QMainWindow):
            self.window.setMinimumWidth(740)

    def _on_status(self, event):
        if isinstance(event.value, str) and event.value:
            self.set_status(event.value)

    def set_status(self, message):
        self.status.setToolTip(message)
        text = self.status.fontMetrics().elidedText(message, Qt.ElideRight, self.status.width())
        self.status.setText(text)

    def _advance_spinner(self):
        self.run_button.setIcon(self.spinner_frames[self.spinner_index])
        self.spinner_index = (self.spinner_index + 1) % len(self.spinner_frames)

    def set_busy(self, busy, *, detecting=False):
        self.stop_button.setVisible(busy)
        if detecting and not self.spinner_timer.isActive():
            self.spinner_index = 0
            self._advance_spinner()
            self.run_button.setToolTip('Detection in progress')
            self.spinner_timer.start()
        elif not detecting and self.spinner_timer.isActive():
            self.spinner_timer.stop()
            self.run_button.setIcon(self.play_icon)
            self.run_button.setToolTip('Run detection')
        if self.canvas is not None:
            self.reposition()

    def reposition(self):
        width = self.canvas.width()
        compact = width < 575
        self.file_button.setText('' if compact else 'Open')
        self.export_button.setText('' if compact else 'Export CSV')
        self.status.setFixedWidth(min(164, max(0, width - 325)))
        self.set_status(self.status.toolTip())
        super().reposition()

    def eventFilter(self, watched, event):
        kind = event.type()
        if (kind in (QEvent.DragEnter, QEvent.Drop)
                and isinstance(self.window, QMainWindow)
                and isinstance(watched, QWidget) and watched.window() is self.window):
            files = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
            microscopy = [path for path in files if Path(path).suffix.lower() in ('.czi', '.lsm')]
            if microscopy:
                event.acceptProposedAction()
                if kind == QEvent.Drop:
                    self.drop_files(microscopy)
                return True
        return super().eventFilter(watched, event)


class PreviewControls(_FloatingBar):
    def __init__(self, viewer, back):
        super().__init__(viewer)
        self.note = QLabel()
        self.note.setObjectName('obsidianStatus')
        self.note.setToolTip('Drag to rotate. Scroll to zoom. Measurements use the original image.')
        back_button = QPushButton()
        _style_button(back_button, 'back', 'Back to slices', primary=True)
        back_button.setObjectName('obsidianRun')
        back_button.setFixedSize(34, 34)
        back_button.clicked.connect(back)
        self.layout.addWidget(self.note)
        self.layout.addWidget(back_button)
        self.attach(viewer)

    def set_count(self, count):
        self.note.setText(f'3D preview · {count} counted spots')
        if self.canvas is not None:
            self.reposition()


def style_chrome(viewer, files_dock=None, settings_dock=None, report_dock=None):
    """Adapt existing Napari controls without replacing their actions."""
    window = viewer.window
    qt_viewer = getattr(window, '_qt_viewer', None)
    qt_window = getattr(window, '_qt_window', None)
    if isinstance(qt_window, QMainWindow):
        style = (_ASSETS / 'obsidian.qss').read_text(encoding='utf-8')
        from napari.qt import get_stylesheet
        qt_window.setStyleSheet(get_stylesheet(theme_id='obsidian') + '\n' + style)
    layer_dock = getattr(qt_viewer, 'dockLayerList', None)
    if isinstance(layer_dock, QDockWidget):
        layer_dock.setObjectName('obsidianRail')
        hide_dock_title(layer_dock)
        if isinstance(qt_window, QMainWindow) and isinstance(files_dock, QDockWidget):
            qt_window.splitDockWidget(files_dock, layer_dock, Qt.Vertical)
        layer_dock.widget().setMaximumWidth(208)
        if isinstance(qt_window, QMainWindow):
            qt_window.resizeDocks([layer_dock], [208], Qt.Horizontal)
    if isinstance(files_dock, QDockWidget):
        files_dock.widget().setMaximumWidth(208)
        files_dock.setFixedHeight(105)
    layer_controls = getattr(qt_viewer, 'dockLayerControls', None)
    if layer_controls is not None:
        layer_controls.hide()
    set_welcome_visible = getattr(qt_viewer, 'set_welcome_visible', None)
    if callable(set_welcome_visible):
        set_welcome_visible(False)
    docks = (files_dock, settings_dock, report_dock)
    for dock in docks:
        hide_dock_title(dock)

    viewer_buttons = getattr(qt_viewer, 'viewerButtons', None)
    for name in ('consoleButton', 'gridViewButton'):
        button = getattr(viewer_buttons, name, None)
        if button is not None:
            button.hide()
    layer_buttons = getattr(qt_viewer, 'layerButtons', None)
    for name in ('newPointsButton', 'newShapesButton', 'newLabelsButton'):
        button = getattr(layer_buttons, name, None)
        if button is not None:
            button.hide()
    for container, buttons in (
        (viewer_buttons, {'ndisplayButton': 'plane', 'resetViewButton': 'fit',
                          'rollDimsButton': 'roll', 'transposeDimsButton': 'transpose'}),
        (layer_buttons, {'deleteButton': 'trash'}),
    ):
        for name, icon in buttons.items():
            button = getattr(container, name, None)
            if button is not None:
                button.setStyleSheet('image: none; border: none; border-radius: 7px;')
                button.setIcon(_icon(icon, '#A1A1AA'))
                button.setFocusPolicy(Qt.NoFocus)
                if name == 'ndisplayButton':
                    flat, cube = _icon('plane', '#A1A1AA'), _icon('cube', '#A1A1AA')
                    button.setIcon(cube if button.isChecked() else flat)
                    button.toggled.connect(lambda checked, target=button: target.setIcon(cube if checked else flat))
    for dock in (*docks, layer_dock):
        if isinstance(dock, QWidget):
            for kind in (QPushButton, QToolButton):
                for button in dock.findChildren(kind):
                    button.setFocusPolicy(Qt.NoFocus)

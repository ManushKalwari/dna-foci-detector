"""Non-OpenGL startup check for the headless macOS build runner."""
import importlib


def check_runtime():
    import aicspylibczi
    import imagecodecs
    import magicgui
    import napari
    import qtpy
    import vispy
    from napari.components import ViewerModel
    from napari.qt import get_qapp
    from qtpy.QtWidgets import QWidget

    if qtpy.API_NAME != 'PySide6':
        raise RuntimeError(f'Expected PySide6, found {qtpy.API_NAME}')
    application = get_qapp()
    widget = QWidget()
    model = ViewerModel()
    for name in (
        'src.cellpose_backend', 'src.controls', 'src.display',
        'src.foci_measurement', 'src.focus_deduplication', 'src.memory',
        'src.nuclei_segmenter', 'src.preview', 'src.spot_detector',
        'src.spot_selection', 'src.utils',
    ):
        importlib.import_module(name)
    application.processEvents()
    model.layers.clear()
    widget.close()

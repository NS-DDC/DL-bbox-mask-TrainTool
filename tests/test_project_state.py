"""Project identity and undo regressions; run in GitHub Actions, not locally."""
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core.label_manager import LabelItem, LabelManager
from core.project_metadata import load_classes, save_classes, validate_class_name


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_project_classes_keep_order_and_unicode(tmp_path):
    classes = [{"name": "파티클", "color": "#123456"}, {"name": "scratch", "color": "#ffffff"}]
    save_classes(tmp_path, classes)
    assert load_classes(tmp_path) == classes


@pytest.mark.parametrize("name", ["../outside", "a/b", "a\\b", "NUL", "COM1.png", "", "bad:"])
def test_classes_cannot_escape_mask_folder(name):
    with pytest.raises(ValueError):
        validate_class_name(name)


def test_corrupt_class_metadata_is_not_silently_discarded(tmp_path):
    (tmp_path / ".visionace-project.json").write_text("broken", encoding="utf-8")
    with pytest.raises(ValueError):
        load_classes(tmp_path)


def test_replace_auto_labels_is_one_undo_and_retains_empty_loaded_state(app):
    manager = LabelManager()
    original = LabelItem(0, "scratch", "bbox", [(0., 0.), (4., 0.), (4., 4.), (0., 4.)])
    manager.set_labels("image", [original])
    assert not manager.is_dirty("image")
    manager.replace_labels("image", [])
    assert manager.is_dirty("image")
    assert manager.is_image_loaded("image")
    assert manager.get_labels("image") == []
    manager.undo_stack.undo()
    assert manager.get_labels("image")[0].points == original.points
    assert not manager.is_dirty("image")
    manager.undo_stack.redo()
    assert manager.get_labels("image") == []
    assert manager.is_dirty("image")


def test_mask_canvas_round_trip_does_not_dirty_unchanged_union(app):
    manager = LabelManager()
    first = np.zeros((4, 5), np.uint8)
    second = np.zeros((4, 5), np.uint8)
    first[0:2, 0:2] = 255
    second[2:4, 3:5] = 255
    manager.set_labels("image", [
        LabelItem(0, "mask", "mask", mask_data=first),
        LabelItem(0, "mask", "mask", mask_data=second),
    ])

    manager.set_labels("image", [], mark_clean=False)
    manager.add_label("image", LabelItem(
        0, "mask", "mask", mask_data=np.maximum(first, second)
    ))
    assert not manager.is_dirty("image")


def test_explicit_empty_auto_label_result_remains_saveable(app):
    manager = LabelManager()
    manager.set_labels("image", [])

    manager.replace_labels("image", [])
    assert manager.is_dirty("image")
    manager.mark_clean("image")
    assert not manager.is_dirty("image")


def test_remove_and_undo_mask_does_not_compare_numpy_arrays(app):
    manager = LabelManager()
    first = LabelItem(0, "mask", "mask", mask_data=np.zeros((3, 4), np.uint8))
    second = LabelItem(0, "mask", "mask", mask_data=np.ones((3, 4), np.uint8))
    manager.add_label("image", first)
    manager.add_label("image", second)
    manager.undo_stack.undo()
    assert len(manager.get_labels("image")) == 1
    assert manager.get_labels("image")[0] is first
    manager.clear()
    assert not manager.is_image_loaded("image")
    assert manager.undo_stack.count() == 0


def test_undo_add_after_snapshot_restore_uses_stable_identity(app):
    manager = LabelManager()
    original = LabelItem(0, "scratch", "bbox", [(1, 1), (4, 1), (4, 4), (1, 4)])
    manager.set_labels("image", [])
    manager.add_label("image", original)
    manager.replace_labels("image", [])
    manager.undo_stack.undo()
    assert manager.get_labels("image")[0] is not original
    manager.undo_stack.undo()
    assert manager.get_labels("image") == []


def test_per_image_undo_ownership_and_repeated_disposal(app):
    import gc
    import weakref
    from PySide6.QtCore import QCoreApplication, QEvent

    for _ in range(30):
        manager = LabelManager()
        reference = weakref.ref(manager)
        for image in ("first", "second"):
            manager.set_labels(image, [])
            manager.add_label(image, LabelItem(0, "scratch", "bbox", [(0, 0), (4, 0), (4, 4), (0, 4)]))
            manager.replace_labels(image, [])
        manager.activate_image("first")
        manager.undo_stack.undo()
        assert len(manager.get_labels("first")) == 1
        assert manager.get_labels("second") == []
        manager.remove_image("first")
        manager.activate_image("second")
        manager.undo_stack.undo()
        assert len(manager.get_labels("second")) == 1
        # Both implicit destruction with commands and explicit project reset
        # must release Qt-owned stacks without a Python reference cycle.
        if _ % 2:
            manager.clear()
        del manager
        gc.collect()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert reference() is None

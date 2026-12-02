"""Recoverable image deletion with exact-file scope and rollback; CI only."""

from pathlib import Path
import shutil

import numpy as np
import pytest

from core.image_io import atomic_write_image
from core.image_deletion import deletion_files, delete_project_image, restore_last_deleted
from core.project_manager import ProjectManager


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "원본"
    root.mkdir()
    for name in ("a.png", "b.png"):
        atomic_write_image(root / name, np.zeros((10, 20, 3), np.uint8))
    project = ProjectManager()
    project.open_folder(str(root))
    project.set_custom_label_dir(str(tmp_path / "custom labels"))
    Path(project.get_label_path(str(root / "a.png"))).write_bytes(b"0 0.5 0.5 0.2 0.2\n")
    atomic_write_image(root / "gt_image" / "defect" / "a.png", np.ones((10, 20), np.uint8) * 255)
    atomic_write_image(root / "gt_image" / "a.png", np.ones((10, 20), np.uint8))
    (root / "images").mkdir()
    shutil.copyfile(root / "a.png", root / "images" / "a.png")
    return project, str(root / "a.png")


def test_delete_removes_actual_image_and_linked_files_and_restores_exact_bytes(dataset):
    project, image = dataset
    files = deletion_files(project, image)
    assert len(files) == 5
    originals = {path: path.read_bytes() for path in files}
    receipt = delete_project_image(project, image)
    assert all(not path.exists() for path in files)
    assert (project.image_dir / "b.png").exists()
    assert (receipt / "manifest.json").exists()
    assert not any(path.suffix.lower() in {".png", ".jpg", ".tif"} for path in receipt.iterdir())
    assert restore_last_deleted(project) == str(Path(image).resolve())
    assert {path: path.read_bytes() for path in files} == originals


def test_failed_move_restores_every_previously_moved_file(dataset, monkeypatch):
    import core.image_deletion as deletion
    project, image = dataset
    originals = {path: path.read_bytes() for path in deletion_files(project, image)}
    move = deletion.shutil.move
    calls = []
    def fail_second(source, destination):
        calls.append(source)
        if len(calls) == 2:
            raise PermissionError("simulated locked label")
        return move(source, destination)
    monkeypatch.setattr(deletion.shutil, "move", fail_second)
    with pytest.raises(PermissionError, match="simulated"):
        delete_project_image(project, image)
    assert {path: path.read_bytes() for path in originals} == originals


def test_different_dataset_copy_is_never_deleted(dataset):
    project, image = dataset
    copy = project.image_dir / "images" / "a.png"
    copy.write_bytes(b"different source")
    with pytest.raises(ValueError, match="differs"):
        delete_project_image(project, image)
    assert Path(image).exists()
    assert copy.read_bytes() == b"different source"


def test_restore_refuses_to_overwrite_new_files(dataset):
    project, image = dataset
    receipt = delete_project_image(project, image)
    Path(image).write_bytes(b"new image")
    with pytest.raises(FileExistsError):
        restore_last_deleted(project)
    assert Path(image).read_bytes() == b"new image"
    assert (receipt / "0.bin").exists()


def test_non_project_image_is_rejected_before_any_move(dataset, tmp_path):
    project, image = dataset
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="not in"):
        delete_project_image(project, str(outside))
    assert outside.read_bytes() == b"unrelated"
    assert Path(image).exists()

"""Remove an image and its annotations from the dataset, with a recovery receipt."""

from datetime import datetime, timezone
import filecmp
import json
from pathlib import Path
import shutil
from uuid import uuid4

from core.image_io import atomic_write_text
from core.save_manager import MASK_EXTENSIONS
from core.project_metadata import load_classes


def deletion_files(project, image_path):
    image = Path(image_path)
    root = Path(project.image_dir).resolve()
    if image_path not in project.image_list or image.parent.resolve() != root:
        raise ValueError("The image is not in the current project.")
    candidates = [image, Path(project.get_label_path(image_path))]
    gt = root / "gt_image"
    if gt.is_dir():
        for directory in [gt, *[p for p in gt.iterdir() if p.is_dir()]]:
            for path in directory.iterdir():
                if path.is_file() and path.stem.casefold() == image.stem.casefold() and path.suffix.lower() in MASK_EXTENSIONS:
                    candidates.append(path)
    copied = root / "images" / image.name
    if copied.is_file() and copied.resolve() != image.resolve():
        if not filecmp.cmp(image, copied, shallow=False):
            raise ValueError(f"The images/ copy differs from the source; resolve it before deleting: {copied}")
        candidates.append(copied)
    result = []
    allowed = {root, Path(project.label_dir).resolve()}
    for path in candidates:
        if path.is_symlink():
            raise ValueError(f"Refusing to delete a symbolic link: {path}")
        resolved = path.resolve()
        if not any(resolved.is_relative_to(parent) for parent in allowed):
            raise ValueError(f"Annotation path escapes the project: {path}")
        if path.is_file() and resolved not in result:
            result.append(resolved)
    if image.resolve() not in result:
        raise FileNotFoundError(image)
    return result


def delete_project_image(project, image_path):
    """Move only exact, preflighted files; roll back if any move fails."""
    files = deletion_files(project, image_path)
    root = Path(project.image_dir).resolve()
    recovery = root / ".visionace-trash"
    if recovery.is_symlink() or recovery.resolve().parent != root:
        raise ValueError("Invalid recovery directory")
    receipt = recovery / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + uuid4().hex)
    receipt.mkdir(parents=True)
    # A recursive dataset scan must not treat recovery copies as training images.
    records = [{"original": str(path), "backup": f"{index}.bin"} for index, path in enumerate(files)]
    manifest = {"version": 1, "state": "pending", "image": str(Path(image_path).resolve()),
                "root": str(root), "label_root": str(Path(project.label_dir).resolve()),
                "classes": load_classes(project.label_dir), "files": records}
    manifest_path = receipt / "manifest.json"
    atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    moved = []
    try:
        for record in records:
            shutil.move(record["original"], str(receipt / record["backup"]))
            moved.append(record)
        manifest["state"] = "deleted"
        atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    except Exception:
        for record in reversed(moved):
            shutil.move(str(receipt / record["backup"]), record["original"])
        manifest["state"] = "rolled_back"
        atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
        raise
    return receipt


def restore_last_deleted(project):
    root = Path(project.image_dir).resolve()
    recovery = root / ".visionace-trash"
    if not recovery.is_dir() or recovery.is_symlink():
        raise ValueError("No recoverable image deletion in this project.")
    for receipt in sorted(recovery.iterdir(), reverse=True):
        manifest_path = receipt / "manifest.json"
        if receipt.is_symlink() or not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("state") != "deleted":
            continue
        allowed = {root, Path(project.label_dir).resolve()}
        if Path(manifest["root"]).resolve() != root or Path(manifest["label_root"]).resolve() not in allowed:
            raise ValueError("Select the original label folder before restoring this deletion.")
        classes = load_classes(project.label_dir)
        for index, cls in enumerate(manifest.get("classes", [])):
            if index >= len(classes) or classes[index]["name"] != cls["name"]:
                raise ValueError("The class mapping changed after deletion; restore the original mapping first.")
        pairs = []
        for record in manifest["files"]:
            destination = Path(record["original"])
            backup = receipt / record["backup"]
            if (destination.is_symlink() or backup.is_symlink()
                    or backup.resolve().parent != receipt.resolve()
                    or not any(destination.resolve().is_relative_to(parent) for parent in allowed)):
                raise ValueError("Invalid recovery path")
            if destination.exists():
                raise FileExistsError(f"Cannot restore over an existing file: {destination}")
            if not backup.is_file():
                raise FileNotFoundError(backup)
            pairs.append((backup, destination))
        restored = []
        try:
            for backup, destination in pairs:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(backup), str(destination))
                restored.append((backup, destination))
            manifest["state"] = "restored"
            atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
        except Exception:
            for backup, destination in reversed(restored):
                shutil.move(str(destination), str(backup))
            raise
        return manifest["image"]
    raise ValueError("No recoverable image deletion in this project.")

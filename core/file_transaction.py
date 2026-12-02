"""Preflighted annotation publication with durable backups and I/O rollback."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

from core.image_io import atomic_write_bytes, atomic_write_text


def fingerprint(path):
    path = Path(path)
    if not path.exists():
        return None
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Not a regular annotation file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def publish_annotations(updates, expected, backup_root):
    for path, previous in expected.items():
        if fingerprint(path) != previous:
            raise ValueError(f"Annotation changed after preview; preview again: {path}")
    backup_root = Path(backup_root)
    if backup_root.is_symlink():
        raise ValueError("The import backup directory must not be a symbolic link")
    receipt = backup_root / uuid4().hex
    receipt.mkdir(parents=True)
    records = []
    for index, (path, payload) in enumerate(updates.items()):
        backup = f"{index}.before"
        present = Path(path).exists()
        if present:
            atomic_write_bytes(receipt / backup, Path(path).read_bytes())
        records.append({"destination": str(path), "backup": backup if present else None,
                        "after_sha256": hashlib.sha256(payload).hexdigest()})
    manifest = {"version": 1, "state": "pending", "files": records}
    manifest_path = receipt / "manifest.json"
    atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    published = []
    try:
        for record, (path, payload) in zip(records, updates.items()):
            if fingerprint(path) != expected[path]:
                raise ValueError(f"Annotation changed during import: {path}")
            atomic_write_bytes(path, payload)
            published.append(record)
        manifest["state"] = "committed"
        atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    except Exception:
        for record in reversed(published):
            destination = Path(record["destination"])
            if fingerprint(destination) != record["after_sha256"]:
                raise RuntimeError(f"File changed while recovering import; backups retained at {receipt}")
            if record["backup"] is None:
                destination.unlink()
            else:
                atomic_write_bytes(destination, (receipt / record["backup"]).read_bytes())
        manifest["state"] = "rolled_back"
        atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
        raise
    return receipt

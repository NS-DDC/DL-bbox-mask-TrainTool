"""Preview, convert and publish external annotations with explicit conflict policy."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np

from core.external_formats import read_external
from core.export_manager import ExportManager
from core.file_transaction import fingerprint, publish_annotations
from core.label_manager import LabelManager
from core.save_manager import MASK_EXTENSIONS, SaveManager
from i18n import tr


@dataclass
class ImportPlan:
    classes: list
    labels: dict
    updates: dict
    expected: dict
    dimensions: dict
    formats: set
    mapping: set
    skipped: int = 0
    unmatched: set = field(default_factory=set)
    gt_count: int = 0
    backup: str = ""
    image_root: str = ""
    label_root: str = ""

    def summary(self):
        lines = [tr("import_summary").format(formats=', '.join(sorted(self.formats)),
                 images=len(self.labels), skipped=self.skipped, unmatched=len(self.unmatched)),
                 "", tr("import_mapping")]
        lines += [f"[{sid}] {name} -> [{target}]" for sid, name, target in sorted(self.mapping)]
        if self.unmatched:
            lines += ["", tr("import_unmatched"), *sorted(self.unmatched)[:30]]
        return "\n".join(lines)


def _annotation_paths(project, image):
    result = {Path(project.get_label_path(image))}
    gt = Path(project.image_dir) / "gt_image"
    if gt.is_dir():
        for directory in gt.iterdir():
            if directory.is_dir():
                result.update(p for p in directory.iterdir() if p.is_file()
                              and p.stem.casefold() == Path(image).stem.casefold()
                              and p.suffix.lower() in MASK_EXTENSIONS)
    return result


def _merge(previous, incoming, width, height):
    def signature(label):
        if label.label_type == "bbox":
            return "bbox", ExportManager._bbox_to_yolo_line(label, width, height)
        if label.label_type == "polygon":
            return "polygon", ExportManager._polygon_to_yolo_line(label, width, height)
        return LabelManager._annotation_signature([label])
    result = list(previous)
    signatures = {signature(label) for label in result}
    for label in incoming:
        key = signature(label)
        if key not in signatures:
            result.append(label)
            signatures.add(key)
    return result


def prepare_import(source, project, current_classes, *, policy="skip", format="auto", use_project_ids=False):
    if policy not in {"skip", "append", "replace", "error"}:
        raise ValueError("Unknown existing-label policy")
    project.assert_unique_image_stems()
    reader = read_external(source, project, current_classes, format=format, use_project_ids=use_project_ids)
    plan = ImportPlan(reader.classes, {}, {}, {}, reader.dimensions, reader.formats,
                      reader.mapping, unmatched=reader.unmatched,
                      image_root=str(Path(project.image_dir).resolve()),
                      label_root=str(Path(project.label_dir).resolve()))
    metadata = Path(project.label_dir) / ".visionace-project.json"
    plan.expected[metadata] = fingerprint(metadata)
    saver = SaveManager(None, project)
    for image, incoming in reader.labels.items():
        existing = project.has_labels(image)
        if existing and policy == "skip":
            plan.skipped += 1
            continue
        width, height = reader.size(image)
        plan.expected[Path(image)] = fingerprint(image)
        for path in _annotation_paths(project, image):
            plan.expected[path] = fingerprint(path)
        previous = saver.load_labels_from_disk(image, (width, height),
            {i: cls["name"] for i, cls in enumerate(plan.classes)}, reader.class_id) if existing else []
        if existing and policy == "error":
            if LabelManager._annotation_signature(previous) != LabelManager._annotation_signature(incoming):
                raise FileExistsError(f"Existing annotation differs: {image}")
            plan.skipped += 1
            continue
        labels = _merge(previous, incoming, width, height) if policy == "append" else incoming
        plan.labels[image] = labels
        vectors = [label for label in labels if label.label_type != "mask"]
        lines = [(ExportManager._bbox_to_yolo_line(label, width, height)
                  if label.label_type == "bbox" else ExportManager._polygon_to_yolo_line(label, width, height))
                 for label in vectors]
        plan.updates[Path(project.get_label_path(image))] = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        masks = {}
        for label in labels:
            if label.label_type == "mask":
                combined = masks.setdefault(label.class_name, np.zeros((height, width), np.uint8))
                np.maximum(combined, label.mask_data, out=combined)
        # Zero PNGs override obsolete JPG/TIFF masks on reload after replacement.
        for old in _annotation_paths(project, image):
            if old.suffix.lower() in MASK_EXTENSIONS:
                masks.setdefault(old.parent.name, np.zeros((height, width), np.uint8))
        gt = Path(project.image_dir) / "gt_image"
        for name, pixels in masks.items():
            destination = SaveManager._class_directory(gt, name) / f"{Path(image).stem}.png"
            ok, encoded = cv2.imencode(".png", pixels)
            if not ok:
                raise ValueError(f"Could not encode mask for {image}")
            plan.updates[destination] = encoded.tobytes()
            plan.gt_count += 1
    if plan.labels:
        records = [{**cls, "id": index} for index, cls in enumerate(plan.classes)]
        payload = json.dumps({"version": 1, "classes": records}, ensure_ascii=False, indent=2).encode("utf-8")
        plan.updates = {metadata: payload, **plan.updates}
    allowed = {Path(project.image_dir).resolve(), Path(project.label_dir).resolve()}
    for path in plan.updates:
        if path.is_symlink() or not any(path.resolve().is_relative_to(root) for root in allowed):
            raise ValueError(f"Annotation path escapes the project: {path}")
        plan.expected.setdefault(path, fingerprint(path))
    return plan


def apply_import(plan, project):
    if str(Path(project.image_dir).resolve()) != plan.image_root or str(Path(project.label_dir).resolve()) != plan.label_root:
        raise ValueError("The project changed after preview")
    if plan.updates:
        plan.backup = str(publish_annotations(plan.updates, plan.expected,
                         Path(project.label_dir) / ".visionace-import-backups"))
    return len(plan.labels), plan.gt_count, plan.classes


def import_annotations(source, project, current_classes, **options):
    """Compatibility API: prepare and apply; UI uses a separate preview step."""
    options.setdefault("policy", "error")
    plan = prepare_import(source, project, current_classes, **options)
    return apply_import(plan, project)

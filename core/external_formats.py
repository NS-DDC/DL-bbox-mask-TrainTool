"""Parse external annotations at original image dimensions without writing files."""

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml

from core.export_manager import ExportManager
from core.class_mapping import plan_model_classes
from core.image_io import read_image
from core.label_manager import LabelItem
from core.project_metadata import load_classes, validate_class_name
from core.save_manager import MASK_EXTENSIONS


class ExternalReader:
    def __init__(self, project, classes, *, use_project_ids=False):
        self.project = project
        self.classes = [dict(cls) for cls in classes]
        self.use_project_ids = use_project_ids
        self.images = {Path(p).stem.casefold(): p for p in project.image_list}
        self.labels = {}
        self.dimensions = {}
        self.origins = {}
        self.formats = set()
        self.mapping = set()
        self.unmatched = set()

    def class_id(self, name, source_id=None):
        name = validate_class_name(name)
        index = next((i for i, cls in enumerate(self.classes)
                      if cls["name"].casefold() == name.casefold()), None)
        if index is None:
            index = len(self.classes)
            if index >= 65535:
                raise ValueError("Too many classes")
            self.classes.append({"name": name, "color": "#00aaff"})
        self.mapping.add((str(source_id) if source_id is not None else "—", name, index))
        return index

    def image(self, reference, source):
        # Metadata filenames only match the already-open project. Never follow
        # paths, URLs, imageData or filesystem locations embedded in labels.
        name = str(reference).replace("\\", "/").rsplit("/", 1)[-1]
        image = self.images.get(Path(name).stem.casefold())
        if image is None:
            self.unmatched.add(f"{source.name}: {name}")
        return image

    def size(self, image, width=None, height=None):
        if image not in self.dimensions:
            pixels = read_image(image)
            if pixels is None:
                raise ValueError(f"Cannot read original image: {image}")
            self.dimensions[image] = (pixels.shape[1], pixels.shape[0])
        size = self.dimensions[image]
        if width is not None or height is not None:
            if (self.number(width), self.number(height)) != size:
                raise ValueError(f"Annotation dimensions {width}x{height} do not match original {size[0]}x{size[1]}: {image}")
        return size

    @staticmethod
    def number(value):
        if isinstance(value, bool):
            raise ValueError("Boolean coordinates are invalid")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Non-finite annotation coordinate")
        return number

    def claim(self, image, source):
        previous = self.origins.get(image)
        if previous is not None and previous != source:
            raise ValueError(f"Multiple annotation files match one image: {previous}, {source}")
        self.origins[image] = source
        self.labels.setdefault(image, [])

    def add(self, image, name, points, kind, source_id=None):
        width, height = self.size(image)
        points = [(self.number(x), self.number(y)) for x, y in points]
        if any(x < 0 or y < 0 or x > width or y > height for x, y in points):
            raise ValueError(f"Coordinates exceed original image bounds: {image}")
        if kind == "bbox":
            if len(points) != 2:
                raise ValueError("A rectangle must have two corners")
            (x1, y1), (x2, y2) = points
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if x1 == x2 or y1 == y2:
                raise ValueError("A rectangle must have positive area")
            points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        elif len(points) < 3 or cv2.contourArea(np.asarray(points, np.float32)) <= 0:
            raise ValueError("A polygon must have at least three vertices and positive area")
        index = self.class_id(name, source_id)
        self.labels[image].append(LabelItem(index, self.classes[index]["name"], kind,
                                           points, self.classes[index]["color"]))

    def yolo(self, source, names):
        image = self.image(source.name, source)
        if image is None:
            return
        self.claim(image, source)
        width, height = self.size(image)
        labels = ExportManager.load_yolo_txt(str(source), width, height, names)
        if names:
            self.classes, _ = plan_model_classes(self.classes, names)
        if not names and labels:
            if self.classes and not self.use_project_ids and any(
                    cls["name"] != f"class_{i}" for i, cls in enumerate(self.classes)):
                raise ValueError("YOLO has no class mapping. Supply classes.txt/data.yaml, or explicitly select 'use project IDs'.")
            for index in range(max(label.class_id for label in labels) + 1):
                if index >= len(self.classes):
                    if self.use_project_ids:
                        raise ValueError(f"YOLO class ID {index} is absent from the project")
                    self.class_id(f"class_{index}", index)
            for label in labels:
                expected_name = f"class_{label.class_id}"
                if label.class_name != expected_name:
                    raise ValueError("Named legacy TXT requires classes.txt/data.yaml")
                label.class_name = self.classes[label.class_id]["name"]
                label.color = self.classes[label.class_id]["color"]
                self.mapping.add((str(label.class_id), label.class_name, label.class_id))
        else:
            for label in labels:
                if label.class_id not in names:
                    raise ValueError(f"YOLO class {label.class_id} is missing from the class mapping")
                index = self.class_id(names[label.class_id], label.class_id)
                label.class_id, label.class_name = index, self.classes[index]["name"]
                label.color = self.classes[index]["color"]
        self.labels[image].extend(labels)
        self.formats.add("YOLO TXT")

    def labelme(self, source, data):
        image = self.image(data.get("imagePath") or source.stem, source)
        if image is None:
            return
        self.claim(image, source)
        self.size(image, data.get("imageWidth"), data.get("imageHeight"))
        for shape in data["shapes"]:
            kind = shape.get("shape_type", "polygon")
            if kind not in {"rectangle", "polygon"}:
                raise ValueError(f"Unsupported LabelMe shape '{kind}' in {source}; no annotations were imported")
            self.add(image, shape["label"], shape["points"], "bbox" if kind == "rectangle" else "polygon")
        self.formats.add("LabelMe JSON")

    def voc(self, source):
        text = source.read_text(encoding="utf-8-sig")
        if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
            raise ValueError(f"XML entities/DTD are not accepted: {source}")
        root = ET.fromstring(text)
        if root.tag != "annotation":
            raise ValueError(f"Not Pascal VOC XML: {source}")
        image = self.image(root.findtext("filename") or source.stem, source)
        if image is None:
            return
        self.claim(image, source)
        self.size(image, root.findtext("size/width"), root.findtext("size/height"))
        for obj in root.findall("object"):
            box = obj.find("bndbox")
            if box is None:
                raise ValueError(f"VOC object has no bounding box: {source}")
            x1, y1, x2, y2 = [self.number(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
            # VOC uses 1-based inclusive pixel bounds; internal edges are 0-based.
            self.add(image, obj.findtext("name"), [(x1 - 1, y1 - 1), (x2, y2)], "bbox")
        self.formats.add("Pascal VOC XML")

    def coco(self, source, data):
        categories = {}
        for category in data["categories"]:
            cid = category["id"]
            if type(cid) is not int or cid in categories:
                raise ValueError(f"Invalid/duplicate COCO category ID: {source}")
            categories[cid] = validate_class_name(category["name"])
        matched, seen = {}, set()
        for item in data["images"]:
            iid = item["id"]
            if type(iid) is not int or iid in seen:
                raise ValueError(f"Invalid/duplicate COCO image ID: {source}")
            seen.add(iid)
            image = self.image(item["file_name"], source)
            if image is not None:
                if image in matched.values():
                    raise ValueError(f"Multiple COCO images match the same filename: {image}")
                self.claim(image, source)
                self.size(image, item.get("width"), item.get("height"))
                matched[iid] = image
        annotation_ids = set()
        for annotation in data["annotations"]:
            aid = annotation["id"]
            if aid in annotation_ids:
                raise ValueError(f"Duplicate COCO annotation ID: {aid}")
            annotation_ids.add(aid)
            if annotation["image_id"] not in seen:
                raise ValueError("COCO annotation refers to a missing image")
            image = matched.get(annotation["image_id"])
            if image is None:
                continue
            cid = annotation["category_id"]
            if cid not in categories:
                raise ValueError(f"COCO category ID {cid} is missing")
            segmentation = annotation.get("segmentation")
            if isinstance(segmentation, dict):
                raise ValueError("COCO RLE masks are not supported; export polygon segmentation instead. No bbox fallback is applied.")
            if segmentation:
                for polygon in segmentation:
                    if len(polygon) < 6 or len(polygon) % 2:
                        raise ValueError("Malformed COCO polygon")
                    self.add(image, categories[cid], list(zip(polygon[::2], polygon[1::2])), "polygon", cid)
            else:
                x, y, w, h = [self.number(n) for n in annotation["bbox"]]
                if w <= 0 or h <= 0:
                    raise ValueError("Invalid COCO bounding box size")
                self.add(image, categories[cid], [(x, y), (x + w, y + h)], "bbox", cid)
        self.formats.add("COCO JSON")

    def gt_masks(self, root):
        if not root.is_dir():
            return
        seen = set()
        for directory in sorted(root.iterdir()):
            if not directory.is_dir():
                continue
            for source in sorted(directory.iterdir()):
                if not source.is_file() or source.suffix.lower() not in MASK_EXTENSIONS:
                    continue
                image = self.image(source.name, source)
                if image is None:
                    continue
                index = self.class_id(directory.name)
                if (image, index) in seen:
                    raise ValueError(f"Multiple GT masks for one image/class: {source}")
                seen.add((image, index))
                mask = read_image(source, cv2.IMREAD_UNCHANGED)
                width, height = self.size(image)
                if mask is None or mask.shape[:2] != (height, width):
                    raise ValueError(f"GT dimensions do not match the original: {source}")
                if mask.ndim == 3:
                    if not np.all(mask[..., :3] == mask[..., :1]):
                        raise ValueError(f"Color-coded class masks need an explicit palette: {source}")
                    mask = mask[..., 0]
                self.labels.setdefault(image, [])
                if mask.any():
                    self.labels[image].append(LabelItem(index, self.classes[index]["name"], "mask",
                        color=self.classes[index]["color"], mask_data=(mask > 0).astype(np.uint8) * 255))
                self.formats.add("Per-class GT masks")


def yolo_names(root):
    candidates = [root, root.parent]
    for directory in candidates:
        if (directory / ".visionace-project.json").exists() or (directory / "classes.txt").exists():
            return {i: cls["name"] for i, cls in enumerate(load_classes(directory))}
    for directory in candidates:
        for name in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml", "obj.names"):
            path = directory / name
            if not path.is_file():
                continue
            if path.suffix == ".names":
                values = path.read_text(encoding="utf-8-sig").splitlines()
            else:
                document = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
                values = document.get("names") if isinstance(document, dict) else None
            if not isinstance(values, (list, dict)):
                raise ValueError(f"Missing YOLO 'names' mapping: {path}")
            pairs = enumerate(values) if isinstance(values, list) else values.items()
            names = {}
            for key, value in pairs:
                index = int(key)
                if isinstance(key, bool) or str(index) != str(key) or not 0 <= index < 65535 or index in names:
                    raise ValueError(f"Invalid YOLO class ID in {path}")
                names[index] = validate_class_name(value)
            if len({name.casefold() for name in names.values()}) != len(names):
                raise ValueError(f"Duplicate YOLO names in {path}")
            return names
    return {}


def read_external(source, project, classes, *, format="auto", use_project_ids=False):
    if not str(source).strip():
        raise ValueError("Select an annotation file or folder first")
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(source)
    reader = ExternalReader(project, classes, use_project_ids=use_project_ids)
    root = source if source.is_dir() else source.parent
    label_root = root / "labels" if (root / "labels").is_dir() else root
    if source.is_file():
        candidates = [source]
    else:
        candidates = sorted(path for path in label_root.rglob("*") if path.is_file()
                            and path.suffix.lower() in {".txt", ".json", ".xml"}
                            and not any(part.startswith(".") or part in {"images", "gt_image"}
                                        for part in path.relative_to(label_root).parts)
                            and path.name.casefold() != "classes.txt")
    for path in candidates:
        suffix = path.suffix.lower()
        if format != "auto" and suffix != {"yolo": ".txt", "voc": ".xml", "labelme": ".json", "coco": ".json"}[format]:
            continue
        try:
            if suffix == ".txt":
                reader.yolo(path, yolo_names(path.parent) or yolo_names(label_root))
            elif suffix == ".xml":
                reader.voc(path)
            else:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict) and "shapes" in data and format in {"auto", "labelme"}:
                    reader.labelme(path, data)
                elif isinstance(data, dict) and {"images", "annotations", "categories"} <= data.keys() and format in {"auto", "coco"}:
                    reader.coco(path, data)
                elif source.is_file() or path.stem.casefold() in reader.images:
                    raise ValueError("Unrecognized annotation JSON format")
        except (ValueError, KeyError, TypeError, ET.ParseError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if source.is_dir():
        reader.gt_masks(root / "gt_image")
    if not reader.labels:
        raise ValueError("No supported annotations match this project's image filenames.")
    return reader

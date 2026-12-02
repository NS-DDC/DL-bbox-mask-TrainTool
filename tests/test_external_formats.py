"""External format and transactional import checks. Run only on GitHub CI."""

import json
from pathlib import Path

import numpy as np
import pytest

from core.image_io import atomic_write_image
from core.export_manager import ExportManager
from core.project_manager import ProjectManager
from core.project_metadata import save_classes, load_classes
from core.import_manager import prepare_import, apply_import


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "프로젝트"
    root.mkdir()
    atomic_write_image(root / "wafer.png", np.zeros((20, 30, 3), np.uint8))
    project = ProjectManager()
    project.open_folder(str(root))
    return project


def labelme(path, **changes):
    data = {"imagePath": "images/wafer.png", "imageWidth": 30, "imageHeight": 20,
            "shapes": [{"label": "defect", "shape_type": "rectangle", "points": [[3, 4], [12, 10]]}]}
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def coco(path, segmentation=None):
    data = {"images": [{"id": 31, "file_name": "train/wafer.png", "width": 30, "height": 20}],
            "categories": [{"id": 17, "name": "defect"}],
            "annotations": [{"id": 99, "image_id": 31, "category_id": 17, "bbox": [3, 4, 9, 6]}]}
    if segmentation is not None:
        data["annotations"][0]["segmentation"] = segmentation
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("kind", ["labelme", "voc", "coco"])
def test_formats_convert_original_coordinates_and_preview_does_not_write(project, tmp_path, kind):
    if kind == "labelme":
        source = labelme(tmp_path / "wafer.json")
    elif kind == "coco":
        source = coco(tmp_path / "instances.json")
    else:
        source = tmp_path / "wafer.xml"
        source.write_text('<annotation><filename>wafer.png</filename><size><width>30</width><height>20</height></size>'
                         '<object><name>defect</name><bndbox><xmin>4</xmin><ymin>5</ymin><xmax>12</xmax><ymax>10</ymax>'
                         '</bndbox></object></annotation>')
    original = Path(project.image_list[0]).read_bytes()
    plan = prepare_import(source, project, [])
    assert list(project.label_dir.iterdir()) == []
    assert len(plan.labels) == 1
    assert next(iter(plan.labels.values()))[0].points == [(3., 4.), (12., 4.), (12., 10.), (3., 10.)]
    apply_import(plan, project)
    loaded = ExportManager.load_yolo_txt(project.get_label_path(project.image_list[0]), 30, 20, {0: "defect"})
    np.testing.assert_allclose(loaded[0].points,
                               [(3., 4.), (12., 4.), (12., 10.), (3., 10.)], atol=2e-5)
    assert Path(project.image_list[0]).read_bytes() == original
    assert Path(plan.backup, "manifest.json").is_file()


def test_coco_multiple_components_stay_polygons_and_sparse_category_maps_by_name(project, tmp_path):
    source = coco(tmp_path / "instances.json", [[1, 1, 5, 1, 5, 5], [10, 10, 15, 10, 15, 15]])
    classes = [{"name": "scratch", "color": "#111111"}, {"name": "defect", "color": "#222222"}]
    plan = prepare_import(source, project, classes)
    labels = next(iter(plan.labels.values()))
    assert len(labels) == 2
    assert all(label.label_type == "polygon" and label.class_id == 1 for label in labels)
    assert ("17", "defect", 1) in plan.mapping


def test_yolo_yaml_names_are_mapped_from_full_list_not_detection_order(project, tmp_path):
    source = tmp_path / "external"
    (source / "labels" / "train").mkdir(parents=True)
    (source / "data.yaml").write_text("names: [scratch, particle, defect]\n")
    (source / "labels" / "train" / "wafer.txt").write_text("2 0.5 0.5 0.2 0.2\n")
    plan = prepare_import(source, project, [])
    assert next(iter(plan.labels.values()))[0].class_id == 2
    assert [c["name"] for c in plan.classes] == ["scratch", "particle", "defect"]


def test_direct_yolo_folder_and_bom_classes_are_supported(project, tmp_path):
    source = tmp_path / "external"
    source.mkdir()
    (source / "classes.txt").write_text("defect\n", encoding="utf-8-sig")
    (source / "wafer.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8-sig")
    plan = prepare_import(source, project, [{"name": "scratch", "color": "#111111"}])
    assert next(iter(plan.labels.values()))[0].class_id == 1


def test_yolo_without_mapping_requires_explicit_project_id_opt_in(project, tmp_path):
    source = tmp_path / "wafer.txt"
    source.write_text("0 0.5 0.5 0.2 0.2\n")
    classes = [{"name": "defect", "color": "#111111"}]
    with pytest.raises(ValueError, match="no class mapping"):
        prepare_import(source, project, classes)
    plan = prepare_import(source, project, classes, use_project_ids=True)
    assert next(iter(plan.labels.values()))[0].class_name == "defect"


@pytest.mark.parametrize("kind", ["dimensions", "outside", "circle", "rle", "xml_entity", "duplicate", "nonfinite"])
def test_invalid_or_unsupported_annotations_fail_without_mutating_project(project, tmp_path, kind):
    source = tmp_path / "wafer.json"
    if kind == "dimensions":
        labelme(source, imageWidth=60)
    elif kind == "outside":
        labelme(source, shapes=[{"label": "defect", "shape_type": "rectangle", "points": [[0, 0], [31, 4]]}])
    elif kind == "circle":
        labelme(source, shapes=[{"label": "defect", "shape_type": "circle", "points": [[3, 4], [5, 6]]}])
    elif kind == "nonfinite":
        labelme(source, shapes=[{"label": "defect", "shape_type": "rectangle", "points": [[float("nan"), 0], [3, 4]]}])
    elif kind == "rle":
        coco(source, {"counts": "abcd", "size": [20, 30]})
    elif kind == "xml_entity":
        source = tmp_path / "wafer.xml"
        source.write_text('<!DOCTYPE annotation [<!ENTITY test "bad">]><annotation/>')
    else:
        labelme(source)
        labelme(tmp_path / "second.json")
        source = tmp_path
    with pytest.raises(ValueError):
        prepare_import(source, project, [])
    assert list(project.label_dir.iterdir()) == []


@pytest.mark.parametrize("policy,expected_count", [("skip", 1), ("append", 2), ("replace", 1)])
def test_existing_policies_and_backups(project, tmp_path, policy, expected_count):
    classes = [{"name": "defect", "color": "#112233"}]
    save_classes(project.label_dir, classes)
    destination = Path(project.get_label_path(project.image_list[0]))
    original = b"0 0.5 0.5 0.2 0.2\n"
    destination.write_bytes(original)
    source = labelme(tmp_path / "wafer.json")
    plan = prepare_import(source, project, classes, policy=policy)
    assert destination.read_bytes() == original
    apply_import(plan, project)
    labels = ExportManager.load_yolo_txt(str(destination), 30, 20, {0: "defect"})
    assert len(labels) == expected_count
    if policy == "skip":
        assert destination.read_bytes() == original
        assert plan.updates == {}
    else:
        backups = list(Path(plan.backup).glob("*.before"))
        assert original in [path.read_bytes() for path in backups]


def test_append_identical_geometry_does_not_duplicate(project, tmp_path):
    source = labelme(tmp_path / "wafer.json")
    plan = prepare_import(source, project, [])
    apply_import(plan, project)
    again = prepare_import(source, project, load_classes(project.label_dir), policy="append")
    assert len(next(iter(again.labels.values()))) == 1


def test_preview_detects_destination_changes_before_any_write(project, tmp_path):
    plan = prepare_import(labelme(tmp_path / "wafer.json"), project, [])
    destination = Path(project.get_label_path(project.image_list[0]))
    destination.write_bytes(b"another tool wrote this")
    with pytest.raises(ValueError, match="changed after preview"):
        apply_import(plan, project)
    assert destination.read_bytes() == b"another tool wrote this"
    assert not (project.label_dir / ".visionace-project.json").exists()


def test_import_io_failure_rolls_back_metadata_and_labels(project, tmp_path, monkeypatch):
    import core.file_transaction as transaction
    classes = [{"name": "scratch", "color": "#111111"}]
    save_classes(project.label_dir, classes)
    metadata = project.label_dir / ".visionace-project.json"
    before = metadata.read_bytes()
    source = labelme(tmp_path / "wafer.json")
    plan = prepare_import(source, project, classes)
    destination = Path(project.get_label_path(project.image_list[0]))
    original_write = transaction.atomic_write_bytes
    failed = []
    def fail_once(path, payload):
        if Path(path) == destination and not failed:
            failed.append(True)
            raise OSError("simulated destination write failure")
        return original_write(path, payload)
    monkeypatch.setattr(transaction, "atomic_write_bytes", fail_once)
    with pytest.raises(OSError, match="simulated"):
        apply_import(plan, project)
    assert metadata.read_bytes() == before
    assert not destination.exists()


def test_image_data_and_metadata_paths_are_not_followed(project, tmp_path):
    source = labelme(tmp_path / "wafer.json", imagePath="../../elsewhere/wafer.png", imageData="not-base64")
    plan = prepare_import(source, project, [])
    assert list(plan.labels) == project.image_list


def test_append_deduplicates_at_saved_yolo_precision(project, tmp_path):
    source = labelme(tmp_path / "wafer.json", shapes=[{"label": "defect", "shape_type": "rectangle",
                        "points": [[1.234567, 2.345678], [11.123456, 13.765432]]}])
    apply_import(prepare_import(source, project, []), project)
    again = prepare_import(source, project, load_classes(project.label_dir), policy="append")
    assert len(next(iter(again.labels.values()))) == 1

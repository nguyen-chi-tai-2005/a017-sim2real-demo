"""TV4 tests on independent, deterministic fixtures."""

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.style_transfer.check_quality import audit, edge_recall
from src.style_transfer.cyclegan_runner import (
    FOLDS,
    prepare_unpaired_folder,
    require_verified_split,
    seeded_training,
)
from src.style_transfer.fda import BETAS, fda_source_to_target_np, run_fda_batch
from src.style_transfer.measure_fid import validate_matched


def make_image(path: Path, value: int, size: tuple[int, int] = (32, 33)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (value, value, value)).save(path)


def test_fda_preserves_geometry_and_uses_dc_when_radius_is_zero() -> None:
    src = np.full((31, 35, 3), 45, dtype=np.uint8)
    src[6:10, 7:14] = (75, 65, 55)
    real = np.broadcast_to(np.array([70, 80, 90], dtype=np.uint8), (41, 37, 3))
    transformed = fda_source_to_target_np(src, real, 0.005)
    assert transformed.shape == src.shape
    assert transformed.dtype == src.dtype
    np.testing.assert_allclose(transformed.mean(axis=(0, 1)), [70, 80, 90], atol=0.5)
    np.testing.assert_array_equal(transformed[7, 8] - transformed[0, 0], [30, 20, 10])
    np.testing.assert_array_equal(src, fda_source_to_target_np(src, real, 0))
    with pytest.raises(ValueError, match="beta"):
        fda_source_to_target_np(src, real, float("nan"))
    with pytest.raises(ValueError, match="RGB uint8"):
        fda_source_to_target_np(src.astype(float), real)


def test_fda_own_reference_recovers_odd_even_and_tiny_images() -> None:
    rng = np.random.default_rng(42)
    for shape in ((1, 2, 3), (16, 18, 3), (15, 17, 3), (16, 19, 3)):
        src = rng.integers(0, 256, size=shape, dtype=np.uint8)
        np.testing.assert_array_equal(src, fda_source_to_target_np(src, src, 0.5))


def test_sweep_records_identical_pairing_and_isolates_corrupt_source(tmp_path: Path) -> None:
    sim, real = tmp_path / "sim", tmp_path / "real"
    make_image(sim / "sequence/1.png", 60)
    make_image(sim / "sequence/2.png", 100)
    (sim / "broken.png").write_bytes(b"not an image")
    make_image(real / "reference_1.png", 120)
    make_image(real / "reference_2.png", 90)
    files_before = {name: (sim / name).read_bytes() for name in ("broken.png", "sequence/1.png")}
    outputs = {beta: tmp_path / str(beta) for beta in BETAS}
    gallery = tmp_path / "gallery"
    report = run_fda_batch(sim, real, outputs, seed=13, gallery=gallery)
    repeated = run_fda_batch(sim, real, {beta: tmp_path / f"again_{beta}" for beta in BETAS}, seed=13)
    pairs = [[(row["file_name"], row["reference"]) for row in method["images"]]
             for result in (report, repeated) for method in result["methods"].values()]
    assert all(pair == pairs[0] for pair in pairs)
    for method in report["methods"].values():
        assert (method["success"], method["failed"], method["resolutions"]) == (2, 1, [(32, 33)])
    with Image.open(gallery / "sequence/1.png.png") as grid:
        assert grid.width == 5 * 320
    with pytest.raises(ValueError, match="overlaps"):
        run_fda_batch(sim, real, {0.01: sim / "outputs"})
    assert all((sim / name).read_bytes() == content for name, content in files_before.items())


def test_sweep_resizes_reference_once_without_changing_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim, real = tmp_path / "sim", tmp_path / "real"
    sim.mkdir()
    real.mkdir()
    rng = np.random.default_rng(42)
    source = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    reference = rng.integers(0, 256, size=(72, 96, 3), dtype=np.uint8)
    Image.fromarray(source).save(sim / "frame.png")
    Image.fromarray(reference).save(real / "reference.png")
    expected = {beta: fda_source_to_target_np(source, reference, beta) for beta in BETAS}

    sizes = []
    original_resize = Image.Image.resize

    def count_resize(image, size, *args, **kwargs):
        sizes.append(size)
        return original_resize(image, size, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", count_resize)
    outputs = {beta: tmp_path / str(beta) for beta in BETAS}
    run_fda_batch(sim, real, outputs)
    assert sizes == [(80, 64)]
    for beta, directory in outputs.items():
        with Image.open(directory / "frame.png") as image:
            np.testing.assert_array_equal(np.asarray(image), expected[beta])


def test_prepare_rejects_pixel_duplicates_even_with_different_names(tmp_path: Path) -> None:
    paths = [tmp_path / split for split in FOLDS]
    for index, folder in enumerate(paths):
        make_image(folder / f"{index}.png", index * 30)
    shutil.copy2(paths[0] / "0.png", paths[2] / "2.png")
    target = tmp_path / "unpaired"
    with pytest.raises(ValueError, match="pixel_sha256"):
        prepare_unpaired_folder(*paths[:3], target, paths[3], independent_images=True)
    assert not target.exists()


def test_prepare_checks_sequence_overlap_and_manifest_integrity(tmp_path: Path) -> None:
    paths = [tmp_path / split for split in FOLDS]
    for index, folder in enumerate(paths):
        make_image(folder / "scene/frame.png", index * 30)
    groups = tmp_path / "groups.csv"
    with groups.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "file_name", "group"])
        writer.writerows((split, "scene/frame.png", "sceneA" if split.endswith("A") else split)
                         for split in FOLDS)
    target = tmp_path / "unpaired"
    with pytest.raises(ValueError, match="leakage.*group"):
        prepare_unpaired_folder(*paths[:3], target, paths[3], groups)
    groups.write_text(
        "split,file_name,group\n" + "".join(f"{split},scene/frame.png,{split}_sequence\n" for split in FOLDS),
        encoding="utf-8",
    )
    prepare_unpaired_folder(*paths[:3], target, paths[3], groups)
    assert require_verified_split(target)["split_verification"] == "sequence"
    make_image(target / "testA/scene/frame.png", 180)
    with pytest.raises(ValueError, match="Prepared pixels changed"):
        require_verified_split(target)


def test_fid_requires_same_ids_even_if_counts_match() -> None:
    original = {"a.png": Path("sim/a.png"), "b.png": Path("sim/b.png")}
    validate_matched(original, {"FDA": dict(original)})
    with pytest.raises(ValueError, match="missing=.*b.png.*extra=.*c.png"):
        validate_matched(original, {"FDA": {"a.png": Path("a.png"), "c.png": Path("c.png")}})


@pytest.mark.parametrize("fails", [False, True])
def test_seeded_training_restores_child_environment(tmp_path: Path, fails: bool) -> None:
    script = tmp_path / "train.py"
    source = (
        "from pathlib import Path\n"
        "import sys\n"
        "assert Path.cwd() == Path(__file__).parent\n"
        "assert Path(sys.path[0]) == Path(__file__).parent\n"
        "assert sys.argv[1:] == ['--test-flag']\n"
    )
    if fails:
        source += "raise RuntimeError('training failed')\n"
    script.write_text(source, encoding="utf-8")
    original_directory, original_path, original_argv = Path.cwd(), sys.path.copy(), sys.argv
    if fails:
        with pytest.raises(RuntimeError, match="training failed"):
            seeded_training(tmp_path, 42, "cpu", ["--test-flag"])
    else:
        seeded_training(tmp_path, 42, "cpu", ["--test-flag"])
    assert (Path.cwd(), sys.path) == (original_directory, original_path)
    assert sys.argv is original_argv


def test_edge_recall_allows_configurable_pixel_shift() -> None:
    before = np.zeros((32, 40, 3), dtype=np.uint8)
    before[:, 16:] = 255
    after = np.zeros_like(before)
    after[:, 18:] = 255
    assert edge_recall(before, after) == 0.0
    assert edge_recall(before, after, radius_px=2) == 1.0
    assert edge_recall(before, np.zeros_like(before), radius_px=2) == 0.0
    with pytest.raises(ValueError, match="nonnegative"):
        edge_recall(before, after, radius_px=-1)


def test_edge_recall_distinguishes_weak_edges_from_missing_edges() -> None:
    before = np.zeros((32, 40, 3), dtype=np.uint8)
    before[:, 16:] = 255
    weak = np.zeros_like(before)
    weak[:, 16:] = 20
    empty = np.zeros_like(before)
    assert edge_recall(before, weak) == 0.0
    assert edge_recall(before, weak, canny_thresholds=(10, 30)) == 1.0
    assert edge_recall(before, empty, canny_thresholds=(10, 30)) == 0.0
    assert edge_recall(empty, weak, canny_thresholds=(10, 30)) is None
    with pytest.raises(ValueError, match="LOW < HIGH"):
        edge_recall(before, weak, canny_thresholds=(30, 10))


def test_quality_reports_gt_and_raster_issues_and_renders_overlay(tmp_path: Path) -> None:
    sim, styled = tmp_path / "sim", tmp_path / "styled"
    frame = np.zeros((33, 32, 3), dtype=np.uint8)
    frame[11:18, 11:18] = 220
    make_image(sim / "a.png", 0)
    Image.fromarray(frame).save(sim / "a.png")
    make_image(styled / "a.png", 120)
    for name in ("bad.png", "wrong_size.png", "invalid.tiff", "missing.png"):
        make_image(sim / name, 100)
    make_image(styled / "wrong_size.png", 100, (40, 40))
    (styled / "bad.png").write_bytes(b"broken")
    make_image(styled / "unknown.png", 30)
    Image.fromarray(np.full((33, 32), 300, dtype=np.uint16)).save(styled / "invalid.tiff")
    coco = tmp_path / "gt.json"
    images = [{"file_name": name, "id": index, "width": 32, "height": 33}
              for index, name in enumerate(("a.png", "bad.png", "wrong_size.png", "invalid.tiff", "missing.png"), 1)]
    coco.write_text(json.dumps({
        "images": [*images, {**images[0], "file_name": "duplicated.png"}],
        "categories": [{"id": 10, "name": "traffic sign"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [8, 8, 15, 15]},
            {"id": 2, "image_id": 88, "category_id": 10, "bbox": [0, 0, 5, 5]},
            {"id": 3, "image_id": 1, "category_id": 10, "bbox": [40, 0, 5, 5]},
        ],
    }), encoding="utf-8")
    before = coco.read_bytes()
    gallery = tmp_path / "gallery"
    report = audit(sim, styled, coco, gallery, 10, 35, 30, 0.65)
    assert report["thresholds"]["edge_radius_px"] == 1
    assert report["thresholds"]["canny_thresholds"] == [50, 120]
    expected = {
        "brightness_shift", "structure_change", "object_structure_change", "corrupted_stylized",
        "resolution_mismatch", "annotation_resolution_mismatch", "missing_stylized",
        "image_id_mismatch", "invalid_pixels_stylized", "annotation_mismatch",
    }
    assert expected <= report["flags"].keys()
    assert [issue["type"] for issue in report["annotation_issues"]] == [
        "image_id_mismatch", "annotation_mismatch", "annotation_mismatch",
    ]
    assert report["images"][0]["suspect_annotations"][0]["id"] == 1
    assert report["images"][0]["suspect_annotations"][0]["category_id"] == 9
    assert (gallery / "a.png.png").is_file()
    assert coco.read_bytes() == before

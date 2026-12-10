"""Read paired local evidence without loading models or extracting archives."""

from __future__ import annotations

import io
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw
from app.runtime import resolve_source

from src.evaluation.gt_normalization import normalize_coco_gt
from src.qa.matching import match_tp_fp_fn

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "raw": "Sim gốc",
    "fda": "FDA · β 0.01",
    "hybrid_pad_off": "FDA → ControlNet",
    "hybrid_background": "Hybrid · bảo vệ bbox",
    "pretrained": "ControlNet pretrained",
    "lora": "ControlNet + LoRA pilot",
}
METHODS = {
    "background": ("raw", "fda", "hybrid_pad_off", "hybrid_background"),
    "lora": ("raw", "pretrained", "lora"),
}


@dataclass(frozen=True)
class Asset:
    path: Path
    member: str | None = None

    def read(self) -> bytes:
        if self.member is None:
            return self.path.read_bytes()
        with ZipFile(self.path) as archive:
            return archive.read(self.member)


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def find_asset(root: Path, relative: str) -> Asset | None:
    """Prefer active exact path; otherwise use its known archive, never a similar run."""
    path = root / "outputs" / relative
    if path.is_file():
        return Asset(path)
    experiment = relative.split("/", 1)[0]
    archive = root / "outputs/archives" / f"{experiment}.zip"
    if archive.is_file():
        with ZipFile(archive) as zf:
            if relative in zf.namelist():
                return Asset(archive, relative)
    return None


def evidence(root: Path, experiment: str) -> dict:
    return read_json(root / f"outputs/metrics/lead2_week2/{experiment}/summary.json", {})


def catalog(root: Path, experiment: str) -> list[dict]:
    manifest = read_json(root / "data/splits/manifest.json", {})
    result = []
    for row in manifest.get("images", []):
        # Both paired experiments were evaluated on train/val only.
        if row.get("split") not in {"train", "val"}:
            continue
        stem = Path(row["file_name"]).stem
        routes = {
            "raw": f"local_tv3_demo40/{stem}.jpg",
            "fda": f"lead2_hybrid_fda_s020/input_fda_trainval/{stem}.jpg",
            "hybrid_pad_off": f"lead2_hybrid_geometry_diagnostics/ablation_pad/off/{stem}.png",
            "hybrid_background": f"lead2_background_hybrid/images/{stem}.png",
            "pretrained": f"lead2_lora_pilot/comparison/pretrained/{stem}.png",
            "lora": f"lead2_lora_pilot/comparison/lora/{stem}.png",
        }
        assets = {k: find_asset(root, routes[k]) for k in METHODS[experiment]}
        result.append({**row, "stem": stem, "assets": assets})
    return result


def load_gt(root: Path) -> dict | None:
    asset = find_asset(root, "lead2_hybrid_fda_s020/trainval_gt.json")
    if asset is None:
        path = root / "outputs/lead2_lora_pilot/comparison/trainval_gt.json"
        asset = Asset(path) if path.is_file() else None
    if asset is None:
        return None
    normalized, _ = normalize_coco_gt(
        json.loads(asset.read()), van_policy="car", min_box_side_px=4.0
    )
    return normalized


def metric_rows(summary: dict, split: str, methods: tuple) -> list[dict]:
    reports = summary.get("reports", {}).get(split, {})
    raw = reports.get("raw", {}).get("after", {}).get("mAP_50_95")
    rows = []
    for method in methods:
        score = reports.get(method, {}).get("after")
        if score is None:
            continue
        retained = score.get("retention", {}).get("iou_50", {})
        rows.append(
            {
                "Phương pháp": LABELS[method],
                "Số ảnh": score["num_images"],
                "mAP50:95": score["mAP_50_95"],
                "Δ mAP vs Sim (điểm %)": round(score["mAP_50_95"] - raw, 2)
                if raw is not None
                else None,
                "AP small": score.get("AP_small"),
                "Recall (%)": retained.get("recall_pct"),
                "Retention (%)": retained.get("retention_rate_pct"),
            }
        )
    return rows


def image(asset: Asset) -> Image.Image:
    with Image.open(io.BytesIO(asset.read())) as im:
        return im.convert("RGB")


def overlay(im: Image.Image, annotations: list[dict], label="GT") -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    for box in annotations:
        x, y, w, h = box["bbox"]
        draw.rectangle((x, y, x + w, y + h), outline="#2563eb", width=2)
        draw.text((x + 2, max(0, y - 13)), label, fill="#2563eb", stroke_width=0)
    return out


def qa_panel(im: Image.Image, gts: list, predictions: list, names: dict):
    """Same greedy class-aware matching as the repository QA tool (conf .40/IoU .50)."""
    active_classes = set(names)
    # Only annotated classes are scored, matching the saved evaluation protocol.
    preds = [
        p for p in predictions if p.get("score", 0) >= 0.4 and p["category_id"] in active_classes
    ]
    ignored = sum(
        p.get("score", 0) >= 0.4 and p["category_id"] not in active_classes for p in predictions
    )
    tp, fp, fn = match_tp_fp_fn(gts, preds, 0.5)
    out = im.copy()
    draw = ImageDraw.Draw(out)
    for label, boxes, color in (
        ("FN", fn, "#facc15"),
        ("FP", fp, "#ef4444"),
        ("TP", tp, "#22c55e"),
    ):
        for box in boxes:
            x, y, w, h = box["bbox"]
            draw.rectangle((x, y, x + w, y + h), outline=color, width=2)
            draw.text(
                (x + 2, max(0, y - 13)),
                f"{label} {names[box['category_id']]}",
                fill=color,
                stroke_width=1,
                stroke_fill="#111827",
            )
    return out, {"TP": len(tp), "FP": len(fp), "FN": len(fn), "Ngoài lớp GT": ignored}


def predictions(root: Path, experiment: str, method: str) -> list | None:
    folder = (
        "lead2_background_hybrid/prelabels"
        if experiment == "background"
        else "lead2_lora_pilot/comparison/prelabels"
    )
    return read_json(root / f"outputs/{folder}/{method}.json")


def week2_summary(root: Path) -> dict:
    """Load Lead 1 Week 2 consolidated cross-member summary JSON if present."""
    return read_json(root / "outputs/metrics/week2_consolidated_summary.json", {})


def tv5_qa_summary(root: Path) -> dict:
    """Load TV5 Week 2 multi-method small-object & CVAT audit summary JSON if present."""
    return read_json(root / "outputs/metrics/tv5_week2_qa_summary.json", {})


def luong2_gallery(root: Path) -> list[Path]:
    """List curated Real BDD100K Luồng 2 visual comparison panels shipped in Git."""
    folder = root / "docs/qa_samples_luong2"
    return sorted(folder.glob("*.jpg")) if folder.is_dir() else []


def klein_catalog(root: Path, split: str = "val") -> list[dict]:
    """Expose only the explicitly selected, verified Klein run with its paired Sim source."""
    folder = root / "outputs/klein_realism_pilot"
    if split not in {"val", "test"}:
        raise ValueError("Klein demo split must be val or test")
    if split == "test":
        folder = folder / "test_frozen"
    assessment = read_json(folder / "assessment.json", {})
    run_name = assessment.get("selected_run")
    if not run_name or Path(run_name).name != run_name:
        return []
    selected = folder / run_name
    protocol = read_json(selected / "protocol.json", {})
    if protocol.get("training") is not False or protocol.get("split") != split:
        return []
    if split == "test":
        lock = read_json(folder / "test_lock.json", {})
        if (not lock.get("sha256") or protocol.get("locked_validation_protocol_sha256") != lock["sha256"]
                or len(protocol.get("runs", [])) != lock.get("test_count")):
            return []
    sources = {row["id"]: row for row in protocol.get("sources", [])}
    previous = root / "outputs/pretrained_realism_val_pilot/realistic_vision_preserve"
    previous_protocol = read_json(previous / "run_metadata.json", {})
    result = []
    for row in protocol.get("runs", []):
        source = sources.get(row["image_id"])
        if source is None or source.get("split") != split:
            continue
        original = resolve_source(root, source)
        output = selected / f"{Path(source['file_name']).stem}.png"
        if not original.is_relative_to(root.resolve()) or not original.is_file() or not output.is_file():
            continue
        if hashlib.sha256(original.read_bytes()).hexdigest() != source.get("sha256"):
            continue
        if hashlib.sha256(output.read_bytes()).hexdigest() != row.get("output_sha256"):
            continue
        paths = {"original": original}
        prior = previous / Path(source["file_name"]).name
        if prior.is_file():
            paths["previous"] = prior
        paths["klein"] = output
        result.append({"id": source["id"], "name": Path(source["file_name"]).name,
                       "paths": paths, "protocol": protocol, "previous_protocol": previous_protocol,
                       "seconds": row.get("seconds")})
    return result

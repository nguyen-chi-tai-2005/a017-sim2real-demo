"""Lead 1 Week 2 Integrity Audit & Cross-Member Metrics Consolidation CLI.

Aggregates verified metrics across all 5 members into a single canonical JSON & Markdown
summary (`outputs/metrics/week2_consolidated_summary.{json,md}`) without fabricating
missing binary runs:
  - TV3 Week 2 10-class Sim/Real dataset & condition-pair leakage audit.
  - TV4 FDA (`beta in {0.005, 0.01, 0.03}`) + Clean-FID + Consistency Gate.
  - Lead 2 Week 2 Protection Ablation, Hybrid FDA->ControlNet, Background Hybrid & LoRA.
  - Lead 1 Luong 2 Downstream Pilot & Real BDD100K domain transfer audit.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.taxonomy import UNIFIED_CLASSES
from src.evaluation.gt_normalization import normalize_coco_gt

LOCKED_YOLOV8M_SHA256 = "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def audit_tv3_week2(root: Path) -> dict[str, Any]:
    """Audit TV3's Week 2 10-class Sim/Real annotations, condition pairs, and FDA report."""
    sim_path = root / "data/processed/sim_week2_merged/sim_week2_bdd10.json"
    real_val_path = root / "data/raw/bdd100k_real_val/annotations.json"
    pairs_path = root / "data/splits/week2_condition_pairs.json"
    fda_rep_path = root / "data/reports/week2_fda_329_report.json"

    result: dict[str, Any] = {
        "available": False,
        "sim_week2": {},
        "real_bdd100k_val": {},
        "condition_pairs": {},
        "fda_329_report": {},
        "local_image_readiness": {},
        "caveats": [],
    }

    sim_raw = _read_json(sim_path)
    if sim_raw is not None:
        result["available"] = True
        by_split: dict[str, Any] = {}
        for split in ("all", "train", "val", "test"):
            norm, _ = normalize_coco_gt(sim_raw, van_policy="car", min_box_side_px=4.0, split=split)
            counts = Counter(int(a["category_id"]) for a in norm["annotations"])
            by_split[split] = {
                "num_images": len(norm["images"]),
                "num_annotations": len(norm["annotations"]),
                "active_classes": len(counts),
                "per_class": {UNIFIED_CLASSES[cid]: counts.get(cid, 0) for cid in UNIFIED_CLASSES},
            }
        sources = Counter(
            im.get("source_dataset") or im.get("source") or "unknown"
            for im in sim_raw.get("images", [])
        )
        result["sim_week2"] = {
            "path": str(sim_path.relative_to(root)),
            "sources": dict(sorted(sources.items())),
            "splits": by_split,
        }
        if by_split["train"]["active_classes"] < 10:
            result["caveats"].append(
                f"sim_week2_merged train split covers {by_split['train']['active_classes']}/10 "
                f"classes (val covers {by_split['val']['active_classes']}/10); extra sources "
                "(SHIFT/CARLA/UrbanSyn) are held in val per TV3 Week 2 protocol."
            )

    real_raw = _read_json(real_val_path)
    if real_raw is not None:
        norm_real, _ = normalize_coco_gt(real_raw, van_policy="car", min_box_side_px=4.0, split="all")
        counts_r = Counter(int(a["category_id"]) for a in norm_real["annotations"])
        result["real_bdd100k_val"] = {
            "path": str(real_val_path.relative_to(root)),
            "num_images": len(norm_real["images"]),
            "num_annotations": len(norm_real["annotations"]),
            "active_classes": len(counts_r),
            "per_class": {UNIFIED_CLASSES[cid]: counts_r.get(cid, 0) for cid in UNIFIED_CLASSES},
        }

    pairs = _read_json(pairs_path)
    if pairs is not None:
        raw_pairs = pairs.get("pairs", {})
        if isinstance(raw_pairs, dict):
            num_pairs = len(raw_pairs)
            unique_real = {v for v in raw_pairs.values() if isinstance(v, str)}
        else:
            num_pairs = len(raw_pairs)
            unique_real = {
                p.get("real_file") or p.get("real_file_name")
                for p in raw_pairs
                if isinstance(p, dict)
            }
            unique_real.discard(None)
        result["condition_pairs"] = {
            "path": str(pairs_path.relative_to(root)),
            "num_pairs": num_pairs,
            "unique_real_refs": len(unique_real),
            "summary": pairs.get("summary", {}),
        }

    fda_rep = _read_json(fda_rep_path)
    if fda_rep is not None:
        m = fda_rep.get("methods", {}).get("fda_0.01", {})
        result["fda_329_report"] = {
            "path": str(fda_rep_path.relative_to(root)),
            "pairing_mode": fda_rep.get("pairing_mode"),
            "success": m.get("success"),
            "failed": m.get("failed"),
            "seconds_per_image": round(float(m.get("seconds_per_image", 0.0)), 4)
            if m.get("seconds_per_image") is not None
            else None,
        }

    for key, rel in (
        ("sim_week2_images", "data/processed/sim_week2_merged/images"),
        ("bdd100k_real_val_images", "data/raw/bdd100k_real_val/images"),
        ("bdd100k_style_ref_images", "data/raw/bdd100k_style_ref/images"),
    ):
        folder = root / rel
        cnt = (
            sum(
                1
                for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if folder.is_dir()
            else 0
        )
        result["local_image_readiness"][key] = cnt

    return result


def audit_lead2_week2(
    root: Path, expected_sha256: str = LOCKED_YOLOV8M_SHA256
) -> dict[str, Any]:
    """Audit Lead 2's canonical Week 2 evidence bundle and SHA-256 integrity."""
    base = root / "outputs/metrics/lead2_week2"
    stages = ("demo40", "hybrid_fda", "geometry", "background", "lora")
    audit: dict[str, Any] = {
        "expected_detector_sha256": expected_sha256,
        "all_sha256_verified": True,
        "stages": {},
    }

    for stage in stages:
        summary = _read_json(base / stage / "summary.json")
        if summary is None:
            continue
        proto = summary.get("protocol", {})
        sha = proto.get("detector_weights_sha256") or proto.get("weights_sha256")
        sha_ok = sha == expected_sha256
        if not sha_ok:
            audit["all_sha256_verified"] = False

        stage_reports: dict[str, dict[str, Any]] = {}
        integrity_warnings: list[str] = []
        for split_name, methods in summary.get("reports", {}).items():
            split_out: dict[str, Any] = {}
            for method_name, rep in methods.items():
                meta = rep.get("metadata", {})
                integrity_warnings.extend(meta.get("integrity_warnings", []))
                after = rep.get("after", {})
                delta = rep.get("delta", {})
                ret50 = after.get("retention", {}).get("iou_50", {})
                split_out[method_name] = {
                    "num_images": after.get("num_images"),
                    "mAP_50_95": after.get("mAP_50_95"),
                    "delta_mAP_50_95": delta.get("delta_mAP_50_95", delta.get("mAP_50_95")),
                    "mAP_50": after.get("mAP_50"),
                    "AP_small": after.get("AP_small"),
                    "AP_medium": after.get("AP_medium"),
                    "AP_large": after.get("AP_large"),
                    "retention_iou50_pct": ret50.get("retention_rate_pct"),
                    "recall_iou50_pct": ret50.get("recall_pct"),
                }
            stage_reports[split_name] = split_out

        stage_entry: dict[str, Any] = {
            "detector_weights_sha256": sha,
            "sha256_matches_locked": sha_ok,
            "integrity_warnings": integrity_warnings,
            "validation_selection": summary.get("selection", {}).get("selected_candidate"),
            "reports": stage_reports,
        }
        if stage == "lora":
            kid = _read_json(base / "lora/kid_summary.json")
            if kid is not None:
                stage_entry["kid_x1000"] = {
                    k: v.get("KID_x1000") for k, v in kid.get("methods", {}).items()
                }
        audit["stages"][stage] = stage_entry

    return audit


def build_consolidated_summary(root: Path) -> dict[str, Any]:
    """Build single canonical Week 2 summary across all 5 members."""
    tv3 = audit_tv3_week2(root)
    lead2 = audit_lead2_week2(root)

    # Collect demo40 all-split leaderboard (Raw, FDA 0.005/0.01/0.03, ControlNet s=0.40)
    demo40_rows: list[dict[str, Any]] = []
    cn_all = _read_json(root / "outputs/metrics/demo40_sd15_controlnet_all.json")
    cn_cons = _read_json(root / "outputs/metrics/consistency_demo40_sd15_controlnet.json")

    if cn_all is not None:
        b = cn_all["before"]
        b_ret = b["retention"]["iou_50"]
        demo40_rows.append(
            {
                "method": "Raw Sim (VKITTI2 demo40)",
                "owner": "Baseline",
                "num_images": b["num_images"],
                "mAP_50_95": b["mAP_50_95"],
                "delta_mAP_50_95": 0.0,
                "mAP_50": b["mAP_50"],
                "AP_small": b["AP_small"],
                "AP_medium": b["AP_medium"],
                "AP_large": b["AP_large"],
                "retention_iou50_pct": b_ret["retention_rate_pct"],
                "recall_iou50_pct": b_ret["recall_pct"],
                "label_preservation_pct": None,
            }
        )

    for beta in ("0.005", "0.01", "0.03"):
        ev = _read_json(root / f"outputs/metrics/tv4_demo40/eval_{beta}_all.json")
        cons = _read_json(root / f"outputs/metrics/consistency_demo40_fda_{beta}.json")
        if ev is not None:
            a = ev["after"]
            d = ev["delta"]
            ret = a["retention"]["iou_50"]
            demo40_rows.append(
                {
                    "method": f"FDA (beta={beta}, BDD100K ref40)",
                    "owner": "TV4",
                    "num_images": a["num_images"],
                    "mAP_50_95": a["mAP_50_95"],
                    "delta_mAP_50_95": d.get("delta_mAP_50_95", d.get("mAP_50_95", 0.0)),
                    "mAP_50": a["mAP_50"],
                    "AP_small": a["AP_small"],
                    "AP_medium": a["AP_medium"],
                    "AP_large": a["AP_large"],
                    "retention_iou50_pct": ret["retention_rate_pct"],
                    "recall_iou50_pct": ret["recall_pct"],
                    "label_preservation_pct": cons.get("label_preservation_rate_pct")
                    if cons
                    else None,
                }
            )

    if cn_all is not None:
        a = cn_all["after"]
        d = cn_all["delta"]
        ret = a["retention"]["iou_50"]
        demo40_rows.append(
            {
                "method": "SD1.5 + ControlNet Canny (s=0.40, off)",
                "owner": "Lead 2",
                "num_images": a["num_images"],
                "mAP_50_95": a["mAP_50_95"],
                "delta_mAP_50_95": d.get("delta_mAP_50_95", d.get("mAP_50_95", 0.0)),
                "mAP_50": a["mAP_50"],
                "AP_small": a["AP_small"],
                "AP_medium": a["AP_medium"],
                "AP_large": a["AP_large"],
                "retention_iou50_pct": ret["retention_rate_pct"],
                "recall_iou50_pct": ret["recall_pct"],
                "label_preservation_pct": cn_cons.get("label_preservation_rate_pct")
                if cn_cons
                else None,
            }
        )

    # Add Lead 2 Week 2 demo40 smoothstep protection rows if present
    l2_demo40_all = lead2.get("stages", {}).get("demo40", {}).get("reports", {}).get("all", {})
    for key, label in (
        ("s0.30_smoothstep", "SD1.5 ControlNet (s=0.30, protect-small smoothstep)"),
        ("s0.40_smoothstep", "SD1.5 ControlNet (s=0.40, protect-small smoothstep)"),
    ):
        row = l2_demo40_all.get(key)
        if row:
            demo40_rows.append(
                {
                    "method": label,
                    "owner": "Lead 2 (W2)",
                    "num_images": row["num_images"],
                    "mAP_50_95": row["mAP_50_95"],
                    "delta_mAP_50_95": row["delta_mAP_50_95"],
                    "mAP_50": row["mAP_50"],
                    "AP_small": row["AP_small"],
                    "AP_medium": row["AP_medium"],
                    "AP_large": row["AP_large"],
                    "retention_iou50_pct": row["retention_iou50_pct"],
                    "recall_iou50_pct": row["recall_iou50_pct"],
                    "label_preservation_pct": None,
                }
            )

    # Luong 2 pilot & Real BDD100K audit
    luong2_pilot = _read_json(
        root / "outputs/metrics/luong2_demo40_pilot/luong2_real_bdd100k_eval.json"
    )
    luong2_real_transfer = _read_json(
        root / "outputs/metrics/luong2_demo40_pilot/real_bdd100k_transfer_comparison.json"
    )
    real_ref40_audit = _read_json(root / "outputs/metrics/real_bdd100k_ref40_audit.json")

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_detector_sha256": LOCKED_YOLOV8M_SHA256,
        "demo40_leaderboard_all": demo40_rows,
        "tv3_week2_audit": tv3,
        "lead2_week2_audit": lead2,
        "luong2_pilot_eval": luong2_pilot,
        "luong2_real_transfer_audit": luong2_real_transfer,
        "real_bdd100k_ref40_yolov8m_audit": real_ref40_audit,
    }


def format_consolidated_markdown(summary: dict[str, Any]) -> str:
    """Format a compact Markdown summary table from consolidated JSON."""
    lines = [
        "# Week 2 Consolidated Metrics & Integrity Audit (Lead 1)",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Locked Pre-labeler SHA-256:** `{summary['locked_detector_sha256']}`",
        f"- **Lead 2 Bundle SHA-256 Verified:** `{summary['lead2_week2_audit']['all_sha256_verified']}`",
        "",
        "## 1. Luồng 1 — Demo40 Cross-Method Leaderboard (`all`, n=40, 451 GT)",
        "",
        "| Method | Owner | mAP@[50:95] | ΔmAP | mAP@50 | AP_small | AP_medium | AP_large | Retention@0.5 | Recall@0.5 | Label Pres. |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary.get("demo40_leaderboard_all", []):
        lp = f"{r['label_preservation_pct']:.2f}%" if r["label_preservation_pct"] is not None else "—"
        lines.append(
            f"| {r['method']} | {r['owner']} | {r['mAP_50_95']:.2f} | {r['delta_mAP_50_95']:+.2f} | "
            f"{r['mAP_50']:.2f} | {r['AP_small']:.2f} | {r['AP_medium']:.2f} | {r['AP_large']:.2f} | "
            f"{r['retention_iou50_pct']:.2f}% | {r['recall_iou50_pct']:.2f}% | {lp} |"
        )

    tv3 = summary.get("tv3_week2_audit", {})
    if tv3.get("available"):
        sim_all = tv3["sim_week2"]["splits"]["all"]
        real_val = tv3.get("real_bdd100k_val", {})
        lines.extend(
            [
                "",
                "## 2. TV3 Week 2 10-Class Dataset Audit",
                "",
                f"- **Sim Week 2 Merged:** `{sim_all['num_images']}` images, `{sim_all['num_annotations']}` GT boxes, **`{sim_all['active_classes']}/10` classes** (`sources`: {tv3['sim_week2']['sources']}).",
                f"- **Real BDD100K Val:** `{real_val.get('num_images', 0)}` images, `{real_val.get('num_annotations', 0)}` GT boxes, **`{real_val.get('active_classes', 0)}/10` classes**.",
                f"- **Condition Pairs:** `{tv3.get('condition_pairs', {}).get('num_pairs', 0)}` pairs across `{tv3.get('condition_pairs', {}).get('unique_real_refs', 0)}` unique real references.",
                f"- **Local Image Readiness:** {tv3.get('local_image_readiness', {})}",
            ]
        )
        for cav in tv3.get("caveats", []):
            lines.append(f"- *Caveat:* {cav}")

    l2_eval = summary.get("luong2_pilot_eval")
    if l2_eval is not None:
        b = l2_eval["before"]
        a = l2_eval["after"]
        d = l2_eval["delta"]
        d_map = d.get("delta_mAP_50_95", d.get("mAP_50_95", 0.0))
        d_map50 = d.get("delta_mAP_50", d.get("mAP_50", 0.0))
        lines.extend(
            [
                "",
                "## 3. Luồng 2 Downstream Pilot (`YOLOv8n` 25ep: Sim Raw vs FDA β=0.01 + Consistency Gate)",
                "",
                f"- **Held-out Target (`Scene20 test`, n={a['num_images']}):** `mAP@[50:95]` {b['mAP_50_95']:.2f}% -> **{a['mAP_50_95']:.2f}%** (**{d_map:+.2f}** pp), `mAP@50` {b['mAP_50']:.2f}% -> **{a['mAP_50']:.2f}%** (**{d_map50:+.2f}** pp).",
            ]
        )

    l2_real = summary.get("luong2_real_transfer_audit")
    if l2_real is not None:
        raw_r = l2_real["detector_sim_raw"]
        fda_r = l2_real["detector_sim_fda_gated"]
        lines.append(
            f"- **Real BDD100K `ref40` Transfer (n={raw_r['num_real_images']} real frames):** "
            f"CVAT-ready boxes {raw_r['num_cvat_ready_prelabels']} ({raw_r['avg_cvat_ready_boxes_per_image']}/img) -> "
            f"**{fda_r['num_cvat_ready_prelabels']} ({fda_r['avg_cvat_ready_boxes_per_image']}/img)**."
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lead 1 Week 2 Integrity Audit & Cross-Member Metrics Consolidation."
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Project root (`N3-10B-sim2real-style-transfer`).",
    )
    parser.add_argument(
        "--out-json",
        default="outputs/metrics/week2_consolidated_summary.json",
    )
    parser.add_argument(
        "--out-md",
        default="outputs/metrics/week2_consolidated_summary.md",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    summary = build_consolidated_summary(root)

    out_json = root / args.out_json
    out_md = root / args.out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(format_consolidated_markdown(summary), encoding="utf-8")
    print(f"Wrote consolidated summary -> {out_json} & {out_md}")


if __name__ == "__main__":
    main()

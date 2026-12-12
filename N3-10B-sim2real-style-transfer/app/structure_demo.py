"""Clean unified Sim2Real Studio view with embedded Klein Harmonized upgrade."""
import json
from pathlib import Path

import streamlit as st

from app.structure_data import harmonized_bundle_catalog, structure_catalog, w2_catalog, w2_summary


LABELS = {
    "original": "Sim gốc",
    "guided": "Klein AI",
    "colour_only": "Chỉnh màu (0 GPU)",
    "soft_fda_isp": "Soft-FDA (0 GPU)",
    "hybrid": "Ghép nền",
    "klein": "Klein thô",
    "klein_candidate": "Klein thô",
    "klein_guarded": "Guard cũ",
    "klein_harmonized_prev": "Harmonized cũ",
    "klein_harmonized": "Harmonized · màu dashcam",
    "klein_harmonized_vivid": "Klein Harmonized ★ (màu Klein)",
}

METHOD_TABLE_LABELS = {
    "original": "Sim gốc",
    "klein_raw": "Klein thô",
    "klein_guarded_old": "Guard cũ",
    "soft_fda_isp_tier1": "Soft-FDA (0 GPU)",
    "klein_harmonized_prev": "Harmonized cũ",
    "klein_harmonized_new": "Harmonized · màu dashcam",
    "klein_harmonized_vivid": "Klein Harmonized ★ (màu Klein)",
}


def _render_kpi_strip(summary: dict | None, split_tag: str) -> None:
    if not summary:
        return
    methods = summary.get("methods", {})
    harm = methods.get("klein_harmonized_vivid") or methods.get("klein_harmonized_new")
    raw_ai = methods.get("klein_raw")
    if not harm or not raw_ai:
        return
    delta_map = round(harm["mAP_50_95"] - raw_ai["mAP_50_95"], 2)
    fp_diff = raw_ai["totals"]["FP"] - harm["totals"]["FP"]
    tp = harm["totals"]["TP"]
    total_gt = summary.get("num_gt_boxes", 0)
    c1, c2, c3 = st.columns(3)
    c1.metric(
        f"mAP@[50:95] · {split_tag}",
        f"{harm['mAP_50_95']:.2f}",
        f"{delta_map:+.2f} vs Klein thô",
    )
    c2.metric(
        f"Precision · {split_tag}",
        f"{harm['precision_at_04']:.1f}% ({tp}/{total_gt} TP)",
        f"Giảm {fp_diff} FP thừa" if fp_diff > 0 else f"+{tp - raw_ai['totals']['TP']} TP vs Klein thô",
    )
    c3.metric(
        "Chi phí & Tốc độ",
        "0đ fine-tune",
        f"~17s GPU/ảnh (10s × 1.7 lần sinh) · Soft-FDA {summary.get('soft_fda_isp_sec_per_img', 0.3):.2f}s (0 GPU)",
    )


def _render_mechanism_expander(cand_path: Path | None, mask_path: Path | None, final_path: Path | None) -> None:
    if not (cand_path and mask_path and final_path and cand_path.is_file() and mask_path.is_file() and final_path.is_file()):
        return
    with st.expander("Cơ chế chặn đồ dư thừa (3 bước)"):
        cols = st.columns(3)
        cols[0].image(str(cand_path), caption="1. Klein thô", width="stretch")
        cols[1].image(str(mask_path), caption="2. Mask lọc (Đen: khóa hình học)", width="stretch")
        cols[2].image(str(final_path), caption="3. Klein Harmonized ★", width="stretch")


def _render_w2(root, records, selected, name, comparison) -> None:
    rows, scope = w2_summary(root)
    by_label = {row["Phương pháp"]: row for row in rows}
    star, sim = by_label.get("Klein Harmonized ★ (màu Klein)"), by_label.get("Sim thô")
    seeds = [r["seed"] for r in records if r.get("seed")]
    if star and sim:
        c1, c2, c3 = st.columns(3)
        c1.metric("mAP@[50:95] · W2 TEST 52", f"{star['mAP@[50:95]']:.2f}",
                  f"{star['mAP@[50:95]'] - sim['mAP@[50:95]']:+.2f} vs Sim thô")
        if star.get("Gate giữ nhãn (%)") is not None and sim.get("Gate giữ nhãn (%)") is not None:
            c2.metric("Gate giữ nhãn (IoU≥0.5)", f"{star['Gate giữ nhãn (%)']:.2f}%",
                      f"{star['Gate giữ nhãn (%)'] - sim['Gate giữ nhãn (%)']:+.2f} vs Sim thô")
        if seeds:
            gens = sum(len(s.get("tried") or [1]) for s in seeds) / len(seeds)
            secs = [s["seconds"] for s in seeds if s.get("seconds")]
            c3.metric("Chi phí sinh Klein", f"~{sum(secs) / max(1, len(secs)):.0f}s GPU/ảnh",
                      f"{gens:.2f} lần sinh/ảnh · RTX 4050 Laptop", delta_color="off")
    seed = selected.get("seed") or {}
    score = seed.get("score") or {}
    seed_note = (f"Seed {seed.get('seed')} (đã thử {', '.join(map(str, seed.get('tried') or []))}): "
                 f"mất {score.get('lost_sim_boxes', '?')} box SIM, thêm {score.get('extra_boxes', '?')} box, "
                 f"sửa {100 * score.get('rollback_fraction', 0):.1f}% ảnh.") if seed else ""
    metadata = {
        "hide_header": True,
        "source_image": selected.get("label", name),
        "split": f"w2 test ({len(records)} ảnh)",
        "evaluation_note": (f"Luồng 1 trên {scope['num_images']} ảnh W2 Balanced TEST ({scope['num_gt']} GT, 6 lớp), "
                            "YOLOv8m imgsz 1280 khóa SHA-256." if scope else ""),
        "quality_note": ("Klein Harmonized ★ giữ đúng pixel Klein ngoài vùng sửa. " + seed_note
                         + " Ảnh FDA / Soft-FDA / Hybrid không có trong gói; điểm của chúng xem ở bảng bên dưới."),
    }
    comparison(metadata, selected["paths"], labels=LABELS, namespace="studio_w2")
    _render_mechanism_expander(selected["paths"].get("klein_candidate"), selected.get("mask_path"),
                               selected["paths"].get("klein_harmonized_vivid"))
    if rows:
        with st.expander(f"Bảng điểm Luồng 1 + gate giữ nhãn (W2 TEST · {scope['num_images']} ảnh · "
                         f"{scope['num_gt']} GT)", expanded=True):
            st.dataframe(rows, hide_index=True, width="stretch")
            st.caption(
                "Cùng YOLOv8m, imgsz 1280, 52 ảnh TEST. Gate = tỷ lệ box GT của Sim còn được YOLO tìm lại trên ảnh "
                "đã chuyển phong cách (IoU ≥ 0.5, cùng lớp), tính trên cùng 52 ảnh. Sim/FDA/Soft-FDA/Hybrid chấm "
                "trên Mac (mps), Klein trên CUDA; Sim chấm lại trên CUDA lệch +0.03 mAP. FID và Luồng 2 chưa chạy "
                "cho Klein. Điểm tuyệt đối thấp vì 883/1222 box là vật rất nhỏ (<32² px)."
            )


def render(root, comparison):
    st.markdown('<div class="eyebrow">SIM2REAL STUDIO</div>', unsafe_allow_html=True)
    st.title("Từ mô phỏng đến ảnh thực")

    # Cleanly merge: exactly 2 splits (TEST and VAL), preferring the upgraded Harmonized bundles.
    datasets = {}
    summaries = {}
    is_harmonized_bundle = {}
    for split in ("test", "val"):
        h_rows, h_summary = harmonized_bundle_catalog(root, split)
        if h_rows:
            datasets[split] = h_rows
            summaries[split] = h_summary
            is_harmonized_bundle[split] = True
        elif legacy_rows := structure_catalog(root, split):
            datasets[split] = legacy_rows
            summaries[split] = None
            is_harmonized_bundle[split] = False

    w2_rows = w2_catalog(root)
    if w2_rows:
        datasets["w2"] = w2_rows

    if not datasets:
        st.info("Giao diện đã sẵn sàng. Máy này chưa có gói ảnh TEST/VAL.")
        st.write("Nhập gói `sim2real_demo_assets.zip` để xem ảnh mẫu, hoặc chuyển sang **Tải ảnh của bạn**.")
        return

    split = st.sidebar.radio(
        "Tập ảnh",
        list(datasets),
        format_func=lambda key: ("W2 TEST" if key == "w2" else key.upper()) + f" ({len(datasets[key])} ảnh)",
        key="structure_split",
    )
    records = datasets[split]
    names = {row["name"]: row for row in records}
    name = st.sidebar.selectbox(
        "Khung hình",
        list(names),
        key="structure_image",
        format_func=lambda value: names[value].get("label")
        or f"Khung hình {Path(value).stem.rsplit('_', 1)[-1].lstrip('0') or '0'}",
    )
    selected = names[name]
    st.sidebar.image(str(selected["paths"]["original"]), width="stretch")

    if split == "w2":
        _render_w2(root, records, selected, name, comparison)
        return

    summary = summaries[split]
    _render_kpi_strip(summary, split.upper())

    if is_harmonized_bundle[split]:
        n_gt = summary.get("num_gt_boxes", 0) if summary else 0
        metadata = {
            "hide_header": True,
            "source_image": name,
            "split": f"{split} ({len(records)} ảnh)",
            "evaluation_note": f"Đánh giá {len(records)} ảnh {split.upper()} ({n_gt} GT boxes, YOLOv8m khóa SHA-256).",
            "quality_note": (
                "Klein Harmonized ★ (màu Klein): giữ nguyên từng pixel ảnh Klein, chỉ thay chỗ Klein vẽ vật thể lạ "
                "(SegFormer + Edge Gate) và vẽ lại xe Klein làm mất, vá theo màu Klein xung quanh. "
                "Seed Klein chọn rẻ: thử seed 31337 trước, chỉ sinh lại (2024, 7) khi ảnh làm mất xe SIM, "
                "thêm xe mới hoặc phải sửa >5% (~1.7 lần sinh/ảnh, không dùng nhãn GT). "
                "'Màu dashcam' dùng cùng mask nhưng chỉnh màu trung tính; 'Harmonized cũ' là phiên bản trước để đối chiếu."
            ),
        }
        comparison(metadata, selected["paths"], labels=LABELS, namespace=f"studio_{split}")
        _render_mechanism_expander(
            selected["paths"].get("klein_candidate"),
            selected.get("mask_path"),
            selected["paths"].get("klein_harmonized_vivid") or selected["paths"].get("klein_harmonized"),
        )
        if summary:
            with st.expander(f"Bảng điểm đối chứng ({split.upper()} · {n_gt} GT)"):
                rows = []
                for key, vals in summary["methods"].items():
                    row = {
                        "Phương pháp": METHOD_TABLE_LABELS.get(key, key),
                        "TP": vals["totals"]["TP"],
                        "FP": vals["totals"]["FP"],
                        "FN": vals["totals"]["FN"],
                        "Prec (%)": vals["precision_at_04"],
                        "mAP@50": vals["mAP_50"],
                        "mAP@[50:95]": vals["mAP_50_95"],
                    }
                    if "AP_small" in vals:
                        row["AP_small"] = vals["AP_small"]
                    rows.append(row)
                st.dataframe(rows, hide_index=True, width="stretch")
        return

    metadata = {
        "hide_header": True,
        "source_image": name,
        "split": split,
        "evaluation_note": f"Tập {split.upper()} (dữ liệu đã lưu).",
    }
    comparison(metadata, selected["paths"], labels=LABELS, namespace="structure")
    if split == "val":
        path = root / "outputs/structure_math_pilot/assessment.json"
        if path.is_file():
            with st.expander("Bảng điểm đánh giá"):
                report = json.loads(path.read_text())
                st.dataframe(
                    [{"Phương pháp": LABELS.get(key, key), **value} for key, value in report["methods"].items()],
                    hide_index=True,
                    width="stretch",
                )
    return

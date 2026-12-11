"""Clean unified Sim2Real Studio view with embedded Klein Harmonized upgrade."""
import hashlib
import json
from pathlib import Path

import streamlit as st

from app.structure_data import harmonized_bundle_catalog, run_upload, structure_catalog


LABELS = {
    "original": "Sim gốc",
    "guided": "Klein AI",
    "colour_only": "Chỉnh màu (0 GPU)",
    "soft_fda_isp": "Soft-FDA (0 GPU)",
    "hybrid": "Ghép nền",
    "klein": "Klein thô",
    "klein_candidate": "Klein thô",
    "klein_guarded": "Guard cũ",
    "klein_harmonized": "Klein Harmonized ★",
}

METHOD_TABLE_LABELS = {
    "original": "Sim gốc",
    "klein_raw": "Klein thô",
    "klein_guarded_old": "Guard cũ",
    "soft_fda_isp_tier1": "Soft-FDA (0 GPU)",
    "klein_harmonized_new": "Klein Harmonized ★",
}


def _render_kpi_strip(summary: dict | None, split_tag: str) -> None:
    if not summary:
        return
    methods = summary.get("methods", {})
    harm = methods.get("klein_harmonized_new")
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
        f"+{delta_map:.2f} vs Klein thô",
    )
    c2.metric(
        f"Precision · {split_tag}",
        f"{harm['precision_at_04']:.1f}% ({tp}/{total_gt} TP)",
        f"Giảm {fp_diff} FP thừa" if fp_diff > 0 else f"+{tp - raw_ai['totals']['TP']} TP vs Klein thô",
    )
    c3.metric(
        "Chi phí & Tốc độ",
        "0đ fine-tune",
        f"~6.9s GPU · {summary.get('soft_fda_isp_sec_per_img', 0.3):.2f}s (0 GPU)",
    )


def _render_mechanism_expander(cand_path: Path | None, mask_path: Path | None, final_path: Path | None) -> None:
    if not (cand_path and mask_path and final_path and cand_path.is_file() and mask_path.is_file() and final_path.is_file()):
        return
    with st.expander("Cơ chế chặn đồ dư thừa (3 bước)"):
        cols = st.columns(3)
        cols[0].image(str(cand_path), caption="1. Klein thô", width="stretch")
        cols[1].image(str(mask_path), caption="2. Mask lọc (Đen: khóa hình học)", width="stretch")
        cols[2].image(str(final_path), caption="3. Klein Harmonized ★", width="stretch")


def render(root, comparison):
    st.markdown('<div class="eyebrow">SIM2REAL STUDIO</div>', unsafe_allow_html=True)
    st.title("Từ mô phỏng đến ảnh thực")

    mode = st.radio(
        "Nguồn ảnh",
        ["Ảnh mẫu VAL", "Tải ảnh SIM khác"],
        horizontal=True,
        key="structure_source",
        format_func=lambda value: "Ảnh mẫu (TEST / VAL)" if value == "Ảnh mẫu VAL" else "Tải ảnh của bạn",
        label_visibility="collapsed",
    )

    if mode == "Ảnh mẫu VAL":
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

        if not datasets:
            st.info("Giao diện đã sẵn sàng. Máy này chưa có gói ảnh TEST/VAL.")
            st.write("Nhập gói `sim2real_demo_assets.zip` để xem ảnh mẫu, hoặc chuyển sang **Tải ảnh của bạn**.")
            return

        split = st.sidebar.radio(
            "Tập ảnh",
            list(datasets),
            format_func=lambda key: f"{key.upper()} ({len(datasets[key])} ảnh)",
            key="structure_split",
        )
        records = datasets[split]
        names = {row["name"]: row for row in records}
        name = st.sidebar.selectbox(
            "Khung hình",
            list(names),
            key="structure_image",
            format_func=lambda value: f"Khung hình {Path(value).stem.rsplit('_', 1)[-1].lstrip('0') or '0'}",
        )
        selected = names[name]
        st.sidebar.image(str(selected["paths"]["original"]), width="stretch")

        summary = summaries[split]
        _render_kpi_strip(summary, split.upper())

        if is_harmonized_bundle[split]:
            n_gt = summary.get("num_gt_boxes", 0) if summary else 0
            metadata = {
                "hide_header": True,
                "source_image": name,
                "split": f"{split} ({len(records)} ảnh)",
                "evaluation_note": f"Đánh giá {len(records)} ảnh {split.upper()} ({n_gt} GT boxes, YOLOv8m khóa SHA-256).",
                "quality_note": "Klein Harmonized ★: Pretrained Klein 4B + Guided Filter + Laplacian 4 tầng + Edge Gate + hạt nhựa đường.",
            }
            comparison(metadata, selected["paths"], labels=LABELS, namespace=f"studio_{split}")
            _render_mechanism_expander(
                selected["paths"].get("klein_candidate"),
                selected.get("mask_path"),
                selected["paths"].get("klein_harmonized"),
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

    # --- Live Upload Mode ---
    options = ["klein_harmonized", "colour_only", "klein", "klein_guarded"]
    backend = st.radio(
        "Cách xử lý",
        options,
        horizontal=True,
        key="structure_backend",
        format_func=LABELS.get,
    )
    descriptions = {
        "klein_harmonized": "Khuyên dùng · Klein 4B (nạp 2 pha nhẹ RAM) + Guided Filter + Laplacian + chặn đồ dư thừa.",
        "colour_only": "Siêu nhanh (0 GPU) · chuyển màu theo vật liệu, giữ 100% bố cục.",
        "klein": "Đối chứng · Klein thô chưa lọc (có thể vẽ thêm vật lạ).",
        "klein_guarded": "Đối chứng · Guard cũ (xe & đường giữ nguyên CGI).",
    }
    st.caption(descriptions[backend])

    uploaded = st.file_uploader(
        "Chọn ảnh SIM",
        type=["png", "jpg", "jpeg"],
        key="structure_upload",
        help="PNG/JPG · tối đa 15 MB.",
    )
    if uploaded is None:
        return

    payload = uploaded.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    if st.button("Xử lý ảnh", type="primary", key="structure_process"):
        st.session_state.pop("structure_upload_result", None)
        try:
            with st.spinner("Đang xử lý ảnh…"):
                result = run_upload(root, payload, method=backend)
            st.session_state["structure_upload_result"] = {"digest": digest, "method": backend, "result": result}
        except (ValueError, RuntimeError, OSError, TimeoutError) as error:
            st.error(str(error))
        except Exception:
            st.error("Không xử lý được ảnh. Kiểm tra ảnh đầu vào và bộ model local.")

    saved = st.session_state.get("structure_upload_result", {})
    if saved.get("digest") == digest and saved.get("method") == backend:
        result = saved["result"]
        seconds = result["metadata"].get("seconds_total", result["metadata"]["seconds"])
        st.caption(f"Hoàn tất · {seconds} giây")
        metadata = {
            "hide_header": True,
            "source_image": "uploaded_sim.png",
            "split": "ảnh tải lên",
            "evaluation_note": "Ảnh tải lên chưa có nhãn GT.",
            "quality_note": descriptions[backend],
            "variants": [{"variant": backend, "settings": result["metadata"]}],
        }
        comparison(metadata, result["paths"], labels=LABELS, namespace="upload")
        if backend == "klein_harmonized":
            _render_mechanism_expander(
                result["paths"].get("klein_candidate"),
                result["paths"][backend].parent / "ai_blend_mask_harmonized.png",
                result["paths"][backend],
            )
        elif backend == "klein_guarded":
            with st.expander("Xem mask bảo vệ (Guard cũ)"):
                st.image(str(result["paths"][backend].parent / "ai_blend_mask.png"), width="stretch")

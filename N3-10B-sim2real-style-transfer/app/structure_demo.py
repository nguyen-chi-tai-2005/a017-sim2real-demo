"""Streamlit view for Sim2Real Harmonized comparisons and live local uploads."""
import hashlib
import json
from pathlib import Path

import streamlit as st

from app.structure_data import harmonized_bundle_catalog, run_upload, structure_catalog


LABELS = {
    "original": "Sim gốc (CGI)",
    "guided": "Ảnh AI",
    "colour_only": "Chỉnh màu nhanh (0 GPU)",
    "soft_fda_isp": "Soft-FDA + ISP (0 GPU)",
    "hybrid": "Ghép nền",
    "klein": "Klein thô (AI)",
    "klein_candidate": "Klein thô (chưa lọc)",
    "klein_guarded": "Klein + Guard cũ",
    "klein_harmonized": "Klein Harmonized (Mới · Khuyên dùng)",
}

METHOD_TABLE_LABELS = {
    "original": "Sim gốc (CGI)",
    "klein_raw": "Klein thô (AI)",
    "klein_guarded_old": "Klein + Guard cũ",
    "soft_fda_isp_tier1": "Soft-FDA + ISP (0 GPU)",
    "klein_harmonized_new": "Klein Harmonized (Mới)",
}


def _render_kpi_strip(summary: dict | None, split_tag: str = "VAL") -> None:
    """Show three headline metrics so any viewer understands the impact in 5 seconds."""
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
    total_gt = summary.get("num_gt_boxes", 35)
    c1, c2, c3 = st.columns(3)
    c1.metric(
        f"mAP@[50:95] (8 ảnh {split_tag})",
        f"{harm['mAP_50_95']:.2f}",
        f"+{delta_map:.2f} vs Klein thô ({raw_ai['mAP_50_95']:.2f})",
    )
    c2.metric(
        f"Precision / Giảm đồ thừa ({split_tag})",
        f"{harm['precision_at_04']:.1f}% ({tp}/{total_gt} TP)",
        f"Giảm {fp_diff} FP thừa so với Klein thô" if fp_diff > 0 else f"+{tp - raw_ai['totals']['TP']} TP vs Klein thô",
    )
    c3.metric(
        "Chi phí & Tốc độ",
        "0đ fine-tune",
        f"~6.9s GPU · {summary.get('soft_fda_isp_sec_per_img', 0.3):.2f}s (0 GPU)",
    )


def _render_mechanism_expander(cand_path: Path | None, mask_path: Path | None, final_path: Path | None) -> None:
    if not (cand_path and mask_path and final_path and cand_path.is_file() and mask_path.is_file() and final_path.is_file()):
        return
    with st.expander("Xem cơ chế chặn đồ dư thừa (Klein thô → Mask lọc → Kết quả cuối)"):
        cols = st.columns(3)
        cols[0].image(str(cand_path), caption="1. Klein thô (có thể vẽ thêm vật lạ)", width="stretch")
        cols[1].image(str(mask_path), caption="2. Mask lọc (Đen: khóa hình học · Sáng: nền sạch)", width="stretch")
        cols[2].image(str(final_path), caption="3. Harmonized cuối (Guided Filter + Laplacian + Nhựa đường)", width="stretch")
        st.caption(
            "Vùng đen giữ nguyên cấu trúc & độ tương phản biên của xe/biển báo/vạch đường từ Sim nhưng vẫn hòa tông màu "
            "theo Klein; chỉ vùng nền sạch đồng thuận giữa SegFormer và Edge Gate mới nhận texture AI."
        )


def render(root, comparison):
    st.sidebar.caption("Demo v3 · Klein Harmonized (Training-free)")
    st.markdown('<div class="eyebrow">SIM2REAL STUDIO</div>', unsafe_allow_html=True)
    st.title("Từ mô phỏng đến ảnh thực")

    val8_records, val8_summary = harmonized_bundle_catalog(root, "val")
    test8_records, test8_summary = harmonized_bundle_catalog(root, "test")

    mode = st.radio(
        "Nguồn ảnh",
        ["Ảnh mẫu VAL", "Tải ảnh SIM khác"],
        horizontal=True,
        key="structure_source",
        format_func=lambda value: "Ảnh mẫu" if value == "Ảnh mẫu VAL" else "Tải ảnh của bạn",
        label_visibility="collapsed",
    )

    if mode == "Ảnh mẫu VAL":
        datasets = {}
        if test8_records:
            datasets["test8"] = test8_records
        if val8_records:
            datasets["val8"] = val8_records
        for split in ("test", "val"):
            if rows := structure_catalog(root, split):
                datasets[split] = rows

        if not datasets:
            st.info("Giao diện mới đã sẵn sàng. Máy này chưa có gói ảnh TEST/VAL.")
            st.write("Nhập gói `sim2real_demo_assets.zip` từ máy nguồn để xem ảnh mẫu; hoặc chọn **Tải ảnh của bạn** sau khi cài model.")
            with st.expander("Thiết lập máy mới", expanded=True):
                st.code(
                    "python tools/demo_setup.py import --archive /path/to/sim2real_demo_assets.zip --sha256 <SHA256>\n"
                    "python tools/demo_setup.py doctor",
                    language="bash",
                )
                st.markdown("[Hướng dẫn cài đặt](https://github.com/AI20K-Build-Phase-Cohort-5/A-017/blob/main/N3-10B-sim2real-style-transfer/docs/09_demo_portable.md)")
            return

        split_labels = {
            "test8": "TEST 8 ảnh · Harmonized (Mới)",
            "val8": "VAL 8 ảnh · Harmonized (Mới)",
            "test": "TEST 8 ảnh (cũ)",
            "val": "VAL 2 ảnh (cũ)",
        }
        split = st.sidebar.radio(
            "Bộ ảnh mẫu",
            list(datasets),
            format_func=lambda key: split_labels.get(key, key.upper()),
            key="structure_split",
        )
        if split == "test8":
            _render_kpi_strip(test8_summary, "TEST")
        else:
            _render_kpi_strip(val8_summary, "VAL")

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
        st.sidebar.caption(f"{len(records)} ảnh · {split_labels.get(split, split.upper())}")

        if split in {"val8", "test8"}:
            active_summary = test8_summary if split == "test8" else val8_summary
            tag = "TEST" if split == "test8" else "VAL"
            n_gt = active_summary.get("num_gt_boxes", 0) if active_summary else 0
            metadata = {
                "hide_header": True,
                "source_image": name,
                "split": f"{tag.lower()} (8 frames)",
                "evaluation_note": (
                    f"Đánh giá đầy đủ 8/8 ảnh tập {tag} ({n_gt} GT boxes, YOLOv8m khóa SHA-256). "
                    "Mặc định đang chọn Sim gốc ⟷ Klein Harmonized (Mới); đổi cột Sau sang Klein thô để đối chứng hallucination."
                ),
                "quality_note": (
                    "Klein Harmonized kết hợp pretrained Klein 4B + Guided Filter + Laplacian Pyramid 4 tầng + "
                    "SegFormer/Edge Gate + hạt nhựa đường trung tần (0đ fine-tune)."
                ),
            }
            comparison(metadata, selected["paths"], labels=LABELS, namespace=split)
            _render_mechanism_expander(
                selected["paths"].get("klein_candidate"),
                selected.get("mask_path"),
                selected["paths"].get("klein_harmonized"),
            )
            if active_summary:
                with st.expander(f"Bảng điểm đối chứng đầy đủ 5 phương pháp (8 ảnh {tag} · {n_gt} GT)"):
                    rows = []
                    for key, vals in active_summary["methods"].items():
                        row = {
                            "Phương pháp": METHOD_TABLE_LABELS.get(key, key),
                            "TP": vals["totals"]["TP"],
                            "FP": vals["totals"]["FP"],
                            "FN": vals["totals"]["FN"],
                            "Prec@0.4 (%)": vals["precision_at_04"],
                            "Rec@0.4 (%)": vals["recall_at_04"],
                            "mAP@50": vals["mAP_50"],
                            "mAP@[50:95]": vals["mAP_50_95"],
                        }
                        if "AP_small" in vals:
                            row["AP_small"] = vals["AP_small"]
                        rows.append(row)
                    st.dataframe(rows, hide_index=True, use_container_width=True)
                    st.caption("YOLOv8m (khóa SHA-256), conf=0.40, IoU=0.50.")
            return

        metadata = {
            "hide_header": True,
            "source_image": name,
            "split": split,
            "evaluation_note": (
                "8 ảnh TEST · chỉnh màu dùng mask ước lượng. Ảnh AI là kết quả Klein TEST đã lưu."
                if split == "test" else "Hai ảnh phát triển cấu hình cũ; xem bộ VAL 8 ảnh ở sidebar để có số liệu đầy đủ hơn."
            ),
            "quality_note": "Chỉnh màu vẫn còn vẻ CGI. Ảnh Klein thô có thể thay đổi hoặc sinh thêm vật thể.",
        }
        comparison(metadata, selected["paths"], labels=LABELS, namespace="structure")
        if split == "val":
            with st.expander("Đánh giá · 2 ảnh VAL (cũ)"):
                path = root / "outputs/structure_math_pilot/assessment.json"
                if path.is_file():
                    report = json.loads(path.read_text())
                    st.dataframe(
                        [{"Phương pháp": LABELS.get(key, key), **value} for key, value in report["methods"].items()],
                        hide_index=True,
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
        "klein_harmonized": "Khuyên dùng · Klein 4B (nạp 2 pha nhẹ RAM) + Guided Filter + Laplacian Blending + chặn đồ dư thừa.",
        "colour_only": "Siêu nhanh (0 GPU) · chuyển màu theo vật liệu, giữ nguyên 100% bố cục.",
        "klein": "Đối chứng · Klein 4B thô chưa lọc, có thể sinh thêm hoặc biến dạng vật thể.",
        "klein_guarded": "Đối chứng cũ · giữ xe/đường CGI thô, chỉ pha AI ở cây/trời.",
    }
    st.caption(descriptions[backend])

    uploaded = st.file_uploader(
        "Chọn ảnh SIM",
        type=["png", "jpg", "jpeg"],
        key="structure_upload",
        help="PNG/JPG · tối đa 15 MB. Klein hỗ trợ ~1 triệu pixel; chỉnh màu 0 GPU tối đa 2 triệu pixel.",
    )
    if uploaded is None:
        st.caption("PNG / JPG · 15 MB · Klein ≤ khoảng 1 triệu pixel")
        return

    payload = uploaded.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    if st.button("Xử lý ảnh", type="primary", key="structure_process"):
        st.session_state.pop("structure_upload_result", None)
        spinner_msg = {
            "klein_harmonized": "Đang chạy Klein 4B (2 pha nhẹ RAM) + lọc Harmonized…",
            "klein_guarded": "Đang sinh ảnh Klein và tạo mask bảo vệ cũ…",
            "klein": "Đang nạp Klein và sinh ảnh trên GPU…",
            "colour_only": "Đang chuyển màu (0 GPU)…",
        }[backend]
        try:
            with st.spinner(spinner_msg):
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
            "evaluation_note": "Chưa có nhãn GT để chấm điểm tự động ảnh tải lên.",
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
            with st.expander("Xem vùng pha ảnh AI (Guard cũ)"):
                st.image(str(result["paths"][backend].parent / "ai_blend_mask.png"), width="stretch")
                st.caption("Đen: giữ ảnh gốc. Vùng sáng: pha một phần ảnh AI; tối đa 55%.")

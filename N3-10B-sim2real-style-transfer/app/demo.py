"""Run: streamlit run app/demo.py. Uses paired saved evidence, no model loading."""

from __future__ import annotations

import base64
import io
import json
import sys
from html import escape
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.demo_data import (
    LABELS,
    METHODS,
    ROOT,
    catalog,
    evidence,
    image,
    load_gt,
    luong2_gallery,
    metric_rows,
    overlay,
    predictions,
    qa_panel,
    read_json,
    tv5_qa_summary,
    week2_summary,
)

st.set_page_config(page_title="Sim2Real Studio", page_icon="◈", layout="wide")
st.markdown((ROOT / "app/style.html").read_text(encoding="utf-8"), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_catalog(experiment):
    return catalog(ROOT, experiment)


@st.cache_data(show_spinner=False)
def ground_truth():
    return load_gt(ROOT)


@st.cache_data(show_spinner=False)
def load_predictions(experiment, method):
    return predictions(ROOT, experiment, method)


def png_bytes(im):
    buffer = io.BytesIO()
    im.save(buffer, format="PNG")
    return buffer.getvalue()


def wipe(before, after, before_label, after_label):
    """Offline component; native range supports mouse and keyboard."""
    if before.size != after.size:
        st.error("Hai ảnh khác kích thước; không thể đối chiếu chính xác.")
        return
    a, b = (base64.b64encode(png_bytes(im)).decode() for im in (before, after))
    width, height = before.size
    st.iframe(
        f"""
    <style>
      *{{box-sizing:border-box}} body{{margin:0;font:14px Arial,sans-serif;color:#334155}}
      .frame{{position:relative;aspect-ratio:{width}/{height};overflow:hidden;
        border-radius:12px;background:#0f172a}}
      img{{width:100%;height:100%;object-fit:contain;display:block}}
      .top{{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}}
      .line{{position:absolute;top:0;bottom:0;left:50%;border-left:2px solid white}}
      .label{{position:absolute;top:12px;background:#0f172add;color:white;
        padding:7px 10px;border-radius:5px;font-size:12px}}
      label{{display:block;margin-top:10px}}input{{display:block;width:100%;margin:0;min-height:44px;accent-color:#2563eb}}
      input:focus-visible{{outline:2px solid #2563eb;outline-offset:2px}}
    </style>
    <div class="frame">
      <img src="data:image/png;base64,{b}" alt="{escape(after_label)}">
      <div class="top" id="top"><img src="data:image/png;base64,{a}"
        alt="{escape(before_label)}"></div>
      <div class="line" id="line"></div>
      <span class="label" style="left:12px">{escape(before_label)}</span>
      <span class="label" style="right:12px">{escape(after_label)}</span>
    </div>
    <label for="position">Kéo để đối chiếu · dùng phím ← → để điều chỉnh</label>
    <input id="position" type="range" min="0" max="100" value="50"
      oninput="document.getElementById('top').style.clipPath='inset(0 '+(100-this.value)+'% 0 0)';
      document.getElementById('line').style.left=this.value+'%'">
    """,
        height="content",
        alt="Đối chiếu cùng ảnh trước và sau chuyển phong cách",
    )


with st.sidebar:
    st.markdown("### ◈ Sim2Real Studio")
    st.caption("A-017 / RESEARCH DEMO")
    st.divider()
    experiment = st.selectbox(
        "Thực nghiệm",
        ["background", "lora"],
        format_func=lambda x: (
            "Hybrid FDA → ControlNet" if x == "background" else "LoRA · thử nghiệm bổ sung"
        ),
    )
    split = st.radio(
        "Tập ảnh",
        ["val", "train", "all"],
        horizontal=True,
        format_func=lambda x: {"val": "Val · 8", "train": "Train · 24", "all": "Cả hai · 32"}[x],
    )
    st.caption("Không có ảnh test trong hai thực nghiệm này.")
    if st.button("Làm mới dữ liệu", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.markdown("**Chế độ trình diễn offline**")
    st.caption("Ảnh và dự đoán đã sinh sẵn. Không tải model hoặc chạy GPU khi xem demo.")

methods = METHODS[experiment]
summary = evidence(ROOT, experiment)
records = load_catalog(experiment)
gt = ground_truth()
visible = [r for r in records if split == "all" or r["split"] == split]
st.markdown('<div class="eyebrow">SIMULATION → REAL WORLD</div>', unsafe_allow_html=True)
st.title("Từ ảnh giả lập đến miền ảnh thực")
st.write("Đối chiếu phong cách, kiểm tra vật thể và đọc kết quả trên cùng bộ ảnh.")
available = sum(all(r["assets"].values()) for r in visible)
stats = st.columns(4)
stats[0].metric("Ảnh đủ phương pháp", f"{available} / {len(visible)}")
stats[1].metric("Nguồn dữ liệu", "VKITTI2")
stats[2].metric("Detector đánh giá", "YOLOv8m")
stats[3].metric("Seed sinh ảnh", "42")
tabs = st.tabs(
    [
        "Đối chiếu ảnh",
        "Bảng điểm",
        "Kiểm tra TP / FP / FN",
        "Dữ liệu & bàn giao",
        "Luồng 2 · BDD100K & Week 2",
    ]
)

with tabs[0]:
    selected = None
    if not visible:
        st.info("Chưa có manifest ảnh. Xem mục Dữ liệu & bàn giao để chuẩn bị dữ liệu.")
    else:
        ready = [r for r in visible if all(r["assets"].values())]
        row = st.selectbox(
            "Ảnh mẫu · cùng ID giữa các phương pháp",
            ready or visible,
            format_func=lambda r: f"{r['stem']} · {r['split']}",
            key=f"image_{experiment}_{split}",
        )
        selected = row
        left, right, mode_col = st.columns([1, 1, 1])
        before_key = left.selectbox(
            "Ảnh bên trái", methods, format_func=LABELS.get, key=f"left_{experiment}"
        )
        after_key = right.selectbox(
            "Ảnh bên phải",
            methods,
            index=len(methods) - 1,
            format_func=LABELS.get,
            key=f"right_{experiment}",
        )
        show_gt = mode_col.checkbox("Hiện bbox Ground Truth", disabled=gt is None)
        mode = mode_col.radio("Cách xem", ["Kéo đối chiếu", "Song song"], horizontal=True)
        st.caption(f"{row['width']} × {row['height']} px · ID {row['id']} · {row['scene']}")
        annotations = [a for a in (gt or {}).get("annotations", []) if a["image_id"] == row["id"]]
        assets = row["assets"]
        if not assets[before_key] or not assets[after_key]:
            st.warning("Thiếu ảnh cho cặp đã chọn. Chép dữ liệu theo hướng dẫn ở tab bàn giao.")
        else:
            before, after = image(assets[before_key]), image(assets[after_key])
            if show_gt:
                before, after = overlay(before, annotations), overlay(after, annotations)
            if mode == "Kéo đối chiếu":
                wipe(before, after, LABELS[before_key], LABELS[after_key])
            else:
                for col, im, name in zip(st.columns(2), (before, after), (before_key, after_key)):
                    col.image(im, caption=LABELS[name], width="stretch")
            st.download_button(
                "Tải ảnh kết quả đang xem",
                png_bytes(after),
                f"{row['stem']}_{after_key}.png",
                "image/png",
            )
        if experiment == "background":
            st.info(
                "Hybrid giữ pixel FDA trong toàn bộ bbox GT, dùng diffusion cho nền. "
                "Đây là chuyển phong cách nền có hỗ trợ GT; chưa áp dụng trực tiếp cho ảnh chưa có nhãn."
            )
        else:
            st.info(
                "LoRA đã fine-tune UNet trên 128 ảnh BDD100K. Đây là pilot; kết quả hiện "
                "chưa tốt hơn pretrained theo mAP và KID."
            )

with tabs[1]:
    st.subheader("Chất lượng pre-label trên ảnh Sim")
    score_split = st.radio(
        "Split chấm điểm", ["val", "train"], horizontal=True, index=1 if split == "train" else 0
    )
    rows = metric_rows(summary, score_split, methods)
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "mAP/AP: thang 0–100. Δ là điểm phần trăm. Retention = TP / số dự đoán "
            "thuộc lớp có GT; Recall = TP / số GT. QA: confidence ≥ 0.40, IoU ≥ 0.50."
        )
        st.vega_lite_chart(
            rows,
            {
                "mark": {"type": "bar", "color": "#2563eb", "cornerRadiusEnd": 4},
                "encoding": {
                    "x": {
                        "field": "Phương pháp",
                        "type": "nominal",
                        "sort": None,
                        "axis": {"labelAngle": 0},
                    },
                    "y": {
                        "field": "mAP50:95",
                        "type": "quantitative",
                        "scale": {"domain": [0, 100]},
                    },
                    "tooltip": [
                        {"field": "Phương pháp", "type": "nominal"},
                        {"field": "mAP50:95", "type": "quantitative"},
                    ],
                },
            },
            width="stretch",
        )
    else:
        st.info("Chưa có bảng điểm cho lựa chọn này.")
    st.warning(
        "Kết quả thăm dò: val chỉ có 8 ảnh cùng một scene và 1 bbox nhỏ. "
        "Chênh lệch nhỏ chưa chứng minh cải thiện tổng quát. Không gộp điểm giữa các thực nghiệm."
    )
    if experiment == "lora":
        kid = read_json(ROOT / "outputs/metrics/lead2_week2/lora/kid_summary.json", {})
        if kid:
            st.markdown("#### Khoảng cách phong cách · KID × 1000 ↓")
            st.dataframe(
                [
                    {"Phương pháp": LABELS[k], "KID × 1000": v["KID_x1000"], "Số ảnh": v["images"]}
                    for k, v in kid["methods"].items()
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "32 ảnh Sim so với 32 ảnh BDD100K từ split train, chia nội bộ. "
                "Tập tham chiếu đã dùng chọn adapter; đây không phải test độc lập. "
                "KID không đo tính đúng của bbox."
            )
    with st.expander("Protocol & nguồn số liệu"):
        st.json(summary.get("protocol", {}))
        st.download_button(
            "Tải báo cáo JSON",
            json.dumps(summary, ensure_ascii=False, indent=2),
            f"{experiment}_summary.json",
            "application/json",
        )

with tabs[2]:
    st.subheader("Kiểm tra lỗi trên ảnh đang chọn")
    st.caption("TP: đúng · FP: dự đoán sai · FN: bỏ sót. Màu xanh lá / đỏ / vàng kèm nhãn chữ.")
    if selected is None or gt is None:
        st.info("Cần ảnh và COCO Ground Truth để kiểm tra. Xem hướng dẫn bàn giao.")
    else:
        qa_method = st.selectbox(
            "Phương pháp cần kiểm tra", methods, index=len(methods) - 1, format_func=LABELS.get
        )
        split_ids = {r["id"] for r in visible}
        active = {a["category_id"] for a in gt["annotations"] if a["image_id"] in split_ids}
        names = {c["id"]: c["name"] for c in gt["categories"] if c["id"] in active}
        gts = [a for a in gt["annotations"] if a["image_id"] == selected["id"]]
        for col, method in zip(st.columns(2), ("raw", qa_method)):
            pred = load_predictions(experiment, method)
            asset = selected["assets"][method]
            col.markdown(f"**{LABELS[method]}**")
            if pred is None or asset is None:
                col.info("Chưa có ảnh hoặc file pre-label tương ứng.")
                continue
            panel, counts = qa_panel(
                image(asset), gts, [p for p in pred if p["image_id"] == selected["id"]], names
            )
            col.image(panel, width="stretch")
            col.write(" · ".join(f"{k}: {v}" for k, v in counts.items()))
        st.caption(
            "Dự đoán ngoài lớp có GT được đếm riêng, không gọi là FP khi chưa có nhãn "
            "để kiểm chứng. Bbox GT đã chuẩn hóa Van → car, cạnh tối thiểu 4 px."
        )
    with st.expander("Bộ ảnh QA đã có của nhóm"):
        folders = [
            p
            for base in (ROOT / "outputs/visualizations", ROOT / "docs")
            for p in base.glob("*")
            if p.is_dir()
            and (p.name.startswith("qa") or base.name == "visualizations")
            and any(p.glob("*.jpg"))
        ]
        if folders:
            folder = st.selectbox("Bộ QA", folders, format_func=lambda p: p.name)
            sample = st.selectbox(
                "Ảnh QA", sorted(folder.glob("*.jpg")), format_func=lambda p: p.name
            )
            st.image(str(sample), width="stretch")
        else:
            st.caption("Chưa có bộ QA bổ sung.")

with tabs[3]:
    st.subheader("Chuẩn bị máy trình chiếu")
    st.write(
        "Git chứa code và số liệu; ảnh cần chép riêng, giữ nguyên đường dẫn tương đối bên dưới."
    )
    st.code("pip install -r app/requirements.txt\nstreamlit run app/demo.py", language="bash")
    st.markdown("**Gói Hybrid**")
    st.code(
        "data/splits/manifest.json\noutputs/local_tv3_demo40/\n"
        "outputs/lead2_background_hybrid/\n"
        "outputs/archives/lead2_hybrid_fda_s020.zip\n"
        "outputs/archives/lead2_hybrid_geometry_diagnostics.zip"
    )
    st.caption(
        "Đọc ZIP trực tiếp, không cần giải nén. Thư mục đã giải nén đúng tên cũng được hỗ trợ."
    )
    st.markdown("**Gói LoRA (tùy chọn)**")
    st.code("outputs/lead2_lora_pilot/comparison/")
    st.caption(
        "Không cần checkpoint, trọng số model, cache train hay dataset BDD100K để chạy demo."
    )
    availability = [
        {
            "Ảnh": r["stem"],
            "Split": r["split"],
            **{LABELS[k]: "Có" if v else "Thiếu" for k, v in r["assets"].items()},
        }
        for r in visible
    ]
    if availability:
        st.dataframe(availability, hide_index=True, width="stretch")
    st.markdown(
        "**Bàn giao TV5:** kiểm tra demo offline, rà CVAT 10 ảnh MVP → 30–50 ảnh cuối kỳ, "
        "ghi audit, chuẩn bị slide và video dự phòng."
    )

with tabs[4]:
    st.subheader("Tổng hợp Tuần 2 & Kiểm chứng Luồng 2 trên ảnh thật BDD100K")
    w2 = week2_summary(ROOT)
    qa_w2 = tv5_qa_summary(ROOT)
    if not w2 and not qa_w2:
        st.info(
            "Chưa có file tổng hợp Tuần 2 (`outputs/metrics/week2_consolidated_summary.json`). "
            "Chạy `python -m src.evaluation.week2_consolidate` để tạo bảng tổng hợp."
        )
    else:
        board = w2.get("demo40_leaderboard_all", [])
        if board:
            st.markdown("#### 1. Bảng xếp hạng Luồng 1 (`demo40`, 40 ảnh, 451 GT)")
            st.dataframe(board, hide_index=True, width="stretch")

        tv3 = w2.get("tv3_week2_audit", {})
        if tv3.get("available"):
            sim_all = tv3.get("sim_week2", {}).get("splits", {}).get("all", {})
            real_val = tv3.get("real_bdd100k_val", {})
            st.markdown("#### 2. Độ phủ 10/10 lớp BDD100K Tuần 2 (TV3)")
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Sim Week 2 Merged",
                f"{sim_all.get('num_images', 0)} ảnh · {sim_all.get('active_classes', 0)}/10 lớp",
            )
            c2.metric(
                "Real BDD100K Val",
                f"{real_val.get('num_images', 0)} ảnh · {real_val.get('active_classes', 0)}/10 lớp",
            )
            c3.metric(
                "Condition Pairs (0 leakage)",
                f"{tv3.get('condition_pairs', {}).get('num_pairs', 0)} cặp",
            )
            sim_cls = sim_all.get("per_class", {})
            real_cls = real_val.get("per_class", {})
            if sim_cls or real_cls:
                cls_rows = [
                    {
                        "Lớp BDD100K": cname,
                        "Sim Week 2 GT": sim_cls.get(cname, 0),
                        "Real BDD100K Val GT": real_cls.get(cname, 0),
                    }
                    for cname in (sim_cls or real_cls)
                ]
                st.dataframe(cls_rows, hide_index=True, width="stretch")

        l2_eval = w2.get("luong2_pilot_eval")
        l2_real = w2.get("luong2_real_transfer_audit")
        ref40 = w2.get("real_bdd100k_ref40_yolov8m_audit")
        if l2_eval or l2_real or ref40:
            st.markdown("#### 3. Luồng 2 Downstream Pilot & Kiểm định ảnh thật BDD100K")
            cols = st.columns(3)
            if l2_eval:
                b_m = l2_eval["before"]["mAP_50_95"]
                a_m = l2_eval["after"]["mAP_50_95"]
                cols[0].metric(
                    "YOLOv8n Held-out Scene20 mAP",
                    f"{a_m:.2f}%",
                    f"{a_m - b_m:+.2f} pp vs Sim Raw",
                )
            if l2_real:
                r_raw = l2_real["detector_sim_raw"]["num_cvat_ready_prelabels"]
                r_fda = l2_real["detector_sim_fda_gated"]["num_cvat_ready_prelabels"]
                cols[1].metric(
                    "Real BDD100K ref40 (YOLOv8n)",
                    f"{r_fda} box CVAT-ready",
                    f"{r_fda - r_raw:+d} vs Sim Raw",
                )
            if ref40:
                cols[2].metric(
                    "Trần YOLOv8m (40 ảnh thực)",
                    f"{ref40['num_cvat_ready_prelabels']} box · {len(ref40['active_detected_classes'])} lớp",
                )

        gallery = luong2_gallery(ROOT)
        if gallery:
            st.markdown("#### 4. Ảnh thực BDD100K — Đối chiếu trực quan Luồng 2")
            picked_real = st.selectbox(
                "Chọn ảnh thực BDD100K",
                gallery,
                format_func=lambda p: p.name,
                key="luong2_real_sample",
            )
            st.image(str(picked_real), width="stretch")

        if qa_w2:
            st.markdown("#### 5. Phân tích Lỗi Vật thể Nhỏ & Kiểm định CVAT (TV5)")
            qa_rows = [
                {
                    "Phương pháp": m,
                    "TP": s["tp"],
                    "FP": s["fp"],
                    "FN": s["fn"],
                    "FN nhỏ (<32²)": s["fn_small"],
                    "FP nhỏ": s["fp_small"],
                    "Auto Retention (%)": s["auto_retention_pct"],
                }
                for m, s in qa_w2.get("methods", {}).items()
            ]
            st.dataframe(qa_rows, hide_index=True, width="stretch")
            prio = qa_w2.get("priority_counts", {})
            st.caption(
                f"Bảng kiểm định CVAT (`outputs/metrics/cvat_audit_sheet.csv`): "
                f"{qa_w2.get('num_images', 0)} ảnh · Ưu tiên rà tay P1={prio.get('P1_high', 0)}, "
                f"P2={prio.get('P2_medium', 0)}, P3={prio.get('P3_low', 0)}."
            )

st.divider()
st.caption(
    "A-017 · Sim2Real Style Transfer · Kết quả thăm dò, không phải bằng chứng tổng quát hóa."
)

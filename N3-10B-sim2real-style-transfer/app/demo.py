"""Run: streamlit run app/demo.py. Saved comparisons plus local colour-only upload inference."""

from __future__ import annotations

import base64
import io
import json
import sys
from html import escape
from pathlib import Path

import streamlit as st
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.demo_data import (
    LABELS,
    METHODS,
    ROOT,
    Asset,
    catalog,
    evidence,
    image,
    klein_catalog,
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
from app.mentor_showcase import render_mentor_showcase
from app.showcase import back_to_showcase, render_showcase
from app.structure_data import structure_catalog
from app.structure_demo import render as render_structure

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
      .line::after{{content:'↔';position:absolute;top:50%;left:-21px;width:40px;height:40px;
        display:grid;place-items:center;background:white;color:#0f172a;border-radius:50%;
        box-shadow:0 2px 12px #0006;font-size:24px}}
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
    )


def local_comparison(metadata, paths, labels=None, namespace="local"):
    def key(name):
        return name if namespace == "local" else f"{namespace}_{name}"

    labels = labels or {
        "original": "Sim gốc",
        "baseline": "ControlNet baseline",
        "prompt_only": "ControlNet · đổi prompt",
        "strength_055": "ControlNet · strength 0.55",
        "controlnet_065": "ControlNet · scale 0.65",
    }
    if not metadata.get("hide_header"):
        st.title(metadata.get("title", "So sánh ảnh"))
    split_name = metadata.get("split", "chưa rõ")
    st.info(f"{split_name.upper()} · " + ("Chưa đánh giá" if split_name == "ảnh tải lên" else "Kết quả thử nghiệm"))
    st.caption(metadata['source_image'])
    choices = list(paths)
    cols = st.columns(2)
    left_key = cols[0].selectbox(
        "Trước", choices, format_func=labels.get, key=key("local_left")
    )
    right_key = cols[1].selectbox(
        "Sau", choices, index=len(choices) - 1,
        format_func=labels.get, key=key("local_right"),
    )
    settings = {"baseline": metadata.get("baseline_settings", {})}
    settings.update({v["variant"]: v.get("settings", {}) for v in metadata.get("variants", [])})
    if left_key == right_key:
        st.warning("Hai bên đang là cùng một kết quả. Chọn hai ảnh khác nhau để đối chiếu.")
    before, after = image(Asset(paths[left_key])), image(Asset(paths[right_key]))
    mode = st.radio(
        "Cách xem", ["Kéo đối chiếu", "Song song"], horizontal=True, key=key("local_mode"),
        label_visibility="collapsed",
    )
    if mode == "Kéo đối chiếu":
        wipe(before, after, labels[left_key], labels[right_key])
    else:
        for col, im, method in zip(st.columns(2), (before, after), (left_key, right_key)):
            col.image(im, caption=labels[method], width="stretch")

    if right_key in {"klein_harmonized", "klein_harmonized_vivid"}:
        st.caption("Harmonized (Guided Filter + Laplacian + Edge Gate) · khóa hình học vật thể, trộn nền sạch.")
    elif right_key in {"klein", "guided", "hybrid", "klein_guarded", "klein_candidate"}:
        st.caption("Thử nghiệm · cần kiểm tra lại vật thể trong ảnh.")
    st.download_button(
        "Tải kết quả", png_bytes(after), f"{Path(metadata['source_image']).stem}_{right_key}.png",
        "image/png", key=key("local_download"),
    )
    with st.expander("Phóng to chi tiết"):
        if before.size == after.size:
            controls = st.columns(3)
            center_x = controls[0].slider("Ngang (%)", 0, 100, 50, key=key("detail_x"))
            center_y = controls[1].slider("Dọc (%)", 0, 100, 60, key=key("detail_y"))
            zoom = controls[2].slider("Phóng to", 2, 6, 4, key=key("detail_zoom"))
            width, height = before.size
            crop_width, crop_height = max(1, width // zoom), min(height, max(1, width // zoom))
            x = max(0, min(width - crop_width, round(width * center_x / 100 - crop_width / 2)))
            y = max(0, min(height - crop_height, round(height * center_y / 100 - crop_height / 2)))
            box = (x, y, x + crop_width, y + crop_height)
            overview = before.copy()
            ImageDraw.Draw(overview).rectangle(box, outline="#2563eb", width=4)
            st.image(overview, width="stretch")
            for col, im, method in zip(st.columns(2), (before, after), (left_key, right_key)):
                col.image(im.crop(box), caption=labels[method], width="stretch")
        else:
            st.warning("Hai ảnh khác kích thước; chưa thể phóng to cùng tọa độ.")
    with st.expander("Thông tin & giới hạn"):
        st.write(metadata.get("evaluation_note", "Chưa kiểm định bảo toàn nhãn."))
        if metadata.get("quality_note"):
            st.write(metadata["quality_note"])
        for col, method in zip(st.columns(2), (left_key, right_key)):
            col.markdown(f"**{labels[method]}**")
            config = settings.get(method)
            if config:
                col.json(config)
            else:
                col.caption({"original": "Ảnh đầu vào", "colour_only": "Chuyển màu theo vùng, giữ tọa độ gốc.",
                             "hybrid": "Chỉnh màu + ghép nền cây/trời.", "guided": "Klein · ảnh AI đã lưu."}.get(method, "Kết quả đã lưu"))


local_root = ROOT / "outputs/local_prompt_comparison"
local_metadata = read_json(local_root / "comparison_metadata.json", {})
local_name = local_metadata.get("source_image")
local_paths = {}
if local_name and Path(local_name).name == local_name:
    local_paths = {
        key: local_root / key / local_name
        for key in ("original", "baseline", "prompt_only", "strength_055", "controlnet_065")
        if (local_root / key / local_name).is_file()
    }
klein_records = klein_catalog(ROOT)
klein_test_records = klein_catalog(ROOT, split="test")
screens = []
if klein_records or klein_test_records:
    screens.append("Klein · Sim → ảnh thực")
if (structure_catalog(ROOT, "test") or structure_catalog(ROOT)
        or (ROOT / "configs/demo_models.json").is_file()
        or (ROOT / "weights/flux2_klein_4b_nf4/model_index.json").is_file()):
    screens.append("Giữ cấu trúc · thử nghiệm")
if len(local_paths) >= 2:
    screens.append("So ảnh thử local")
screens.append("Kết quả Hybrid / LoRA")
if len(screens) > 1:
    has_studio = "Giữ cấu trúc · thử nghiệm" in screens
    if has_studio and st.query_params.get("view") != "legacy":
        render_showcase(ROOT)
        st.stop()
    if has_studio:
        st.sidebar.button("Về Showcase", on_click=back_to_showcase)
    show_legacy = False
    if has_studio:
        show_legacy = st.sidebar.toggle("Mở chế độ chi tiết (Klein riêng / Tuần 1–2)", value=False, key="demo_show_legacy")
    if has_studio and not show_legacy:
        render_mentor_showcase(ROOT, local_comparison)
        st.stop()
    screen = st.sidebar.radio(
        "Mục xem", screens, key="demo_screen",
        format_func=lambda value: {"Giữ cấu trúc · thử nghiệm": "Sim2Real Studio", "Klein · Sim → ảnh thực": "Klein Pilot cũ",
                                   "So ảnh thử local": "So ảnh local", "Kết quả Hybrid / LoRA": "Báo cáo Tuần 1–2"}.get(value, value),
        index=(screens.index("Giữ cấu trúc · thử nghiệm") if has_studio else 0),
    )
    if screen == "Giữ cấu trúc · thử nghiệm":
        render_structure(ROOT, local_comparison)
        st.stop()
    if screen == "Klein · Sim → ảnh thực":
        st.sidebar.caption("Klein 4B NF4 · Kết quả sinh sẵn · Không fine-tune")
        datasets = {}
        if klein_test_records:
            datasets["test"] = klein_test_records
        if klein_records:
            datasets["val"] = klein_records
        klein_split = st.sidebar.radio("Tập ảnh Klein", list(datasets),
            format_func=lambda value: f"{value.upper()} · {len(datasets[value])} ảnh", key="klein_split")
        records_by_name = {row["name"]: row for row in datasets[klein_split]}
        chosen_name = st.selectbox(f"Chọn ảnh {klein_split}", list(records_by_name), key="klein_image")
        chosen = records_by_name[chosen_name]
        protocol = chosen["protocol"]
        if klein_split == "test":
            evaluation = read_json(ROOT / "outputs/klein_realism_pilot/test_frozen/evaluation.json", {})
            with st.expander("Điểm đánh giá trên toàn bộ tập test"):
                rows = []
                for method, result in evaluation.get("methods", {}).items():
                    metrics = result["metrics"]
                    counts = result["counts"]
                    rows.append({"Phương pháp": "Sim gốc" if method == "raw_sim" else "Klein",
                        "Số ảnh test": evaluation["num_images"], "mAP50:95 (%)": metrics["mAP_50_95"],
                        **{name: sum(row[name] for row in counts) for name in ("TP", "FP", "FN")}})
                if rows:
                    st.dataframe(rows, hide_index=True, width="stretch")
                    st.caption("YOLOv8m cố định · conf ≥ 0.40, IoU ≥ 0.50 cho TP/FP/FN. mAP dùng dự đoán conf ≥ 0.001. Điểm detector không đo độ chân thực.")
                    st.download_button("Tải đánh giá test JSON", json.dumps(evaluation, ensure_ascii=False, indent=2),
                        "klein_test_evaluation.json", "application/json", key="klein_test_report")
        metadata = {
            "title": "Sim → phong cách ảnh thực · Klein 4B",
            "source_image": chosen["name"], "split": klein_split,
            "evaluation_note": ("Giữ nguyên cấu hình đã chọn từ val; hiển thị toàn bộ tập test đã chạy."
                                if klein_split == "test" else "Hai ảnh dùng thử cấu hình; chưa phải kết quả test cuối."),
            "quality_note": "Ảnh sinh có thể thêm biển báo hoặc đổi vạch đường. Cần rà lại nhãn trước khi dùng GT nguồn.",
            "variants": [
                {"variant": "klein", "settings": {"model": "Klein 4B · NF4", "steps": protocol.get("steps"),
                    "seed": protocol.get("seed"), "prompt": protocol.get("prompt"), "seconds": chosen["seconds"]}},
                {"variant": "previous", "settings": chosen["previous_protocol"]},
            ],
        }
        local_comparison(metadata, chosen["paths"], labels={"original": "Sim gốc", "previous": "Realistic Vision · bản cũ",
                         "klein": "Klein 4B · bản mới"}, namespace="klein")
        st.stop()
    if screen == "So ảnh thử local":
        st.sidebar.caption("So sánh trực quan các ảnh đã sinh. Không chạy model khi xem.")
        local_comparison(local_metadata, local_paths)
        st.stop()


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

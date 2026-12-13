"""Presentation UI backed by the existing Sim2Real demo artifacts."""

from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from app.demo_data import luong2_gallery, overlay, qa_panel, read_json
from app.mentor_showcase import _load_w2_test_pack, render_wipe_slider
from app.structure_data import run_upload

METHODS = {
    "raw": "Sim gốc",
    "fda001": "FDA β=0.01",
    "soft_fda_isp": "Soft-FDA ISP",
    "hybrid_cn": "Hybrid ControlNet",
    "klein_raw": "Klein thô",
    "klein_dashcam": "Klein · Dashcam",
    "klein_vivid": "Klein Harmonized ★",
}
CASES = {500008: "Ca cải thiện", 500790: "Ca hạn chế"}
PILOT = "outputs/demo_uploads/test8_harmonized"
METRICS = "outputs/metrics"
L1_SOURCES = {
    "fda001": ("fda001", "FDA_001"),
    "soft_fda_isp": ("soft_fda_isp", "Soft_FDA_ISP"),
    "hybrid_cn": ("hybrid_cn", "Hybrid_ControlNet"),
    "klein_dashcam": ("klein_dashcam", "Klein_Dashcam"),
    "klein_vivid": ("klein_vivid", "Klein_Vivid_Star"),
}
PAGES = ("Overview", "Live Demo", "Results")


@st.cache_data(show_spinner=False, max_entries=100)
def load_image(path: Path, modified: int) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def rgb(path: Path) -> Image.Image:
    return load_image(path, path.stat().st_mtime_ns)


def format_metric(value, suffix=""):
    return f"{value:.2f}".replace(".", ",") + suffix if isinstance(value, (int, float)) else "—"


def go(page):
    st.session_state["showcase_page"] = page


def legacy():
    st.query_params.pop("view", None)


def back_to_showcase():
    st.query_params["view"] = "compact"


def load_results(root):
    metrics = root / METRICS
    fda = read_json(metrics / "luong2_w2_balanced/fda001_gate_real_bdd100k.json", {})
    soft = read_json(metrics / "luong2_w2_balanced/soft_fda_isp_gate_real_bdd100k.json", {})
    real = {}
    if fda:
        real.update({"Sim gốc": fda["before"], "FDA + Gate": fda["after"]})
    if soft:
        real.setdefault("Sim gốc", soft["before"])
        real["Soft-FDA ISP + Gate"] = soft["after"]

    fid = read_json(metrics / "w2_bal_test52_all6_clean_fid.json", {}).get("clean_fid", {})
    sim = {}
    for method, (key, fid_key) in L1_SOURCES.items():
        result = read_json(metrics / f"w2_bal_{key}_test.json", {})
        if result:
            sim.setdefault("raw", (result["before"], fid.get("Sim_Raw")))
            sim[method] = (result["after"], fid.get(fid_key))
    return real, sim


def render_overview(root, real, sim):
    intro, preview = st.columns([0.95, 1.3], gap="large", vertical_alignment="center")
    with intro:
        st.markdown('<h1 class="showcase-title">Từ ảnh mô phỏng<br>đến ảnh đường phố</h1>', unsafe_allow_html=True)
        st.write("Sai khác về ánh sáng và kết cấu có thể làm detector bỏ sót vật thể. "
                 "Nhóm chuyển phong cách ảnh Sim rồi kiểm tra lại từng hộp nhãn.")
        st.button("Mở Live Demo", type="primary", on_click=go, args=("Live Demo",), key="open_live")
    with preview:
        synthetic, real_preview = st.columns(2, gap="small")
        source = root / PILOT / "500008/original.png"
        gallery = luong2_gallery(root)
        if source.is_file() and gallery:
            try:
                sample = rgb(source)
                real_panel = rgb(gallery[0])
                # The saved BDD100K gallery is a three-column panel. Use one real view.
                panel_width = real_panel.width // 3
                real_panel = real_panel.crop((0, 0, panel_width, real_panel.height))
                synthetic.image(ImageOps.fit(sample, (540, 303)), width="stretch")
                synthetic.caption("VKITTI2 · mô phỏng")
                real_preview.image(ImageOps.fit(real_panel, (540, 303)), width="stretch")
                real_preview.caption("BDD100K · ảnh thật có pre-label")
            except (OSError, ValueError):
                st.info("Không đọc được ảnh minh họa miền dữ liệu.")
        else:
            st.info("Các ảnh minh họa chưa có trên máy này.")

    st.markdown(
        """
<section aria-label="Giải pháp của nhóm" class="showcase-solution">
  <h2>Giải pháp của nhóm</h2>
  <ol class="showcase-pipeline">
    <li><strong>Ảnh Sim + COCO</strong><span>VKITTI2 và SHIFT</span></li>
    <li class="showcase-focus"><strong>Chuyển phong cách</strong><span>FDA hoặc Klein Harmonized</span></li>
    <li class="showcase-focus"><strong>Kiểm tra giữ nhãn</strong><span>YOLO và Consistency Gate</span></li>
    <li><strong>Pre-label COCO</strong><span>Rà box trên CVAT</span></li>
  </ol>
</section>
""",
        unsafe_allow_html=True,
    )
    if "Sim gốc" in real and "FDA + Gate" in real:
        base, proposed = real["Sim gốc"], real["FDA + Gate"]
        with st.container(key="showcase_impact"):
            impact = st.columns(3)
            impact[0].metric("mAP Sim gốc", format_metric(base["mAP_50_95"], "%"), border=True)
            gain = proposed["mAP_50_95"] - base["mAP_50_95"]
            impact[1].metric("mAP FDA + Gate", format_metric(proposed["mAP_50_95"], "%"),
                             f"+{format_metric(gain)} điểm %", border=True)
            impact[2].metric("Tập đánh giá thật", f'{proposed["num_images"]} ảnh', border=True)
        st.caption("Luồng 2 · BDD100K Val · Precision tăng và recall giảm.")
    elif sim:
        st.caption("Mở Results để xem các kết quả Luồng 1 hiện có.")


def samples_for(root, pack):
    samples = {}
    raw = pack.get("methods", {}).get("raw", {}).get("paths", {})
    for record in pack.get("images", []):
        image_id = int(record["id"])
        if image_id in raw and any(image_id in method["paths"] for key, method in pack["methods"].items() if key != "raw"):
            samples[image_id] = (f'{record.get("source_dataset", "sim").upper()} · {record.get("condition") or record.get("weather", "—")} · {image_id}',
                                  record, raw[image_id])
    for image_id, label in CASES.items():
        folder = root / PILOT / str(image_id)
        if all((folder / f).is_file() for f in ("original.png", "klein_harmonized_vivid.png")):
            samples[image_id] = (f"{label} · Klein TEST 8 · {image_id}", None, folder / "original.png")
    return samples


def show_pair(before, after, method, layout, original="Sim gốc"):
    if before.size != after.size:
        st.error("Hai phiên bản khác kích thước. Không thể đối chiếu an toàn theo pixel.")
        return
    if layout == "Thanh trượt":
        render_wipe_slider(before, after, original, method)
    else:
        left, right = st.columns(2, gap="small")
        left.image(before, caption=original, width="stretch")
        right.image(after, caption=method, width="stretch")


def step_sample(ids, delta):
    current = ids.index(st.session_state["active_sample"])
    selected = ids[(current + delta) % len(ids)]
    st.session_state["selected_sample"] = selected
    st.session_state["active_sample"] = selected


def reset_sample(first):
    for key in ("show_boxes", "showcase_method", "showcase_layout", "showcase_boxes"):
        st.session_state.pop(key, None)
    st.session_state["selected_sample"] = first
    st.session_state["active_sample"] = first


def run_sample():
    st.session_state["active_sample"] = st.session_state["selected_sample"]


def render_saved(root, presenting):
    with st.spinner("Đang đọc các cặp ảnh…", show_time=False):
        pack = _load_w2_test_pack(str(root))
        samples = samples_for(root, pack)
    if not samples:
        st.info("Chưa tìm thấy cặp ảnh đã lưu. Chạy `python tools/demo_setup.py doctor` để kiểm tra dữ liệu.")
        return

    ids = list(samples)
    for key in ("active_sample", "selected_sample"):
        if st.session_state.get(key) not in samples:
            st.session_state[key] = ids[0]
    sample_col, run_col, previous, following, reset = st.columns(
        [3.2, 1.55, 0.85, 0.85, 0.9], gap="small", vertical_alignment="bottom"
    )
    sample_col.selectbox("Mẫu trình diễn", ids, format_func=lambda n: samples[n][0], key="selected_sample")
    run_col.button("Chạy demo", type="primary", width="stretch", on_click=run_sample)
    previous.button("Trước", on_click=step_sample, args=(ids, -1), width="stretch")
    following.button("Tiếp", on_click=step_sample, args=(ids, 1), width="stretch")
    reset.button("Đặt lại", on_click=reset_sample, args=(ids[0],), width="stretch")

    image_id = st.session_state["active_sample"]
    label, record, before_path = samples[image_id]
    methods = {
        key: method["paths"][image_id]
        for key, method in pack["methods"].items()
        if key != "raw" and image_id in method["paths"]
    } if record else {"klein_vivid": before_path.with_name("klein_harmonized_vivid.png")}
    preferred = "klein_vivid" if "klein_vivid" in methods else next(iter(methods))
    method = preferred
    layout = "Thanh trượt"
    boxes = "Kết quả YOLO"
    compare = pack.get("methods", {})
    if presenting:
        controls, status = st.columns([1, 5], vertical_alignment="center")
    else:
        options, controls, status = st.columns([1.5, 1, 4], vertical_alignment="center")
        with options.popover("Cài đặt nâng cao"):
            method = st.selectbox("Phương pháp", list(methods), index=list(methods).index(preferred),
                                  format_func=METHODS.get, key="showcase_method")
            layout = st.radio("Bố cục", ["Thanh trượt", "Song song"], horizontal=True, key="showcase_layout")
            boxes = st.radio("Loại box", ["Kết quả YOLO", "Nhãn gốc (GT)"], horizontal=True, key="showcase_boxes")
    prediction_ready = record is not None and all(
        compare[key]["preds"] is not None for key in ("raw", method)
    )
    show_boxes = controls.toggle("Hiện box", key="show_boxes",
                                  disabled=record is None or (boxes == "Kết quả YOLO" and not prediction_ready))
    status.caption(f"{label} · Kết quả đã tính sẵn")
    try:
        with st.spinner("Đang tải ảnh đối chiếu…", show_time=False):
            before, after = rgb(before_path), rgb(methods[method])
            metrics = None
            if show_boxes and record:
                gt = pack["anns_by_img"].get(image_id, [])
                if boxes == "Nhãn gốc (GT)":
                    before, after = overlay(before, gt), overlay(after, gt)
                elif prediction_ready:
                    active = {item["category_id"] for rows in pack["anns_by_img"].values() for item in rows}
                    names = {key: value for key, value in pack["cat_names"].items() if key in active}
                    original, changed = [
                        qa_panel(image, gt, [p for p in compare[key]["preds"] if int(p["image_id"]) == image_id], names)
                        for image, key in ((before, "raw"), (after, method))
                    ]
                    before, after = original[0], changed[0]
                    metrics = original[1], changed[1]
        show_pair(before, after, METHODS[method], layout)
    except (OSError, ValueError):
        st.error("Không đọc được cặp ảnh này. Hãy chọn mẫu khác.")
        return

    if record is None:
        results = read_json(root / PILOT / "assessment_test8_vivid.json", {}).get("methods", {})
        metrics = tuple(next((item for item in results.get(key, {}).get("per_image", [])
                              if item["id"] == image_id), None) for key in ("original", "klein_harmonized_vivid"))
    if metrics and all(metrics):
        cols = st.columns(3)
        for column, key, title in zip(cols, ("TP", "FP", "FN"), ("Bắt đúng", "Box thừa", "Bỏ sót")):
            column.metric(title, f"{metrics[0][key]} → {metrics[1][key]}", border=True)
        if show_boxes and record:
            st.caption("Xanh · đúng  |  Đỏ · dư  |  Vàng · sót · confidence ≥ 0,40 và IoU ≥ 0,50.")
    elif not prediction_ready and not presenting:
        st.caption("Mẫu này chưa có dự đoán theo từng box.")
    available_cases = [case for case in CASES if case in samples]
    for column, case in zip(st.columns(2), available_cases):
        column.button(CASES[case], on_click=reset_sample, args=(case,), key=f"try_case_{case}")


def render_inference(root):
    st.caption("Suy luận trực tiếp với Klein · xuất ảnh chuyển phong cách.")
    checkpoint = root / "weights/flux2_klein_4b_nf4/model_index.json"
    if not checkpoint.is_file():
        st.info("Máy này chưa có checkpoint Klein. Bạn có thể xem kết quả đã tính sẵn ngay.")
        return
    upload = st.file_uploader("Ảnh đầu vào", type=["jpg", "jpeg", "png"], max_upload_size=15)
    if upload is None:
        return
    method = st.selectbox("Phương pháp", ["klein", "klein_harmonized"],
                          format_func={"klein": "Klein 4B", "klein_harmonized": "Klein + bảo vệ cấu trúc"}.get)
    with st.form("live_inference"):
        run = st.form_submit_button("Xử lý ảnh", type="primary")
    if run:
        try:
            with st.spinner("Đang xử lý ảnh trên máy…", show_time=True):
                paths = run_upload(root, upload.getvalue(), method)["paths"]
                st.session_state["showcase_inference"] = upload.file_id, method, paths
        except (OSError, RuntimeError, ValueError, Image.DecompressionBombError) as error:
            st.session_state.pop("showcase_inference", None)
            st.error(str(error) if str(error) and not isinstance(error, OSError) else "Không đọc được tệp ảnh.")
    saved = st.session_state.get("showcase_inference")
    if saved and saved[:2] == (upload.file_id, method):
        try:
            paths = saved[2]
            show_pair(rgb(paths["original"]), rgb(paths[method]), "Ảnh sau xử lý", "Song song", original="Ảnh tải lên")
        except (OSError, UnidentifiedImageError):
            st.error("Không đọc được ảnh kết quả đã lưu.")


def render_live(root):
    st.title("Live Demo")
    top, presentation = st.columns([3, 1], vertical_alignment="center")
    presenting = presentation.toggle("Chế độ trình diễn", key="showcase_presenting")
    if presenting:
        render_saved(root, True)
    else:
        mode = top.segmented_control("Nguồn kết quả", ["Kết quả đã tính sẵn", "Suy luận trực tiếp"],
                                     default="Kết quả đã tính sẵn", label_visibility="collapsed",
                                     key="showcase_mode", selection_mode="single")
        if mode == "Suy luận trực tiếp":
            render_inference(root)
        else:
            render_saved(root, False)


def render_results(root, real, sim):
    st.title("Results")
    st.caption("Luồng 2 · YOLOv8n trên ảnh BDD100K Val")
    if real:
        rows = []
        for name, result in real.items():
            retention = result["retention"]["iou_50"]
            rows.append({"Dữ liệu train": name, "mAP 50–95 (%)": result["mAP_50_95"],
                         "AP nhỏ (%)": result["AP_small"], "Precision (%)": retention["retention_rate_pct"],
                         "Recall (%)": retention["recall_pct"]})
        chart, table = st.columns([1, 1.3], gap="large")
        chart.vega_lite_chart(rows, {
            "height": 185,
            "mark": {"type": "bar", "cornerRadiusEnd": 5},
            "encoding": {
                "y": {"field": "Dữ liệu train", "type": "nominal", "sort": None, "axis": {"title": None}},
                "x": {"field": "mAP 50–95 (%)", "type": "quantitative", "scale": {"zero": True}},
                "color": {"condition": {"test": "datum['Dữ liệu train'] === 'Sim gốc'", "value": "#64748b"},
                          "value": "#2563eb"},
                "tooltip": [{"field": "Dữ liệu train"}, {"field": "mAP 50–95 (%)", "type": "quantitative"}],
            },
        }, width="stretch")
        table.dataframe(rows, hide_index=True, width="stretch")
        table.caption("Tập validation miền thật cũng được dùng để chọn checkpoint.")
    else:
        st.info("Chưa có tệp kết quả Luồng 2.")

    st.subheader("Luồng 1 · W2 Balanced TEST")
    if sim:
        baseline = next(iter(sim.values()))[0]
        st.caption(f'{baseline["num_images"]} ảnh Sim · {baseline["num_gt"]:,} box GT · YOLOv8m cố định'.replace(",", "."))
        st.dataframe([
            {"Phương pháp": METHODS[key], "mAP 50–95 (%)": result["mAP_50_95"],
             "Clean-FID ↓": fid, "Recall (%)": result["retention"]["iou_50"]["recall_pct"]}
            for key, (result, fid) in sim.items()
        ], hide_index=True, width="stretch")
    else:
        st.info("Chưa có tệp kết quả Luồng 1.")
    with st.expander("Ca cải thiện và ca hạn chế"):
        cases = samples_for(root, {})
        if not cases:
            st.info("Chưa có các cặp ảnh Klein TEST 8.")
        for column, image_id in zip(st.columns(2), CASES):
            if image_id in cases:
                column.button(CASES[image_id], on_click=open_case, args=(image_id,), key=f"open_case_{image_id}")
                column.caption(f"Klein TEST 8 · {image_id}")
    with st.expander("Phạm vi và nguồn số liệu"):
        st.write("Bộ W2 TEST và BDD100K Val có giao thức riêng. Repo chưa có kết quả Luồng 2 cho Klein "
                 "hoặc bảng CVAT đã chấm tay.")
        st.link_button("Báo cáo cuối kỳ (11_final_report.md)", "https://github.com/AI20K-Build-Phase-Cohort-5/A-017/blob/main/N3-10B-sim2real-style-transfer/docs/11_final_report.md")
        st.button("Về Sim2Real Studio đầy đủ (4 tab)", on_click=legacy)


def open_case(image_id):
    reset_sample(image_id)
    go("Live Demo")


def render_showcase(root):
    css = (Path(__file__).with_name("showcase.css")).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    brand, nav = st.columns([1, 1.55], vertical_alignment="center")
    brand.markdown('<div class="showcase-brand"><span aria-hidden="true">◩</span>'
                   '<strong>Sim2Real Studio</strong><small>A-017</small></div>', unsafe_allow_html=True)
    if "showcase_page" not in st.session_state:
        st.session_state["showcase_page"] = "Overview"
    page = nav.segmented_control("Điều hướng", PAGES, selection_mode="single",
                                 label_visibility="collapsed", key="showcase_page")
    page = page or "Overview"
    if page == "Live Demo":
        render_live(root)
        return
    real, sim = load_results(root)
    if page == "Results":
        render_results(root, real, sim)
    else:
        render_overview(root, real, sim)

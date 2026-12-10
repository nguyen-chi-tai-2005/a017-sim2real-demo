"""Streamlit view for saved comparisons and real colour-only upload inference."""
import hashlib
import json
from pathlib import Path

import streamlit as st

from app.structure_data import run_upload, structure_catalog


LABELS = {"original": "Sim gốc", "guided": "Ảnh AI",
          "colour_only": "Chỉnh màu", "hybrid": "Ghép nền", "klein": "Klein · ảnh AI"}


def render(root, comparison):
    st.sidebar.caption("Demo v2 · Klein / Giữ cấu trúc")
    st.markdown('<div class="eyebrow">SIM2REAL STUDIO</div>', unsafe_allow_html=True)
    st.title("Từ mô phỏng đến ảnh thực")
    mode = st.radio("Nguồn ảnh", ["Ảnh mẫu VAL", "Tải ảnh SIM khác"], horizontal=True, key="structure_source",
                    format_func=lambda value: "Ảnh mẫu" if value == "Ảnh mẫu VAL" else "Tải ảnh của bạn",
                    label_visibility="collapsed")
    if mode == "Ảnh mẫu VAL":
        datasets = {split: rows for split in ("test", "val") if (rows := structure_catalog(root, split))}
        if not datasets:
            st.info("Giao diện mới đã sẵn sàng. Máy này chưa có gói ảnh TEST/VAL.")
            st.write("Nhập gói `sim2real_demo_assets.zip` từ máy nguồn để xem ảnh mẫu; hoặc chọn **Tải ảnh của bạn** sau khi cài model.")
            with st.expander("Thiết lập máy mới", expanded=True):
                st.code("python tools/demo_setup.py import --archive /path/to/sim2real_demo_assets.zip --sha256 <SHA256>\npython tools/demo_setup.py doctor", language="bash")
                st.markdown("[Hướng dẫn cài đặt](https://github.com/AI20K-Build-Phase-Cohort-5/A-017/blob/main/N3-10B-sim2real-style-transfer/docs/09_demo_portable.md)")
            return
        split = st.sidebar.radio("Tập ảnh", list(datasets), format_func=str.upper, key="structure_split")
        records = datasets[split]
        names = {row["name"]: row for row in records}
        name = st.sidebar.selectbox("Ảnh mẫu", list(names), key="structure_image",
                                   format_func=lambda value: f"Khung hình {Path(value).stem.rsplit('_', 1)[-1].lstrip('0') or '0'}")
        st.sidebar.image(str(names[name]["paths"]["original"]), width="stretch")
        st.sidebar.caption(f"{len(records)} ảnh mẫu · {split.upper()}")
        metadata = {"hide_header": True, "source_image": name, "split": split,
                    "evaluation_note": ("8 ảnh TEST · chỉnh màu dùng mask ước lượng, cùng luồng upload. Ảnh AI là kết quả Klein TEST đã lưu. Ghép nền chỉ có trên VAL. Chưa tính điểm detector cho bản chỉnh màu TEST. Tập TEST này đã được xem trong các lần thử trước, không phải holdout độc lập mới."
                                        if split == "test" else "Hai ảnh phát triển cấu hình; không phải kết quả trên dữ liệu chưa thấy."),
                    "quality_note": ("Chỉnh màu vẫn còn vẻ CGI. Ảnh Klein có thể thay đổi hoặc sinh thêm vật thể."
                                     if split == "test" else "Chỉnh màu vẫn còn vẻ CGI. Ghép nền dùng mask kiểm tra, vẫn có thể bỏ sót lỗi.")}
        comparison(metadata, names[name]["paths"], labels=LABELS, namespace="structure")
        if split == "test":
            return
        with st.expander("Đánh giá · 2 ảnh VAL"):
            path = root / "outputs/structure_math_pilot/assessment.json"
            if path.is_file():
                report = json.loads(path.read_text())
                st.dataframe([{"Phương pháp": LABELS.get(key, key), **value}
                              for key, value in report["methods"].items()], hide_index=True)
                st.caption("TP/FP/FN: YOLOv8m, conf 0.40, IoU 0.50. Điểm detector không đo độ chân thực.")
    else:
        backend = st.radio("Cách xử lý", ["klein", "colour_only"], horizontal=True, key="structure_backend",
                           format_func=lambda value: "Klein · ảnh AI" if value == "klein" else "Chỉnh màu · nhanh")
        st.caption("Klein có thể thay đổi vật thể · lần nạp model đầu sẽ lâu hơn." if backend == "klein"
                   else "Chỉnh màu, giữ bố cục · không cần nhãn hoặc depth.")
        uploaded = st.file_uploader("Chọn ảnh SIM", type=["png", "jpg", "jpeg"], key="structure_upload",
                                   help="PNG/JPG · 15 MB. Klein: khoảng 1 triệu pixel; chỉnh màu: 2 triệu pixel.")
        if uploaded is None:
            st.caption("PNG / JPG · 15 MB · Klein ≤ khoảng 1 triệu pixel")
            return
        payload = uploaded.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        if st.button("Xử lý ảnh", type="primary", key="structure_process"):
            st.session_state.pop("structure_upload_result", None)
            try:
                with st.spinner("Đang nạp Klein và sinh ảnh trên GPU…" if backend == "klein" else "Đang chuyển màu…"):
                    result = run_upload(root, payload, method=backend)
                st.session_state["structure_upload_result"] = {"digest": digest, "method": backend, "result": result}
            except (ValueError, RuntimeError, OSError, TimeoutError) as error:
                st.error(str(error))
            except Exception:
                st.error("Không xử lý được ảnh. Kiểm tra ảnh đầu vào và bộ model local.")
        saved = st.session_state.get("structure_upload_result", {})
        if saved.get("digest") == digest and saved.get("method") == backend:
            result = saved["result"]
            seconds = result['metadata'].get('seconds_total', result['metadata']['seconds'])
            st.caption(f"Hoàn tất · {seconds} giây")
            metadata = {"hide_header": True, "source_image": "uploaded_sim.png", "split": "ảnh tải lên",
                        "evaluation_note": "Chưa có nhãn để chấm điểm ảnh này.",
                        "quality_note": ("Klein pretrained NF4, 4 bước, seed 42. Không có depth/segmentation thật cho ảnh upload; có thể sinh thêm, xóa hoặc thay đổi vật thể. Không bảo đảm tái sử dụng nhãn gốc."
                                         if backend == "klein" else "Chuyển màu theo mask ước lượng; có thể sai và còn vẻ CGI. Tông tham chiếu từ ảnh AI mẫu."),
                        "variants": [{"variant": backend, "settings": result['metadata']}]}
            comparison(metadata, result["paths"], labels=LABELS, namespace="upload")

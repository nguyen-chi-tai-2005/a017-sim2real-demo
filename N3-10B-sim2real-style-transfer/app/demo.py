from pathlib import Path

import streamlit as st

VIS_DIR = Path("outputs/qa_vis")
METRICS_DIR = Path("outputs/metrics")

st.set_page_config(page_title="Sim2Real QA Demo", layout="wide")
st.title("Sim2Real Style Transfer: QA Demo")
st.caption(
    "Cột: [Sim + GT] | [Sim + Pre-label] | [Stylized + Pre-label]. "
    "Xanh lá = TP, đỏ = FP, vàng = FN."
)

tab_vis, tab_metrics = st.tabs(["Ảnh đối chiếu", "Bảng điểm"])

with tab_vis:
    imgs = sorted(VIS_DIR.glob("*.jpg"))
    if not imgs:
        st.warning(f"Chưa có ảnh trong {VIS_DIR}. Chạy src.qa.visualize_comparison trước.")
    else:
        pick = st.selectbox("Chọn ảnh", imgs, format_func=lambda p: p.name)
        st.image(str(pick), width="stretch")

with tab_metrics:
    mds = sorted(METRICS_DIR.glob("*.md"))
    if not mds:
        st.warning(f"Chưa có file .md trong {METRICS_DIR}.")
    else:
        choice = st.selectbox("Chọn bảng điểm", mds, format_func=lambda p: p.stem)
        st.markdown(choice.read_text(encoding="utf-8"))
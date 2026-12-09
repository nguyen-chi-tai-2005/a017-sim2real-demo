from pathlib import Path

import streamlit as st

CANDIDATE_VIS_DIRS = [
    Path("outputs/qa_vis"),
    Path("outputs/visualizations/demo40_fda_b001"),
    Path("outputs/visualizations/demo40_sd15_controlnet"),
    Path("docs/qa_samples"),
    Path("docs/qa_samples_fda"),
]
EXTRA_VIS_DIRS = (
    sorted(
        d
        for d in Path("outputs/visualizations").iterdir()
        if d.is_dir() and d not in CANDIDATE_VIS_DIRS and any(d.glob("*.jpg"))
    )
    if Path("outputs/visualizations").is_dir()
    else []
)
AVAILABLE_VIS_DIRS = [
    d for d in [*CANDIDATE_VIS_DIRS, *EXTRA_VIS_DIRS] if d.exists() and any(d.glob("*.jpg"))
]
METRICS_DIR = Path("outputs/metrics")

st.set_page_config(page_title="Sim2Real QA Demo", layout="wide")
st.title("Sim2Real Style Transfer: QA & Pre-label Demo")
st.caption(
    "Cột: [1. Sim + GT] | [2. Sim + Pre-label] | [3. Stylized + Pre-label]. "
    "Xanh lá = TP, đỏ = FP, vàng = FN."
)

tab_vis, tab_metrics = st.tabs(["Ảnh đối chiếu", "Bảng điểm"])

with tab_vis:
    if not AVAILABLE_VIS_DIRS:
        st.warning("Chưa có ảnh đối chiếu. Chạy `python -m src.qa.visualize_comparison` trước.")
    else:
        vis_dir = (
            st.selectbox(
                "Chọn bộ ảnh phương pháp",
                AVAILABLE_VIS_DIRS,
                format_func=lambda p: str(p),
            )
            if len(AVAILABLE_VIS_DIRS) > 1
            else AVAILABLE_VIS_DIRS[0]
        )
        imgs = sorted(vis_dir.glob("*.jpg"))
        st.caption(f"Nguồn ảnh: `{vis_dir}` ({len(imgs)} ảnh)")
        pick = st.selectbox("Chọn ảnh", imgs, format_func=lambda p: p.name)
        st.image(str(pick), width="stretch")

with tab_metrics:
    mds = sorted(METRICS_DIR.rglob("*.md"))
    if not mds:
        st.warning(f"Chưa có file .md trong {METRICS_DIR}.")
    else:
        choice = st.selectbox(
            "Chọn bảng điểm (ControlNet / FDA / Split)",
            mds,
            format_func=lambda p: str(p.relative_to(METRICS_DIR)).removesuffix(".md"),
        )
        st.markdown(choice.read_text(encoding="utf-8"))
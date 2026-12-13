"""Executive Mentor Showcase UI for Sim2Real Style Transfer & Pre-label Evaluation (A-017).

Integrates Lead 1's balanced Week 2 Luồng 1 & Luồng 2 benchmarks with Lead 2's FLUX.2 Klein
Harmonized ★ (W2 TEST-52 + TEST 8 / VAL 8 bundles, per-frame seed policy & rollback masks)
and 6-method Clean-FID against 150 independent Real BDD100K Val images.
"""

from __future__ import annotations

import base64
import io
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageDraw

from app.demo_data import (
    luong2_gallery,
    overlay,
    qa_panel,
    read_json,
    tv5_qa_summary,
    week2_summary,
)
from app.structure_data import harmonized_bundle_catalog
from app.structure_demo import LABELS as KLEIN_BUNDLE_LABELS
from app.structure_demo import METHOD_TABLE_LABELS as KLEIN_TABLE_LABELS

W2_METHOD_SPECS: tuple[tuple[str, str, str, str | None], ...] = (
    ("raw", "Sim gốc (VKITTI2 + SHIFT)", "data/processed/sim_week2_merged", "outputs/prelabels/w2_bal_raw.json"),
    (
        "fda001",
        "Condition-Matched FDA (β=0.01) ★",
        "data/stylized/w2_balanced_fda001",
        "outputs/prelabels/w2_bal_fda001.json",
    ),
    (
        "soft_fda_isp",
        "Soft-FDA + Dashcam ISP (0 GPU) ★",
        "data/stylized/w2_balanced_soft_fda_isp",
        "outputs/prelabels/w2_bal_soft_fda_isp.json",
    ),
    (
        "hybrid_cn",
        "Hybrid FDA → SD1.5 ControlNet + Protect",
        "data/stylized/w2_bal_test52_hybrid_cn_protect",
        "outputs/prelabels/w2_bal_test52_hybrid_cn.json",
    ),
    (
        "klein_raw",
        "FLUX.2 Klein thô (Chưa lọc đồ thừa)",
        "data/stylized/w2_balanced_klein_harmonized/_klein_work",
        None,
    ),
    (
        "klein_dashcam",
        "FLUX.2 Klein Harmonized · màu dashcam ★ (Top FID)",
        "data/stylized/w2_balanced_klein_harmonized_dashcam",
        "outputs/prelabels/w2_bal_klein_dashcam.json",
    ),
    (
        "klein_vivid",
        "FLUX.2 Klein Harmonized ★ (màu Klein)",
        "data/stylized/w2_balanced_klein_harmonized",
        "outputs/prelabels/w2_bal_klein_vivid.json",
    ),
)


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _show_img(target: Any, im_or_path: Image.Image | Path, caption: str | None = None, *, lossless: bool = False) -> None:
    """Render an image via inline base64 data-URI so IDE/proxy /media endpoints never 404."""
    im = _load_rgb(im_or_path) if isinstance(im_or_path, Path) else im_or_path.convert("RGB")
    buf = io.BytesIO()
    if lossless:
        im.save(buf, format="PNG")
        mime = "image/png"
    else:
        im.save(buf, format="JPEG", quality=92, optimize=True)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    alt_txt = escape(caption or "Sim2Real visual")
    cap_html = f"<figcaption>{escape(caption)}</figcaption>" if caption else ""
    target.markdown(
        f'<figure class="s2r-fig"><img src="data:{mime};base64,{b64}" alt="{alt_txt}">{cap_html}</figure>',
        unsafe_allow_html=True,
    )


def render_wipe_slider(before: Image.Image, after: Image.Image, before_label: str, after_label: str) -> None:
    """Polished HTML5 interactive before/after comparison slider (mouse + touch + range)."""
    if before.size != after.size:
        after = after.resize(before.size, Image.Resampling.BILINEAR)
    b64_before = base64.b64encode(_png_bytes(before)).decode()
    b64_after = base64.b64encode(_png_bytes(after)).decode()
    width, height = before.size
    st.iframe(
        f"""
    <style>
      * {{ box-sizing: border-box; }}
      body {{ margin: 0; font: 13px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #334155; }}
      .wrap {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 10px; }}
      .stage {{
        position: relative;
        aspect-ratio: {width} / {height};
        overflow: hidden;
        border-radius: 10px;
        background: #0f172a;
        user-select: none;
        cursor: ew-resize;
      }}
      img {{ width: 100%; height: 100%; object-fit: contain; display: block; pointer-events: none; }}
      .top {{ position: absolute; inset: 0; clip-path: inset(0 50% 0 0); }}
      .divider {{
        position: absolute; top: 0; bottom: 0; left: 50%;
        width: 2px; margin-left: -1px;
        background: rgba(255, 255, 255, 0.95);
        box-shadow: 0 0 12px rgba(15, 23, 42, 0.55);
        pointer-events: none;
      }}
      .knob {{
        position: absolute; top: 50%; left: 50%;
        transform: translate(-50%, -50%);
        width: 42px; height: 42px; border-radius: 999px;
        background: #ffffff; color: #0f172a;
        display: grid; place-items: center;
        font-weight: 800; font-size: 16px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.38);
        border: 2px solid #2563eb;
      }}
      .tag {{
        position: absolute; top: 12px;
        background: rgba(15, 23, 42, 0.84);
        backdrop-filter: blur(6px);
        color: #f8fafc;
        padding: 6px 11px; border-radius: 999px;
        font-size: 12px; font-weight: 650;
        border: 1px solid rgba(255, 255, 255, 0.16);
      }}
      .tag-right {{ background: rgba(30, 58, 138, 0.88); border-color: rgba(147, 197, 253, 0.35); }}
      .bar {{
        display: flex; align-items: center; gap: 12px;
        padding: 8px 4px 2px 4px;
      }}
      .bar span {{ font-size: 12px; font-weight: 600; color: #475569; white-space: nowrap; }}
      input[type=range] {{
        flex: 1; margin: 0; height: 32px; cursor: ew-resize; accent-color: #2563eb;
      }}
    </style>
    <div class="wrap">
      <div class="stage" id="stage">
        <img src="data:image/png;base64,{b64_after}" alt="{escape(after_label)}">
        <div class="top" id="top"><img src="data:image/png;base64,{b64_before}" alt="{escape(before_label)}"></div>
        <div class="divider" id="line"><div class="knob">⇄</div></div>
        <span class="tag" style="left:12px">◀ {escape(before_label)}</span>
        <span class="tag tag-right" style="right:12px">{escape(after_label)} ▶</span>
      </div>
      <div class="bar">
        <span>Kéo thanh trượt hoặc rê chuột trực tiếp trên ảnh</span>
        <input id="pos" type="range" min="0" max="100" value="50">
      </div>
    </div>
    <script>
      const pos = document.getElementById('pos');
      const topEl = document.getElementById('top');
      const lineEl = document.getElementById('line');
      const stage = document.getElementById('stage');
      function setSplit(v) {{
        const pct = Math.max(0, Math.min(100, Number(v)));
        pos.value = pct;
        topEl.style.clipPath = 'inset(0 ' + (100 - pct) + '% 0 0)';
        lineEl.style.left = pct + '%';
      }}
      pos.addEventListener('input', e => setSplit(e.target.value));
      let dragging = false;
      function moveFromEvent(e) {{
        const r = stage.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        setSplit(((clientX - r.left) / r.width) * 100);
      }}
      stage.addEventListener('mousedown', e => {{ dragging = true; moveFromEvent(e); }});
      window.addEventListener('mouseup', () => {{ dragging = false; }});
      window.addEventListener('mousemove', e => {{ if (dragging) moveFromEvent(e); }});
      stage.addEventListener('touchstart', e => {{ dragging = true; moveFromEvent(e); }}, {{passive: true}});
      stage.addEventListener('touchmove', e => {{ if (dragging) moveFromEvent(e); }}, {{passive: true}});
    </script>
    """,
        height="content",
    )


def _resolve_method_image(base_dir: Path, rel_file_name: str, image_id: int, m_key: str) -> Path | None:
    if not base_dir.is_dir():
        return None
    if m_key == "klein_raw":
        cand = base_dir / f"id_{image_id}" / "klein_candidate.png"
        return cand if cand.is_file() else None
    rel = Path(rel_file_name)
    candidates = [
        base_dir / rel,
        base_dir / rel.with_suffix(".png"),
        base_dir / rel.with_suffix(".jpg"),
        base_dir / "images" / rel.name,
        base_dir / rel.name,
        base_dir / Path(rel.name).with_suffix(".png"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


@st.cache_data(show_spinner=False)
def _load_w2_test_pack(root_str: str) -> dict[str, Any]:
    root = Path(root_str)
    gt_path = root / "data/processed/sim_week2_merged/sim_week2_balanced_core_bdd10.json"
    if not gt_path.is_file():
        return {"available": False}
    gt = read_json(gt_path, {})
    test_imgs = [im for im in gt.get("images", []) if im.get("split") == "test"]
    if not test_imgs:
        return {"available": False}

    avail_methods: dict[str, dict[str, Any]] = {}
    for m_key, m_label, rel_dir, pred_rel in W2_METHOD_SPECS:
        bdir = root / rel_dir
        found_paths: dict[int, Path] = {}
        for im in test_imgs:
            iid = int(im["id"])
            p = _resolve_method_image(bdir, im["file_name"], iid, m_key)
            if p is not None:
                found_paths[iid] = p
        if len(found_paths) >= 8:
            avail_methods[m_key] = {
                "label": m_label,
                "paths": found_paths,
                "preds": read_json(root / pred_rel, None) if pred_rel else None,
            }

    if not avail_methods:
        return {"available": False}

    common_ids = set.intersection(*(set(m["paths"]) for m in avail_methods.values()))
    usable_imgs = [
        im for im in test_imgs
        if int(im["id"]) in (common_ids or set(next(iter(avail_methods.values()))["paths"]))
    ]
    anns_by_img: dict[int, list[dict]] = {}
    for a in gt.get("annotations", []):
        anns_by_img.setdefault(int(a["image_id"]), []).append(a)
    cat_names = {int(c["id"]): c["name"] for c in gt.get("categories", [])}

    klein_work_root = root / "data/stylized/w2_balanced_klein_harmonized/_klein_work"
    klein_meta_by_id: dict[int, dict[str, Any]] = {}
    for im in usable_imgs:
        iid = int(im["id"])
        work_dir = klein_work_root / f"id_{iid}"
        meta_file = work_dir / "metadata.json"
        mask_file = work_dir / "ai_blend_mask_harmonized.png"
        cand_file = work_dir / "klein_candidate.png"
        if meta_file.is_file():
            meta = read_json(meta_file, {})
            policy = meta.get("seed_policy") or {}
            chosen_seed = meta.get("seed")
            klein_meta_by_id[iid] = {
                "seed": chosen_seed,
                "tried": policy.get("tried") or ([chosen_seed] if chosen_seed is not None else []),
                "score": (policy.get("scores") or {}).get(str(chosen_seed)) or {},
                "seconds": meta.get("inference_seconds"),
                "mask_path": str(mask_file) if mask_file.is_file() else None,
                "cand_path": str(cand_file) if cand_file.is_file() else None,
            }

    return {
        "available": bool(usable_imgs),
        "images": usable_imgs,
        "methods": avail_methods,
        "anns_by_img": anns_by_img,
        "cat_names": cat_names,
        "klein_meta_by_id": klein_meta_by_id,
    }


def _render_hero_banner() -> None:
    st.markdown(
        """
<div class="s2r-hero">
  <div class="s2r-hero-top">
    <span class="s2r-badge">◈ A-017 · ĐỘI AI PHƯỢNG HOÀNG · SIM2REAL STUDIO</span>
    <span class="s2r-badge s2r-badge-green">✓ SHA-256 LOCKED · 0 DATA LEAKAGE · 6 PHƯƠNG PHÁP ĐỒNG BỘ</span>
  </div>
  <h1>Thu Hẹp Khoảng Cách Miền (Sim2Real) & Đánh Giá Chất Lượng Pre-label</h1>
  <p>
    Hệ thống chuyển đổi phong cách ảnh mô phỏng (<strong>VKITTI2 + SHIFT</strong>) sang miền giao thông thực tế
    (<strong>BDD100K · 10 lớp chuẩn</strong>), kết hợp bảo vệ hình học vật thể (<strong>FLUX.2 Klein Harmonized ★</strong>,
    <strong>Condition-Matched FDA & Soft-FDA ISP</strong>) và cổng lọc nhất quán (<strong>Consistency Gate</strong>).
  </p>
  <div class="s2r-pill-row">
    <span class="s2r-pill"><strong>Luồng 2 (150 ảnh BDD100K thật):</strong> +0.46 pp mAP (+9.5%) · +15.28 pp Retention · −1,522 FP</span>
    <span class="s2r-pill"><strong>FLUX.2 Klein Harmonized ★:</strong> Clean-FID 204.50 (−6.01 vs Sim) · Gate 29.21% (Top 1) · TEST 8 +2.92 pp mAP</span>
    <span class="s2r-pill"><strong>FDA & Soft-FDA ISP (0 GPU):</strong> Luồng 1 +0.12 pp mAP · Khử −49.16 điểm nhiễu FID</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def _render_detail_loupe(before: Image.Image, after: Image.Image, left_label: str, right_label: str, ns: str) -> None:
    with st.expander("🔍 Kính lúp soi chi tiết vật thể nhỏ & kết cấu bề mặt (Zoom 2× – 6×)"):
        if before.size != after.size:
            after = after.resize(before.size, Image.Resampling.BILINEAR)
        c1, c2, c3 = st.columns(3)
        cx = c1.slider("Tâm ngang (%)", 0, 100, 50, key=f"{ns}_zx")
        cy = c2.slider("Tâm dọc (%)", 0, 100, 55, key=f"{ns}_zy")
        zoom = c3.slider("Độ phóng đại", 2, 6, 4, key=f"{ns}_zz")
        w, h = before.size
        cw, ch = max(16, w // zoom), min(h, max(16, w // zoom))
        x0 = max(0, min(w - cw, round(w * cx / 100 - cw / 2)))
        y0 = max(0, min(h - ch, round(h * cy / 100 - ch / 2)))
        box = (x0, y0, x0 + cw, y0 + ch)
        guide = before.copy()
        ImageDraw.Draw(guide).rectangle(box, outline="#2563eb", width=4)
        _show_img(st, guide, caption="Vùng đang phóng đại (khung xanh dương)")
        z1, z2 = st.columns(2)
        _show_img(z1, before.crop(box), caption=f"Zoom {zoom}× · {left_label}", lossless=True)
        _show_img(z2, after.crop(box), caption=f"Zoom {zoom}× · {right_label}", lossless=True)


def _render_klein_mechanism_triptych(cand_path: Path | None, mask_path: Path | None, final_path: Path | None) -> None:
    if not (cand_path and mask_path and final_path and cand_path.is_file() and mask_path.is_file() and final_path.is_file()):
        return
    with st.expander("🛡️ Cơ chế chặn đồ dư thừa 3 bước của Klein Harmonized ★ (SegFormer + Edge Gate + Laplacian Rollback)"):
        cols = st.columns(3)
        _show_img(cols[0], cand_path, caption="1. Klein thô (chưa lọc đồ dư thừa)")
        _show_img(cols[1], mask_path, caption="2. Mask lọc (Đen = vùng rollback khóa hình học)", lossless=True)
        _show_img(cols[2], final_path, caption="3. Klein Harmonized ★ (giữ 100% màu Klein vùng trắng)")


def _format_frame_label(im: dict[str, Any]) -> str:
    src = (im.get("source_dataset") or "sim").upper()
    weather = im.get("weather") or "clear"
    tod = im.get("timeofday") or "daytime"
    fname = Path(im["file_name"]).name
    return f"[{src} · {weather}/{tod}] {fname} (ID {im['id']})"


def _render_inline_klein_bundle8(root: Path) -> None:
    bundles = {}
    summaries = {}
    for sp in ("test", "val"):
        rows, summ = harmonized_bundle_catalog(root, sp)
        if rows:
            bundles[sp] = rows
            summaries[sp] = summ
    if not bundles:
        st.info("Chưa tìm thấy bundle TEST 8 / VAL 8.")
        return

    bc1, bc2, bc3, bc4 = st.columns([1.0, 1.8, 1.4, 1.4])
    sp = bc1.selectbox(
        "Tập đánh giá",
        list(bundles.keys()),
        format_func=lambda k: f"{k.upper()} ({len(bundles[k])} ảnh)",
        key="kb8_split",
    )
    records = bundles[sp]
    rec_by_name = {r["name"]: r for r in records}
    chosen_name = bc2.selectbox(
        "Chọn khung hình VKITTI2",
        list(rec_by_name.keys()),
        format_func=lambda n: f"Khung hình {Path(n).stem.rsplit('_', 1)[-1].lstrip('0') or '0'} ({n})",
        key=f"kb8_frame_{sp}",
    )
    selected = rec_by_name[chosen_name]
    p_keys = list(selected["paths"].keys())
    default_after = p_keys.index("klein_harmonized_vivid") if "klein_harmonized_vivid" in p_keys else len(p_keys) - 1
    left_k = bc3.selectbox("Bên trái (Trước)", p_keys, index=0, format_func=KLEIN_BUNDLE_LABELS.get, key=f"kb8_left_{sp}")
    right_k = bc4.selectbox("Bên phải (Sau)", p_keys, index=default_after, format_func=KLEIN_BUNDLE_LABELS.get, key=f"kb8_right_{sp}")

    summ = summaries.get(sp) or {}
    methods_s = summ.get("methods", {})
    harm = methods_s.get("klein_harmonized_vivid") or methods_s.get("klein_harmonized_new")
    sim_orig = methods_s.get("original")
    raw_ai = methods_s.get("klein_raw")
    if harm and sim_orig and raw_ai:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            f"mAP@[50:95] · {sp.upper()} 8",
            f"{harm['mAP_50_95']:.2f}%",
            f"{harm['mAP_50_95'] - sim_orig['mAP_50_95']:+.2f} pp vs Sim gốc",
        )
        k2.metric(
            f"mAP@50 · {sp.upper()} 8",
            f"{harm['mAP_50']:.2f}%",
            f"{harm['mAP_50'] - sim_orig['mAP_50']:+.2f} pp vs Sim gốc",
        )
        k3.metric(
            f"Precision @0.4 · {sp.upper()} 8",
            f"{harm['precision_at_04']:.1f}%",
            f"{harm['totals']['TP']} TP / {harm['totals']['FP']} FP",
        )
        k4.metric("Chi phí Fine-tune", "0đ (Training-free)", "~1.7 lần sinh/ảnh · Seed Policy 0 GT")

    with Image.open(selected["paths"][left_k]) as im_a, Image.open(selected["paths"][right_k]) as im_b:
        before_im, after_im = im_a.convert("RGB"), im_b.convert("RGB")

    v_col1, v_col2 = st.columns([3.0, 1.0])
    v_mode = v_col1.radio("Chế độ xem", ["Kéo thanh trượt", "Đặt song song"], horizontal=True, key=f"kb8_vmode_{sp}", label_visibility="collapsed")
    v_col2.download_button(
        "⬇ Tải ảnh Sau (.png)",
        _png_bytes(after_im),
        f"{Path(chosen_name).stem}_{right_k}.png",
        "image/png",
        width="stretch",
        key=f"kb8_dl_{sp}",
    )
    if v_mode == "Kéo thanh trượt":
        render_wipe_slider(before_im, after_im, KLEIN_BUNDLE_LABELS.get(left_k, left_k), KLEIN_BUNDLE_LABELS.get(right_k, right_k))
    else:
        c1, c2 = st.columns(2)
        _show_img(c1, before_im, caption=KLEIN_BUNDLE_LABELS.get(left_k, left_k))
        _show_img(c2, after_im, caption=KLEIN_BUNDLE_LABELS.get(right_k, right_k))

    _render_klein_mechanism_triptych(
        selected["paths"].get("klein_candidate"),
        selected.get("mask_path"),
        selected["paths"].get("klein_harmonized_vivid") or selected["paths"].get("klein_harmonized"),
    )
    _render_detail_loupe(before_im, after_im, KLEIN_BUNDLE_LABELS.get(left_k, left_k), KLEIN_BUNDLE_LABELS.get(right_k, right_k), f"kb8_loupe_{sp}")

    if methods_s:
        with st.expander(f"📊 Bảng điểm đối chứng đủ 7 phiên bản ({sp.upper()} · {summ.get('num_gt_boxes', 0)} GT boxes)", expanded=True):
            rows = [
                {
                    "Phiên bản": KLEIN_TABLE_LABELS.get(k, k),
                    "TP": v["totals"]["TP"],
                    "FP": v["totals"]["FP"],
                    "FN": v["totals"]["FN"],
                    "Precision @0.4 (%)": v["precision_at_04"],
                    "mAP@50 (%)": v["mAP_50"],
                    "mAP@[50:95] (%)": v["mAP_50_95"],
                }
                for k, v in methods_s.items()
            ]
            st.dataframe(rows, hide_index=True, width="stretch")


def _render_tab_studio(root: Path) -> None:
    w2_pack = _load_w2_test_pack(str(root))
    has_klein_bundle = bool(harmonized_bundle_catalog(root, "test")[0] or harmonized_bundle_catalog(root, "val")[0])

    source_options: list[str] = []
    if w2_pack.get("available") and len(w2_pack["methods"]) >= 2:
        source_options.append("w2_test52")
    if has_klein_bundle:
        source_options.append("klein_bundle8")
    source_options.append("committed_galleries")

    source_labels = {
        "w2_test52": f"Bộ chuẩn Tuần 2 · TEST {len(w2_pack.get('images', []))} ảnh đa thời tiết (Đủ 7 phương pháp + Live TP/FP/FN)",
        "klein_bundle8": "Ablation 7 Phiên bản FLUX.2 Klein ★ (TEST 8 / VAL 8 · +2.92 pp mAP)",
        "committed_galleries": "Ảnh thật BDD100K & Ca cứu vật thể nhỏ tiêu biểu",
    }

    top_c1, top_c2 = st.columns([2.35, 1.15])
    chosen_source = top_c1.radio(
        "Nguồn dữ liệu trình diễn",
        source_options,
        format_func=source_labels.get,
        horizontal=True,
        key="showcase_source_mode",
    )

    if chosen_source == "klein_bundle8":
        _render_inline_klein_bundle8(root)
        return

    if chosen_source == "w2_test52":
        methods = w2_pack["methods"]
        method_keys = list(methods.keys())
        imgs = w2_pack["images"]
        overlay_mode = top_c2.selectbox(
            "Lớp hiển thị trên ảnh",
            ["clean", "qa_boxes", "gt_only"],
            format_func={
                "clean": "Ảnh thuần (So kết cấu & màu sắc)",
                "qa_boxes": "Chấm trực tiếp TP / FP / FN (YOLOv8m)",
                "gt_only": "Khung Ground Truth gốc (Kiểm chứng hình học)",
            }.get,
            key="w2_overlay_mode",
        )

        weathers = ["Tất cả"] + sorted({f"{im.get('source_dataset', 'sim').upper()} · {im.get('weather', 'clear')}" for im in imgs})
        fc1, fc2, fc3, fc4 = st.columns([1.15, 2.05, 1.35, 1.35])
        picked_w = fc1.selectbox("Lọc bối cảnh / thời tiết", weathers, key="w2_weather_filter")
        filtered_imgs = [
            im for im in imgs
            if picked_w == "Tất cả" or f"{im.get('source_dataset', 'sim').upper()} · {im.get('weather', 'clear')}" == picked_w
        ] or imgs

        selected_im = fc2.selectbox(
            f"Chọn khung hình ({len(filtered_imgs)} ảnh)",
            filtered_imgs,
            format_func=_format_frame_label,
            key="w2_selected_frame",
        )
        default_right = (
            method_keys.index("klein_vivid")
            if "klein_vivid" in method_keys
            else method_keys.index("soft_fda_isp")
            if "soft_fda_isp" in method_keys
            else len(method_keys) - 1
        )
        left_m = fc3.selectbox("Bên trái (Trước)", method_keys, index=0, format_func=lambda k: methods[k]["label"], key="w2_left_m")
        right_m = fc4.selectbox("Bên phải (Sau)", method_keys, index=default_right, format_func=lambda k: methods[k]["label"], key="w2_right_m")

        iid = int(selected_im["id"])
        gts = w2_pack["anns_by_img"].get(iid, [])
        active_cls = {a["category_id"] for g_list in w2_pack["anns_by_img"].values() for a in g_list}
        active_names = {cid: cname for cid, cname in w2_pack["cat_names"].items() if cid in active_cls}

        with Image.open(methods[left_m]["paths"][iid]) as im_l:
            img_left = im_l.convert("RGB")
        with Image.open(methods[right_m]["paths"][iid]) as im_r:
            img_right = im_r.convert("RGB")

        counts_left, counts_right = None, None
        if overlay_mode == "gt_only":
            img_left = overlay(img_left, gts, label="GT")
            img_right = overlay(img_right, gts, label="GT")
        elif overlay_mode == "qa_boxes":
            preds_l = methods[left_m]["preds"]
            preds_r = methods[right_m]["preds"]
            if preds_l is not None:
                img_left, counts_left = qa_panel(
                    img_left, gts, [p for p in preds_l if int(p["image_id"]) == iid], active_names
                )
            if preds_r is not None:
                img_right, counts_right = qa_panel(
                    img_right, gts, [p for p in preds_r if int(p["image_id"]) == iid], active_names
                )
            st.markdown(
                """
<div class="s2r-legend">
  <strong>Chú giải Pre-label (`YOLOv8m imgsz=1280 · conf ≥ 0.40 · IoU ≥ 0.50`):</strong>
  <span><i class="s2r-dot" style="background:#22c55e"></i><strong>TP (Xanh lá):</strong> Bắt đúng vật thể</span>
  <span><i class="s2r-dot" style="background:#ef4444"></i><strong>FP (Đỏ):</strong> Nhãn thừa / ảo giác</span>
  <span><i class="s2r-dot" style="background:#facc15"></i><strong>FN (Vàng):</strong> Vật thể GT bị bỏ sót</span>
</div>
""",
                unsafe_allow_html=True,
            )

        bar1, bar2, bar3 = st.columns([1.3, 2.35, 0.95])
        view_mode = bar1.radio("Chế độ đối chiếu", ["Kéo thanh trượt", "Đặt song song"], horizontal=True, key="w2_view_mode", label_visibility="collapsed")
        meta_txt = f"**{selected_im['width']}×{selected_im['height']} px** · `{selected_im.get('source_dataset', '').upper()}` (`{selected_im.get('weather', 'clear')}`) · **{len(gts)} GT**"
        if counts_left and counts_right:
            d_tp = counts_right["TP"] - counts_left["TP"]
            d_fp = counts_right["FP"] - counts_left["FP"]
            meta_txt += f" · **TP: `{counts_left['TP']} → {counts_right['TP']}` (`{d_tp:+d}`)** · **FP: `{counts_left['FP']} → {counts_right['FP']}` (`{d_fp:+d}`)**"
        k_meta = w2_pack.get("klein_meta_by_id", {}).get(iid)
        if k_meta and (right_m.startswith("klein") or left_m.startswith("klein")):
            sc = k_meta.get("score") or {}
            rb_pct = 100.0 * float(sc.get("rollback_fraction", 0.0))
            meta_txt += f" · **Klein Seed `{k_meta['seed']}`** *(sửa `{rb_pct:.1f}%` diện tích)*"
        bar2.markdown(meta_txt)
        bar3.download_button(
            "⬇ Tải ảnh Sau (.png)",
            _png_bytes(img_right),
            f"{Path(selected_im['file_name']).stem}_{right_m}.png",
            "image/png",
            width="stretch",
        )

        if view_mode == "Kéo thanh trượt":
            render_wipe_slider(img_left, img_right, methods[left_m]["label"], methods[right_m]["label"])
        else:
            sc1, sc2 = st.columns(2)
            _show_img(sc1, img_left, caption=methods[left_m]["label"])
            _show_img(sc2, img_right, caption=methods[right_m]["label"])

        if k_meta and (right_m.startswith("klein") or left_m.startswith("klein")):
            vivid_p = methods.get("klein_vivid", {}).get("paths", {}).get(iid)
            _render_klein_mechanism_triptych(
                Path(k_meta["cand_path"]) if k_meta.get("cand_path") else None,
                Path(k_meta["mask_path"]) if k_meta.get("mask_path") else None,
                vivid_p,
            )

        _render_detail_loupe(img_left, img_right, methods[left_m]["label"], methods[right_m]["label"], "w2_loupe")
        return

    # Curated BDD100K Real & QA Galleries
    g_col1, g_col2 = st.columns([1.35, 2.15])
    gallery_groups = {
        "luong2_real": ("Ảnh thật BDD100K — Kết quả Pre-label Luồng 2", sorted((root / "docs/qa_samples_luong2").glob("*.jpg"))),
        "fda_rescue": ("Ca cứu vật thể nhỏ tiêu biểu — FDA β=0.01 (3 cột TP/FP/FN)", sorted((root / "docs/qa_samples_fda").glob("*.jpg"))),
        "cn_tradeoff": ("Phân tích Realism–Faithfulness Trade-off — SD1.5 ControlNet", sorted((root / "docs/qa_samples").glob("*.jpg"))),
        "fda_vs_cn_40": ("Đối chiếu trực tiếp 40 ảnh FDA vs ControlNet (Kéo thanh trượt)", sorted((root / "outputs/fda_tv3_demo40_b001").glob("*.jpg"))),
    }
    avail_g = {k: v for k, v in gallery_groups.items() if v[1]}
    g_key = g_col1.selectbox("Chọn bộ minh chứng trực quan", list(avail_g.keys()), format_func=lambda k: avail_g[k][0], key="git_gallery_group")
    files = avail_g[g_key][1]
    picked_f = g_col2.selectbox("Chọn khung hình", files, format_func=lambda p: p.name, key=f"git_gallery_file_{g_key}")

    if g_key == "fda_vs_cn_40":
        cn_match = root / "outputs/local_tv3_demo40" / picked_f.name
        if cn_match.is_file():
            fda_im, cn_im = _load_rgb(picked_f), _load_rgb(cn_match)
            render_wipe_slider(cn_im, fda_im, "SD1.5 + ControlNet Canny (s=0.40)", "FDA · β=0.01 (Bảo toàn 100% pha/biên)")
            _render_detail_loupe(cn_im, fda_im, "SD1.5 + ControlNet", "FDA β=0.01", "d40_loupe")
            return
    _show_img(st, picked_f, caption=picked_f.name)


def _render_tab_luong2(root: Path) -> None:
    fda_l2 = read_json(root / "outputs/metrics/luong2_w2_balanced/fda001_gate_real_bdd100k.json", {})
    isp_l2 = read_json(root / "outputs/metrics/luong2_w2_balanced/soft_fda_isp_gate_real_bdd100k.json", {})

    st.markdown(
        """
<div class="s2r-card s2r-card-emerald" style="margin-bottom:0.8rem">
  <div class="s2r-card-title">★ KẾT QUẢ MŨI NHỌN TRÊN MIỀN ĐÍCH THỰC TẾ (LUỒNG 2 · REAL BDD100K VAL)</div>
  <div class="s2r-card-sub" style="font-size:0.9rem;color:#0f172a">
    Huấn luyện đối chứng <strong>YOLOv8n (25 epochs, seed 42)</strong> trên tập <strong>156 ảnh Sim cân bằng 6 lớp</strong>
    (<code>VKITTI2 + SHIFT</code>, 0 leakage) và đánh giá trực tiếp trên <strong>150 ảnh camera hành trình BDD100K thật
    (3,524 GT boxes, đủ 10/10 lớp)</strong>. Cả hai biến thể <strong>FDA + Consistency Gate</strong> đều vượt Sim gốc về cả
    <code>mAP@[50:95]</code>, <code>mAP@50</code> lẫn <code>Pre-label Retention Rate</code>.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("mAP@[50:95] trên BDD100K thật", "5.29%", "+0.46 pp (+9.5% vs Sim gốc)")
    k2.metric("mAP@50 trên BDD100K thật", "8.76%", "+0.75 pp (FDA + Gate)")
    k3.metric("Pre-label Retention @IoU≥0.5", "40.92%", "+15.28 pp (Soft-FDA ISP + Gate)")
    k4.metric("Giảm nhãn rác (FP @≥0.4)", "−1,522 FP", "2,755 → 1,233 FP (tổng 3,705 → 2,087 box)")

    if fda_l2 and isp_l2:
        raw_m = fda_l2["before"]
        fda_m = fda_l2["after"]
        isp_m = isp_l2["after"]
        raw_ret = raw_m["retention"]["iou_50"]
        fda_ret = fda_m["retention"]["iou_50"]
        isp_ret = isp_m["retention"]["iou_50"]

        table_rows = [
            {
                "Mô hình (YOLOv8n · 25 ep)": "1. Baseline — Train trên Sim gốc (156 ảnh)",
                "mAP@[50:95]": raw_m["mAP_50_95"],
                "ΔmAP (pp)": 0.00,
                "mAP@50": raw_m["mAP_50"],
                "AP_small": raw_m["AP_small"],
                "AP_med": raw_m["AP_medium"],
                "AP_large": raw_m["AP_large"],
                "Precision / Retention (%)": raw_ret["retention_rate_pct"],
                "Recall @0.4 (%)": raw_ret["recall_pct"],
                "TP giữ lại": raw_ret["retained_count"],
                "Nhãn rác (FP)": raw_ret["false_positive_above_conf"],
                "Tổng box (≥0.4)": raw_ret["total_prelabels_above_conf"],
            },
            {
                "Mô hình (YOLOv8n · 25 ep)": "2. Condition-Matched FDA (β=0.01) + Gate ★ (Cao nhất mAP)",
                "mAP@[50:95]": fda_m["mAP_50_95"],
                "ΔmAP (pp)": round(fda_m["mAP_50_95"] - raw_m["mAP_50_95"], 2),
                "mAP@50": fda_m["mAP_50"],
                "AP_small": fda_m["AP_small"],
                "AP_med": fda_m["AP_medium"],
                "AP_large": fda_m["AP_large"],
                "Precision / Retention (%)": fda_ret["retention_rate_pct"],
                "Recall @0.4 (%)": fda_ret["recall_pct"],
                "TP giữ lại": fda_ret["retained_count"],
                "Nhãn rác (FP)": fda_ret["false_positive_above_conf"],
                "Tổng box (≥0.4)": fda_ret["total_prelabels_above_conf"],
            },
            {
                "Mô hình (YOLOv8n · 25 ep)": "3. Soft-FDA + Dashcam ISP + Gate ★ (Cao nhất Retention)",
                "mAP@[50:95]": isp_m["mAP_50_95"],
                "ΔmAP (pp)": round(isp_m["mAP_50_95"] - raw_m["mAP_50_95"], 2),
                "mAP@50": isp_m["mAP_50"],
                "AP_small": isp_m["AP_small"],
                "AP_med": isp_m["AP_medium"],
                "AP_large": isp_m["AP_large"],
                "Precision / Retention (%)": isp_ret["retention_rate_pct"],
                "Recall @0.4 (%)": isp_ret["recall_pct"],
                "TP giữ lại": isp_ret["retained_count"],
                "Nhãn rác (FP)": isp_ret["false_positive_above_conf"],
                "Tổng box (≥0.4)": isp_ret["total_prelabels_above_conf"],
            },
        ]
        st.markdown("#### Bảng đối chứng định lượng Luồng 2 — 150 ảnh BDD100K thật (3,524 GT)")
        st.dataframe(table_rows, hide_index=True, width="stretch")
        st.caption(
            "Lưu ý giao thức (đồng bộ docs/11_final_report.md): FDA + Gate tăng mAP (+0.46 pp) và Soft-FDA ISP + Gate tăng Precision/Retention "
            "(+15.28 pp, giảm 1,522 FP), đi kèm trade-off giảm nhẹ Recall (26.96% → 24.55% / 24.23%) và AP_small (0.57% → 0.53% / 0.52%). "
            "Tập BDD100K Real Val (150 ảnh) cũng được dùng làm validation chọn checkpoint best.pt."
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("##### Cải thiện AP@[50:95] theo từng lớp giao thông thực (%)")
            cls_chart = []
            for cname in ("car", "bus", "truck", "bicycle", "motorcycle", "traffic light"):
                r_ap = raw_m["per_class_10_bdd100k"][cname]["AP50_95"]
                f_ap = fda_m["per_class_10_bdd100k"][cname]["AP50_95"]
                s_ap = isp_m["per_class_10_bdd100k"][cname]["AP50_95"]
                cls_chart.append({"cls": cname, "model": "1. Sim gốc", "ap": float(r_ap) if isinstance(r_ap, (int, float)) else 0.0})
                cls_chart.append({"cls": cname, "model": "2. FDA + Gate ★", "ap": float(f_ap) if isinstance(f_ap, (int, float)) else 0.0})
                cls_chart.append({"cls": cname, "model": "3. Soft-FDA ISP + Gate ★", "ap": float(s_ap) if isinstance(s_ap, (int, float)) else 0.0})
            st.vega_lite_chart(
                cls_chart,
                {
                    "height": 290,
                    "mark": {"type": "bar", "cornerRadiusEnd": 4},
                    "encoding": {
                        "x": {"field": "cls", "type": "nominal", "sort": None, "axis": {"labelAngle": 0, "title": None}},
                        "xOffset": {"field": "model", "type": "nominal"},
                        "y": {"field": "ap", "type": "quantitative", "axis": {"title": "AP@[50:95] (%)"}},
                        "color": {
                            "field": "model",
                            "type": "nominal",
                            "scale": {"range": ["#94a3b8", "#2563eb", "#059669"]},
                            "legend": {"orient": "top", "title": None},
                        },
                        "tooltip": [
                            {"field": "cls", "type": "nominal", "title": "Lớp BDD100K"},
                            {"field": "model", "type": "nominal", "title": "Mô hình"},
                            {"field": "ap", "type": "quantitative", "title": "AP@[50:95] (%)", "format": ".2f"},
                        ],
                    },
                },
                width="stretch",
            )

        with ch2:
            st.markdown("##### Tăng tỷ lệ giữ nhãn (Retention %) & cắt giảm nhãn rác trên CVAT")
            ret_chart = [
                {"method": "1. Sim gốc", "retention": float(raw_ret["retention_rate_pct"]), "fp": int(raw_ret["false_positive_above_conf"])},
                {"method": "2. FDA + Gate ★", "retention": float(fda_ret["retention_rate_pct"]), "fp": int(fda_ret["false_positive_above_conf"])},
                {"method": "3. Soft-FDA ISP + Gate ★", "retention": float(isp_ret["retention_rate_pct"]), "fp": int(isp_ret["false_positive_above_conf"])},
            ]
            st.vega_lite_chart(
                ret_chart,
                {
                    "height": 290,
                    "mark": {"type": "bar", "cornerRadiusEnd": 6, "size": 52},
                    "encoding": {
                        "x": {"field": "method", "type": "nominal", "sort": None, "axis": {"labelAngle": 0, "title": None}},
                        "y": {"field": "retention", "type": "quantitative", "scale": {"domain": [0, 48]}, "axis": {"title": "Retention @IoU≥0.5 (%)"}},
                        "color": {
                            "field": "method",
                            "type": "nominal",
                            "scale": {"range": ["#94a3b8", "#2563eb", "#059669"]},
                            "legend": None,
                        },
                        "tooltip": [
                            {"field": "method", "type": "nominal", "title": "Phương pháp"},
                            {"field": "retention", "type": "quantitative", "title": "Retention (%)", "format": ".2f"},
                            {"field": "fp", "type": "quantitative", "title": "Số nhãn rác (FP)"},
                        ],
                    },
                },
                width="stretch",
            )

    gallery = luong2_gallery(root)
    if gallery:
        st.markdown("#### Minh chứng trực quan trên ảnh camera hành trình BDD100K thật")
        for row_start in range(0, min(4, len(gallery)), 2):
            pair = gallery[row_start : row_start + 2]
            g_cols = st.columns(2)
            for idx, g_path in enumerate(pair):
                _show_img(g_cols[idx], g_path, caption=g_path.name)


def _render_tab_luong1_and_klein(root: Path) -> None:
    st.markdown("#### 1. Bảng xếp hạng Luồng 1 Đồng bộ 6 Phương pháp — W2 Balanced TEST (52 ảnh, 6 lớp, 1,222 GT)")

    fid_all6 = read_json(root / "outputs/metrics/w2_bal_test52_all6_clean_fid.json", {}).get("clean_fid", {})
    raw_gate_52 = read_json(root / "outputs/metrics/w2_bal_consistency_raw_test52.json", {}).get("label_preservation_rate_pct")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Top 1 mAP@[50:95] (Test-52)", "7.19%", "+0.12 pp · Condition-Matched FDA")
    k2.metric("Top 1 Clean-FID vs 150 Real", "204.50", "−6.01 vs Sim gốc · FLUX Klein Dashcam ★")
    k3.metric("Top 1 Gate Giữ Nhãn (Test-52)", "29.21%", "318/318 TP giữ đủ · FLUX Klein ★")
    k4.metric("Top 1 Retention @0.5 (Test-52)", "87.39%", "+0.27 pp · Soft-FDA + Dashcam ISP")

    l1_specs = [
        ("Condition-Matched FDA (β=0.01) ★", "w2_bal_fda001_test.json", "w2_bal_consistency_fda001_test52.json", "FDA_001"),
        ("Soft-FDA + Dashcam ISP (0 GPU) ★", "w2_bal_soft_fda_isp_test.json", "w2_bal_consistency_soft_fda_isp_test52.json", "Soft_FDA_ISP"),
        ("Hybrid FDA → SD1.5 ControlNet + Protect", "w2_bal_hybrid_cn_test.json", "w2_bal_consistency_hybrid_cn_test52.json", "Hybrid_ControlNet"),
        ("FLUX.2 Klein Harmonized · màu dashcam ★", "w2_bal_klein_dashcam_test.json", "w2_bal_consistency_klein_dashcam_test52.json", "Klein_Dashcam"),
        ("FLUX.2 Klein Harmonized ★ (màu Klein)", "w2_bal_klein_vivid_test.json", "w2_bal_consistency_klein_vivid_test52.json", "Klein_Vivid_Star"),
    ]

    l1_rows: list[dict[str, Any]] = []
    raw_fid = fid_all6.get("Sim_Raw")
    raw_added = False
    for label, eval_fname, gate52_fname, fid_key in l1_specs:
        doc = read_json(root / "outputs/metrics" / eval_fname, None)
        if not doc:
            continue
        if not raw_added:
            b = doc["before"]
            b_ret = b["retention"]["iou_50"]
            l1_rows.append({
                "Phương pháp": "Sim gốc (Baseline VKITTI2 + SHIFT)",
                "mAP@[50:95]": b["mAP_50_95"],
                "ΔmAP (pp)": 0.00,
                "mAP@50": b["mAP_50"],
                "AP_medium": b["AP_medium"],
                "AP_large": b["AP_large"],
                "Retention @0.5 (%)": b_ret["retention_rate_pct"],
                "Recall @0.5 (%)": b_ret["recall_pct"],
                "TP @0.5": b_ret["retained_count"],
                "Gate giữ nhãn Test-52 (%)": raw_gate_52,
                "Clean-FID ↓ (vs 150 Real)": raw_fid,
            })
            raw_added = True
        a = doc["after"]
        a_ret = a["retention"]["iou_50"]
        gate52 = read_json(root / "outputs/metrics" / gate52_fname, {}).get("label_preservation_rate_pct")
        l1_rows.append({
            "Phương pháp": label,
            "mAP@[50:95]": a["mAP_50_95"],
            "ΔmAP (pp)": round(a["mAP_50_95"] - doc["before"]["mAP_50_95"], 2),
            "mAP@50": a["mAP_50"],
            "AP_medium": a["AP_medium"],
            "AP_large": a["AP_large"],
            "Retention @0.5 (%)": a_ret["retention_rate_pct"],
            "Recall @0.5 (%)": a_ret["recall_pct"],
            "TP @0.5": a_ret["retained_count"],
            "Gate giữ nhãn Test-52 (%)": gate52,
            "Clean-FID ↓ (vs 150 Real)": fid_all6.get(fid_key),
        })

    if l1_rows:
        st.dataframe(l1_rows, hide_index=True, width="stretch")
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("##### Độ chân thực phân bố ảnh: Clean-FID ↓ (Thấp hơn = Giống BDD100K thật hơn)")
            fid_chart = [
                {
                    "method": r["Phương pháp"],
                    "fid": float(r["Clean-FID ↓ (vs 150 Real)"]),
                    "gate": float(r["Gate giữ nhãn Test-52 (%)"] or 0.0),
                }
                for r in l1_rows
                if r.get("Clean-FID ↓ (vs 150 Real)") is not None
            ]
            st.vega_lite_chart(
                fid_chart,
                {
                    "height": 260,
                    "mark": {"type": "bar", "cornerRadiusEnd": 5},
                    "encoding": {
                        "y": {"field": "method", "type": "nominal", "sort": "x", "axis": {"title": None, "labelLimit": 260}},
                        "x": {"field": "fid", "type": "quantitative", "scale": {"domain": [180, 275]}, "axis": {"title": "Clean-FID ↓ (vs 150 ảnh BDD100K thật)"}},
                        "color": {
                            "condition": {"test": "datum.fid < 210", "value": "#059669"},
                            "value": "#3b82f6",
                        },
                        "tooltip": [
                            {"field": "method", "type": "nominal", "title": "Phương pháp"},
                            {"field": "fid", "type": "quantitative", "title": "Clean-FID ↓", "format": ".2f"},
                            {"field": "gate", "type": "quantitative", "title": "Gate giữ nhãn (%)", "format": ".2f"},
                        ],
                    },
                },
                width="stretch",
            )
        with p2:
            st.markdown("##### Bảo toàn nhãn gốc sau dịch ảnh: Gate giữ nhãn Test-52 (%) ↑")
            gate_chart = [
                {
                    "method": r["Phương pháp"],
                    "gate": float(r["Gate giữ nhãn Test-52 (%)"]),
                    "map": float(r["mAP@[50:95]"]),
                    "tp": int(r["TP @0.5"]),
                }
                for r in l1_rows
                if r.get("Gate giữ nhãn Test-52 (%)") is not None
            ]
            st.vega_lite_chart(
                gate_chart,
                {
                    "height": 260,
                    "mark": {"type": "bar", "cornerRadiusEnd": 5},
                    "encoding": {
                        "y": {"field": "method", "type": "nominal", "sort": "-x", "axis": {"title": None, "labelLimit": 260}},
                        "x": {"field": "gate", "type": "quantitative", "scale": {"domain": [0, 35]}, "axis": {"title": "Gate giữ nhãn Test-52 (%) ↑"}},
                        "color": {"value": "#2563eb"},
                        "tooltip": [
                            {"field": "method", "type": "nominal", "title": "Phương pháp"},
                            {"field": "gate", "type": "quantitative", "title": "Gate giữ nhãn (%)", "format": ".2f"},
                            {"field": "map", "type": "quantitative", "title": "mAP@[50:95] (%)", "format": ".2f"},
                            {"field": "tp", "type": "quantitative", "title": "Số TP @0.5"},
                        ],
                    },
                },
                width="stretch",
            )

    st.markdown("---")
    c_left, c_right = st.columns([1.35, 1.0])
    with c_left:
        st.markdown("#### 2. Ablation 7 Phiên bản FLUX.2-klein-4B trên TEST 8 / VAL 8 (Lead 2)")
        klein_rows = [
            {"Phiên bản": "SIM gốc (Baseline)", "TEST TP/FP": "48 / 6", "TEST mAP@50": 65.91, "TEST mAP@[50:95]": 51.22, "ΔmAP TEST": 0.00, "VAL mAP@[50:95]": 53.58},
            {"Phiên bản": "Klein thô (Chưa bảo vệ)", "TEST TP/FP": "46 / 8", "TEST mAP@50": 65.52, "TEST mAP@[50:95]": 50.86, "ΔmAP TEST": -0.36, "VAL mAP@[50:95]": 48.04},
            {"Phiên bản": "Guard cũ (Chỉ trộn trời/cây)", "TEST TP/FP": "48 / 6", "TEST mAP@50": 65.70, "TEST mAP@[50:95]": 51.07, "ΔmAP TEST": -0.15, "VAL mAP@[50:95]": 53.26},
            {"Phiên bản": "Harmonized · màu dashcam (CIE Lab)", "TEST TP/FP": "49 / 5", "TEST mAP@50": 65.78, "TEST mAP@[50:95]": 53.77, "ΔmAP TEST": +2.55, "VAL mAP@[50:95]": 52.32},
            {"Phiên bản": "Klein Harmonized ★ (màu Klein + Seed Policy)", "TEST TP/FP": "50 / 6", "TEST mAP@50": 66.41, "TEST mAP@[50:95]": 54.14, "ΔmAP TEST": +2.92, "VAL mAP@[50:95]": 52.69},
        ]
        st.dataframe(klein_rows, hide_index=True, width="stretch")

    with c_right:
        st.markdown("#### 3. Giải quyết trọn vẹn *Realism–Faithfulness Trade-off*")
        st.markdown(
            """
<div class="s2r-card s2r-card-accent">
  <div class="s2r-card-title">TỔNG KẾT ĐỐI SÁNH 3 HỌ MÔ HÌNH</div>
  <div class="s2r-card-sub" style="font-size:0.86rem;color:#0f172a">
    • <strong>GAN / ControlNet truyền thống:</strong> Làm hỏng biên vật thể (<code>Hybrid SD1.5 ControlNet</code> tụt <code>−2.35 pp</code> mAP, Gate còn <code>22.91%</code>, FID xấu lên <code>246.98</code>).<br><br>
    • <strong>FDA & Soft-FDA ISP (0 GPU):</strong> Bảo toàn 100% pha hình học, chạy CPU tức thời; tăng <code>+0.12 pp</code> mAP ở Luồng 1 và <strong>tăng <code>+0.46 pp</code> mAP, <code>+15.28 pp</code> Retention trên 150 ảnh BDD100K thật</strong>.<br><br>
    • <strong>FLUX.2 Klein Harmonized ★ & Dashcam:</strong> Phương pháp <strong>duy nhất kéo <code>Clean-FID</code> thấp hơn cả Sim gốc (<code>204.50 / 205.96</code> vs <code>210.51</code>)</strong> trong khi vẫn giữ trọn <strong><code>318/318</code> TP</strong>, đẩy <code>AP_large</code> lên <code>61.17% (+0.51)</code> và đạt Gate giữ nhãn cao nhất (<code>29.21%</code>).
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    qa_w2 = tv5_qa_summary(root)
    if qa_w2:
        with st.expander("🔎 Thống kê chuyên sâu 242 Vật thể Nhỏ (< 32×32 px) & Bảng kiểm định CVAT (TV5)"):
            qa_rows = [
                {
                    "Phương pháp": m,
                    "TP": s["tp"],
                    "FP": s["fp"],
                    "FN": s["fn"],
                    "FN vật thể nhỏ (<32²)": s["fn_small"],
                    "FP vật thể nhỏ": s["fp_small"],
                    "Auto Retention (%)": s["auto_retention_pct"],
                }
                for m, s in qa_w2.get("methods", {}).items()
            ]
            st.dataframe(qa_rows, hide_index=True, width="stretch")


def _render_tab_architecture(root: Path) -> None:
    w2 = week2_summary(root)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
<div class="s2r-card s2r-card-accent">
  <div class="s2r-card-title">1. THIẾT KẾ DỮ LIỆU CHỐNG RÒ RỈ (0 LEAKAGE)</div>
  <div class="s2r-card-value">260 Sim + 390 Real</div>
  <div class="s2r-card-sub">
    • <strong>Bộ lõi sạch 6 lớp:</strong> <code>180 VKITTI2</code> (6 thời tiết) + <code>80 SHIFT</code> chia nghiêm ngặt theo <code>Scene / Video ID</code> (<code>156 train / 52 val / 52 test</code>), loại bỏ nguồn nhãn khuyết khỏi mAP chính.<br>
    • <strong>Miền thực BDD100K:</strong> <code>240</code> ảnh Style Ref tách biệt 100% Video ID & SHA-256 với <code>150</code> ảnh <code>BDD100K Real Val</code> (<code>3,524</code> GT đủ 10/10 lớp).
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
<div class="s2r-card s2r-card-emerald">
  <div class="s2r-card-title">2. BẢO VỆ HÌNH HỌC & CHỌN SEED 0-GT</div>
  <div class="s2r-card-value">SegFormer + Edge Gate</div>
  <div class="s2r-card-sub">
    • <strong>Klein-First Selective Rollback:</strong> Giữ nguyên pixel màu Klein ngoài vùng sửa, chỉ rollback vật thể ảo giác & khôi phục xe bị xóa bằng 4-level Laplacian Pyramid.<br>
    • <strong>Seed Policy không cần GT:</strong> Thử <code>31337 → 2024 → 7</code>, tự chấm bằng <code>YOLOv8m + SegFormer</code>.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
<div class="s2r-card s2r-card-amber">
  <div class="s2r-card-title">3. KHÓA MÃ BĂM SHA-256 & TÁI LẬP 100%</div>
  <div class="s2r-card-value">78 / 78 Pytest Pass</div>
  <div class="s2r-card-sub">
    • <strong>Pre-labeler cố định:</strong> <code>yolov8m.pt</code> khóa cứng SHA-256 (<code>5d4a90cd...e4fe5</code>) ở mọi phép đo Trước/Sau.<br>
    • <strong>Model sinh & bảo vệ:</strong> Khóa commit & SHA-256 cho toàn bộ 15 file của <code>FLUX.2-klein-4B-nf4</code> và <code>SegFormer-B0</code>.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("#### Sơ đồ Kiến trúc Đánh giá Kép (Luồng 1 & Luồng 2)")
    st.code(
        "  [VKITTI2 + SHIFT (GT Hoàn hảo)]          [BDD100K Style Ref (240 ảnh, 0 leakage)]\n"
        "                 │                                           │\n"
        "                 ▼                                           ▼\n"
        "        ┌─────────────────────────────────────────────────────────────┐\n"
        "        │   Condition-Matched FDA / Soft-FDA ISP / Klein Harmonized ★  │\n"
        "        │    (Bảo toàn pha Fourier / SegFormer + Edge Gate Rollback)  │\n"
        "        └────────────────────────┬────────────────────────────────────┘\n"
        "                                 │\n"
        "           ┌─────────────────────┴─────────────────────┐\n"
        "           ▼                                           ▼\n"
        "  [LUỒNG 1: Zero-Shot Pre-labeler]            [LUỒNG 2: Downstream Sim2Real]\n"
        "  YOLOv8m khóa SHA-256 (imgsz=1280, Test-52)  Lọc nhãn bằng Consistency Gate (IoU≥0.5)\n"
        "  • FDA: +0.12 pp mAP (7.19%)                 → Train YOLOv8n (156 ảnh cân bằng 6 lớp)\n"
        "  • Klein ★: Clean-FID 204.50 (−6.01 vs Sim), → Chấm trên 150 ảnh BDD100K THẬT (10 lớp)\n"
        "    Gate 29.21% (Top 1), 318/318 TP, +2.92 pp • +0.46 pp mAP · +15.28 pp Retention · −1,522 FP",
        language="text",
    )

    if w2:
        with st.expander("📋 Xem biên bản kiểm toán dữ liệu & mã băm tự động (`week2_consolidated_summary.json`)"):
            st.json({
                "generated_at_utc": w2.get("generated_at_utc"),
                "locked_detector_sha256": w2.get("locked_detector_sha256"),
                "lead2_bundle_sha256_verified": w2.get("lead2_bundle_integrity", {}).get("all_verified"),
                "tv3_week2_audit": w2.get("tv3_week2_audit", {}).get("condition_pairs"),
            })


def render_mentor_showcase(root: Path, local_comparison_fn=None) -> None:
    """Main entry point for the redesigned Mentor Showcase Studio."""
    with st.sidebar:
        st.markdown(
            """
<div class="s2r-side-brand">
  <div class="title">◈ Sim2Real Studio</div>
  <div class="sub">A-017 · MENTOR DEMO EDITION</div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.caption("**Đội AI Phượng Hoàng** · Chuẩn 10 lớp `BDD100K`")
        st.markdown(
            "- **Luồng 2 (`150` ảnh thật):** `+0.46 pp` mAP, `+15.28 pp` Retention\n"
            "- **FLUX Klein ★ (`Test-52`):** Clean-FID `204.50` (`−6.01`), Gate `29.21%` (Top 1)\n"
            "- **FLUX Klein ★ (`TEST 8`):** `54.14%` mAP (`+2.92 pp`)\n"
            "- **FDA / Soft-FDA (`0` GPU):** `+0.12 pp` mAP, `−1,522` FP"
        )
        if st.button("↻ Làm mới bộ nhớ đệm", width="stretch", key="showcase_refresh_btn"):
            st.cache_data.clear()
            st.rerun()
        if st.button("◫ Chế độ trình chiếu gọn (3 trang)", width="stretch", key="open_compact_showcase_btn"):
            st.query_params["view"] = "compact"
            st.rerun()
        st.link_button(
            "📄 Báo cáo cuối kỳ (11_final_report.md)",
            "https://github.com/AI20K-Build-Phase-Cohort-5/A-017/blob/main/N3-10B-sim2real-style-transfer/docs/11_final_report.md",
            width="stretch",
        )

    _render_hero_banner()

    tabs = st.tabs([
        "✦ Studio Đối Chiếu Trực Quan",
        "★ Luồng 2 · Ảnh Thật BDD100K",
        "◫ Bảng Xếp Hạng Luồng 1 & FLUX Klein ★",
        "⚙ Kiến Trúc & Toàn Vẹn Thực Nghiệm",
    ])
    with tabs[0]:
        _render_tab_studio(root)
    with tabs[1]:
        _render_tab_luong2(root)
    with tabs[2]:
        _render_tab_luong1_and_klein(root)
    with tabs[3]:
        _render_tab_architecture(root)

    st.divider()
    st.caption(
        "A-017 · Đội AI Phượng Hoàng · Hệ thống Thu hẹp Khoảng cách Miền Sim2Real & Đánh giá Chất lượng Pre-label (100% Offline-Ready)."
    )

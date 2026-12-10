"""Exercise the actual Streamlit script, including a clone with no local images."""

import json
from pathlib import Path

import pytest
from PIL import Image

from app import demo_data

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

SCRIPT = Path(__file__).resolve().parents[1] / "app/demo.py"


@pytest.fixture
def demo_root(tmp_path, monkeypatch):
    (tmp_path / "app").mkdir()
    (tmp_path / "app/style.html").write_text("<style></style>")
    monkeypatch.setattr(demo_data, "ROOT", tmp_path)
    streamlit.cache_data.clear()
    yield tmp_path
    streamlit.cache_data.clear()


def test_clone_without_images_shows_setup_and_keeps_navigation(demo_root):
    app = AppTest.from_file(str(SCRIPT), default_timeout=20).run()
    assert not app.exception
    assert len(app.tabs) == 5
    assert any("manifest" in note.value for note in app.info)
    app.sidebar.selectbox[0].select("lora").run()
    assert not app.exception


def test_paired_images_and_display_controls(demo_root):
    split_dir = demo_root / "data/splits"
    split_dir.mkdir(parents=True)
    record = {
        "id": 1,
        "file_name": "images/frame.jpg",
        "split": "val",
        "width": 32,
        "height": 16,
        "scene": "Scene18",
    }
    (split_dir / "manifest.json").write_text(json.dumps({"images": [record]}))
    paths = [
        "local_tv3_demo40/frame.jpg",
        "lead2_hybrid_fda_s020/input_fda_trainval/frame.jpg",
        "lead2_hybrid_geometry_diagnostics/ablation_pad/off/frame.png",
        "lead2_background_hybrid/images/frame.png",
    ]
    for relative in paths:
        target = demo_root / "outputs" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 16)).save(target)
    app = AppTest.from_file(str(SCRIPT), default_timeout=20).run()
    assert not app.exception
    assert app.metric[0].value == "1 / 1"
    mode = next(r for r in app.radio if r.label == "Cách xem")
    mode.set_value("Song song").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("train").run()
    assert not app.exception
    assert app.metric[0].value == "0 / 0"

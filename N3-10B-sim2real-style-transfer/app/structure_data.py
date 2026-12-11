"""Verified saved structure-preserving variants and local colour-only uploads."""
import hashlib
import io
import json
import subprocess
import time
import uuid
import threading
from pathlib import Path

from PIL import Image, ImageOps
from app.runtime import resolve_source, inference_python

_KLEIN_SLOT = threading.Lock()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def structure_test_catalog(root):
    folder = root / "outputs/structure_math_test"
    protocol_path, lock_path = folder / "protocol.json", folder / "test_lock.json"
    if not protocol_path.is_file() or not lock_path.is_file():
        return []
    protocol, lock = read(protocol_path), read(lock_path)
    frozen_path = root / "outputs/klein_realism_pilot/test_frozen/run/protocol.json"
    if (protocol.get("split") != "test" or protocol.get("training") is not False
            or protocol.get("test_lock_sha256") != sha(lock_path)
            or not frozen_path.is_file() or sha(frozen_path) != lock.get("source_protocol_sha256")
            or len(protocol.get("runs", [])) != lock.get("expected_count")):
        return []
    frozen = read(frozen_path)
    sources = {row["id"]: row for row in frozen.get("sources", [])}
    ai = {row["image_id"]: row for row in frozen.get("runs", [])}
    rows = protocol.get("runs", [])
    if {row["image_id"] for row in rows} != set(sources):
        return []
    records = []
    for row in rows:
        source = sources[row["image_id"]]
        if source.get("split") != "test":
            return []
        stem = Path(source["file_name"]).stem
        paths = {"original": resolve_source(root, source),
                 "guided": frozen_path.parent / f"{stem}.png",
                 "colour_only": folder / "colour_only" / f"{stem}.png"}
        hashes = {"original": source["sha256"], "guided": ai[row["image_id"]]["output_sha256"],
                  "colour_only": row["output_sha256"]}
        if any(not path.resolve().is_relative_to(root.resolve()) or not path.is_file()
               or sha(path) != hashes[key] for key, path in paths.items()):
            return []
        records.append({"id": row["image_id"], "name": Path(source["file_name"]).name, "paths": paths})
    return records


def structure_catalog(root, split="val"):
    if split == "test":
        return structure_test_catalog(root)
    if split != "val":
        raise ValueError("Structure demo split must be val or test")
    folder = root / "outputs/structure_math_pilot"
    if not (folder / "protocol.json").is_file():
        return []
    protocol = read(folder / "protocol.json")
    guide_file = root / "outputs/klein_structure_pilot/guided/protocol.json"
    if (protocol.get("split") != "val" or protocol.get("training") is not False
            or not guide_file.is_file() or sha(guide_file) != protocol.get("reference_protocol_sha256")):
        return []
    guide = read(guide_file)
    sources = {row["id"]: row for row in guide.get("sources", [])}
    records = []
    for row in protocol.get("runs", []):
        source = sources.get(row["image_id"])
        if not source or source.get("split") != "val":
            continue
        original = resolve_source(root, source)
        stem = Path(source["file_name"]).stem
        paths = {"original": original, "guided": guide_file.parent / f"{stem}.png",
                 **{key: folder / key / f"{stem}.png" for key in ("colour_only", "hybrid")}}
        hashes = {"original": row["source_sha256"], "guided": row["reference_sha256"], **row["outputs_sha256"]}
        if any(not path.resolve().is_relative_to(root.resolve()) or not path.is_file()
               or sha(path) != hashes.get(key) for key, path in paths.items()):
            continue
        records.append({"id": row["image_id"], "name": Path(source["file_name"]).name, "paths": paths})
    return records


def harmonized_bundle_catalog(root: Path, split: str = "val"):
    """Load the full 8-frame VAL or TEST harmonized benchmark bundle if generated locally."""
    if split not in {"val", "test"}:
        raise ValueError("Bundle split must be 'val' or 'test'")
    folder = root / f"outputs/demo_uploads/{split}8_harmonized"
    summary_path = folder / f"assessment_{split}8.json"
    if not summary_path.is_file():
        return [], None
    summary = read(summary_path)
    records = []
    for item in sorted(folder.iterdir()):
        if not item.is_dir() or not item.name.isdigit():
            continue
        orig = item / "original.png"
        harm = item / "klein_harmonized.png"
        if not (orig.is_file() and harm.is_file()):
            continue
        paths = {"original": orig}
        for key, fname in (
            ("klein_candidate", "klein_candidate.png"),
            ("klein_guarded", "klein_guarded.png"),
            ("soft_fda_isp", "soft_fda_isp.png"),
            ("klein_harmonized_prev", "klein_harmonized_prev.png"),
            ("klein_harmonized", "klein_harmonized.png"),
            ("klein_harmonized_vivid", "klein_harmonized_vivid.png"),  # last = default "Sau" (★)
        ):
            candidate_file = item / fname
            if candidate_file.is_file():
                paths[key] = candidate_file
        mask_file = item / "ai_blend_mask_harmonized.png"
        records.append({
            "id": int(item.name),
            "name": f"{split}_{item.name}.png",
            "paths": paths,
            "mask_path": mask_file if mask_file.is_file() else None,
        })
    return records, summary


def val8_harmonized_catalog(root: Path):
    return harmonized_bundle_catalog(root, "val")


def run_upload(root: Path, payload: bytes, method="klein_harmonized"):
    started = time.perf_counter()
    if method not in {"colour_only", "klein", "klein_guarded", "klein_harmonized"}:
        raise ValueError("Phương pháp xử lý không hợp lệ.")
    uses_klein = method in {"klein", "klein_guarded", "klein_harmonized"}
    if len(payload) > 15 * 1024 * 1024:
        raise ValueError("Ảnh tối đa 15 MB.")
    with Image.open(io.BytesIO(payload)) as opened:
        if opened.width * opened.height > 2_000_000 or min(opened.size) < 32:
            raise ValueError("Dùng ảnh từ 32 px mỗi chiều, tối đa 2 triệu pixel.")
        original = ImageOps.exif_transpose(opened).convert("RGB")
    if uses_klein and ((original.width + 31) // 32 * 32) * ((original.height + 31) // 32 * 32) > 1024 * 1024:
        raise ValueError("Klein hỗ trợ ảnh tối đa khoảng 1 triệu pixel sau padding. Hãy giảm kích thước ảnh rồi thử lại.")
    folder = root / "outputs/demo_uploads" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    original.save(folder / "original.png")
    interpreter = inference_python(root)
    acquired = uses_klein and _KLEIN_SLOT.acquire(blocking=False)
    if uses_klein and not acquired:
        raise ValueError("Klein đang xử lý ảnh khác. Vui lòng thử lại khi ảnh đó hoàn tất.")
    try:
        command = [str(interpreter), "-m", f"src.style_transfer.upload_{'klein' if uses_klein else 'colour'}"]
        if method == "klein_guarded":
            command.append("--protect-objects")
        elif method == "klein_harmonized":
            command.extend(["--protect-mode", "harmonized"])
        command.extend(["--folder", str(folder)])
        result = subprocess.run(command, cwd=root, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=900 if uses_klein else 180,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Xử lý quá thời gian chờ. Vui lòng thử lại.") from error
    finally:
        if acquired:
            _KLEIN_SLOT.release()
    if result.returncode:
        (folder / "error.log").write_text(result.stderr, encoding="utf-8")
        raise RuntimeError("Chưa xử lý được ảnh. Chi tiết lỗi đã lưu tại thư mục kết quả local.")
    output = folder / f"{method}.png"
    if not output.is_file():
        raise RuntimeError("Bộ xử lý chưa tạo ảnh kết quả.")
    metadata = read(folder / "metadata.json")
    if metadata.get("method") != method or metadata.get("training") is not False:
        raise RuntimeError("Thông tin kết quả không khớp phương pháp đã chọn.")
    if uses_klein and (metadata.get("output_sha256") != sha(output)
                               or metadata.get("source_sha256") != sha(folder / "original.png")):
        raise RuntimeError("Mã băm ảnh kết quả không khớp.")
    paths = {"original": folder / "original.png"}
    if method in {"klein_guarded", "klein_harmonized"}:
        mask_name = "ai_blend_mask_harmonized.png" if method == "klein_harmonized" else "ai_blend_mask.png"
        for filename, key in (("klein_candidate.png", "candidate_sha256"), (mask_name, "blend_mask_sha256")):
            path = folder / filename
            if not path.is_file() or metadata.get(key) != sha(path):
                raise RuntimeError("Ảnh trung gian hoặc mask không khớp mã băm.")
        paths["klein_candidate"] = folder / "klein_candidate.png"
    paths[method] = output
    vivid = folder / "klein_harmonized_vivid.png"
    if method == "klein_harmonized" and vivid.is_file() and metadata.get("vivid_sha256") == sha(vivid):
        paths["klein_harmonized_vivid"] = vivid  # last = default "Sau" (★ Klein colour)
    metadata["seconds_total"] = round(time.perf_counter() - started, 2)
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"paths": paths,
            "metadata": metadata}

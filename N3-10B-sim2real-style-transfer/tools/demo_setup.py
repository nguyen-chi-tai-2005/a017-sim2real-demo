"""Prepare portable demo assets and pinned pretrained models. No training."""
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ASSET_ROOTS = (
    "outputs/klein_realism_pilot", "outputs/klein_structure_pilot",
    "outputs/structure_math_pilot", "outputs/structure_math_test",
    "outputs/pretrained_realism_val_pilot/realistic_vision_preserve",
    "outputs/demo_assets/sources",
    "outputs/demo_uploads/test8_harmonized", "outputs/demo_uploads/val8_harmonized",
    # Week 2 balanced TEST 52 (Klein ★ / dashcam / raw candidate + Sim source frames).
    "data/stylized/w2_balanced_klein_harmonized", "data/stylized/w2_balanced_klein_harmonized_dashcam",
    "data/processed/sim_week2_merged/images",
)
W2_WORK_FILES = ("klein_candidate.png", "ai_blend_mask_harmonized.png", "metadata.json")
# Files of a TEST 8 / VAL 8 Klein Harmonized bundle that the Studio page reads. Seed candidates
# (seeds/), seed-42 backups (_seed42/, _pre_smooth/) and comparison JPEGs stay on the source machine.
BUNDLE_FILES = (
    "original.png", "klein_candidate.png", "klein_guarded.png", "soft_fda_isp.png",
    "klein_harmonized_prev.png", "klein_harmonized.png", "klein_harmonized_vivid.png",
    "ai_blend_mask.png", "ai_blend_mask_harmonized.png", "metadata.json", "metadata_harmonized.json",
)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def safe_target(root, name):
    pure = PurePosixPath(name)
    if ("\\" in name or ":" in name or pure.is_absolute() or ".." in pure.parts
            or not any(name.startswith(prefix + "/") for prefix in ASSET_ROOTS)):
        raise ValueError(f"Invalid demo asset path: {name}")
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("Asset resolves outside destination")
    return target


def collect_assets(root):
    """Return {served relative path: local file} for every demo asset (zip export and git share this list)."""
    from app.runtime import resolve_source
    files = {}
    # Only runtime evidence, never download scripts, upload history or models.
    for prefix in ASSET_ROOTS[:4]:
        folder = root / prefix
        for path in folder.rglob("*"):
            if (path.is_file() and path.suffix in {".json", ".png"}
                    and not any(part in {"frames", "__pycache__", "yolo_settings", "baseline_guarded"}
                                for part in path.relative_to(folder).parts)):
                files[path.relative_to(root).as_posix()] = path
    for prefix in ASSET_ROOTS[6:8]:
        folder = root / prefix
        if not folder.is_dir():
            continue
        for path in folder.glob("*.json"):
            files[path.relative_to(root).as_posix()] = path
        for item in sorted(p for p in folder.iterdir() if p.is_dir() and p.name.isdigit()):
            for name in BUNDLE_FILES:
                if (item / name).is_file():
                    files[(item / name).relative_to(root).as_posix()] = item / name
    vivid_dir, dashcam_dir, sim_images = (root / prefix for prefix in ASSET_ROOTS[8:11])
    if (vivid_dir / "output_manifest.json").is_file():
        for folder in (vivid_dir, dashcam_dir):
            for name in ("output_manifest.json", "run_summary.json"):
                if (folder / name).is_file():
                    files[(folder / name).relative_to(root).as_posix()] = folder / name
        for row in json.loads((vivid_dir / "output_manifest.json").read_text(encoding="utf-8")):
            work = vivid_dir / "_klein_work" / f"id_{row['image_id']}"
            source = sim_images.parent / row["source_file"]
            for path in (vivid_dir / row["file_name"], dashcam_dir / row["file_name"], source,
                         *(work / name for name in W2_WORK_FILES)):
                if path.is_file() and path.resolve().is_relative_to(root.resolve()):
                    files[path.relative_to(root).as_posix()] = path
    previous = root / ASSET_ROOTS[4]
    for path in previous.glob("*"):
        if path.suffix in {".jpg", ".json"}:
            files[path.relative_to(root).as_posix()] = path
    source_protocols = ("outputs/klein_realism_pilot/edit_02/protocol.json",
                        "outputs/klein_realism_pilot/test_frozen/run/protocol.json")
    for name in source_protocols:
        protocol = json.loads((root / name).read_text(encoding="utf-8"))
        for source in protocol["sources"]:
            path = resolve_source(root, source)
            if sha(path) != source["sha256"]:
                raise ValueError("Source checksum mismatch before export")
            files[f"outputs/demo_assets/sources/{path.name}"] = path
    return files


def list_assets(root, materialize):
    """Print the demo asset list; with materialize, copy files that live elsewhere to their served path."""
    import shutil
    for name, path in sorted(collect_assets(root).items()):
        target = safe_target(root, name)
        if materialize and target != path.resolve():
            if target.exists() and sha(target) != sha(path):
                raise ValueError(f"Refusing to overwrite different local evidence: {name}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        print(name)


def export_assets(root, archive):
    files = collect_assets(root)
    manifest = {"schema": 1, "description": "Saved TEST/VAL demo evidence; no models or user uploads",
                "files": {name: {"sha256": sha(path), "bytes": path.stat().st_size}
                          for name, path in sorted(files.items())}}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("demo_manifest.json", json.dumps(manifest, indent=2))
        for name, path in sorted(files.items()):
            bundle.write(path, name)
    digest = sha(archive)
    archive.with_suffix(archive.suffix + ".sha256").write_text(digest + "\n", encoding="ascii")
    print(f"Exported {len(files)} files; {archive.stat().st_size / 2**20:.1f} MiB: {archive}")
    print(f"SHA256 {digest}")


def import_assets(root, archive, expected):
    if sha(archive) != expected.lower():
        raise ValueError("Bundle SHA256 mismatch")
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if len(entries) > 1000 or len({entry.filename for entry in entries}) != len(entries):
            raise ValueError("Too many or duplicate ZIP entries")
        manifest_info = bundle.getinfo("demo_manifest.json")
        if manifest_info.file_size > 2_000_000:
            raise ValueError("Manifest too large")
        manifest = json.loads(bundle.read(manifest_info))
        if manifest.get("schema") != 1:
            raise ValueError("Unsupported demo bundle schema")
        files = manifest["files"]
        if set(bundle.namelist()) != set(files) | {"demo_manifest.json"}:
            raise ValueError("Unlisted files in ZIP")
        if sum(info.file_size for info in entries) > 500 * 2**20:
            raise ValueError("Bundle exceeds 500 MiB unpacked")
        # Validate every entry and conflict before writing anything. No extractall.
        for name, row in files.items():
            target = safe_target(root, name)
            info = bundle.getinfo(name)
            if info.file_size != row["bytes"]:
                raise ValueError("Asset size mismatch")
            if target.exists() and sha(target) != row["sha256"]:
                raise ValueError(f"Refusing to overwrite different local evidence: {name}")
            with bundle.open(name) as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("Asset checksum mismatch")
        for name, row in files.items():
            target = safe_target(root, name)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(name) as source, target.open("xb") as destination:
                    import shutil
                    shutil.copyfileobj(source, destination)
    print(f"Imported {len(files)} verified demo files into {root}")


def prepare_models(root, which, verify_only):
    definition = json.loads((root / "configs/demo_models.json").read_text(encoding="utf-8"))
    selected = {"klein": ["flux2_klein_4b_nf4"], "colour": ["segformer_b0_cityscapes"],
                "all": list(definition["models"])}[which]
    for name in selected:
        row = definition["models"][name]
        provenance = row["provenance"]
        folder = root / "weights" / name
        for relative, info in row["files"].items():
            path = folder / relative
            if not path.is_file() or sha(path) != info["sha256"]:
                if verify_only:
                    raise ValueError(f"Missing or changed model file: {path}")
                from huggingface_hub import hf_hub_download
                hf_hub_download(repo_id=provenance["repo"], revision=provenance["revision"],
                                filename=relative, local_dir=folder, force_download=path.is_file())
            if path.stat().st_size != info["bytes"] or sha(path) != info["sha256"]:
                raise ValueError(f"Downloaded model checksum mismatch: {path}")
        provenance_path = folder / "download_provenance.json"
        if provenance_path.exists():
            if json.loads(provenance_path.read_text()) != provenance:
                raise ValueError("Existing model provenance differs from the pinned version")
        elif not verify_only:
            provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        else:
            raise ValueError("Missing model provenance")
        print(f"Verified {name}: {provenance['revision']}", flush=True)


def doctor(root, inference):
    from app.structure_data import structure_catalog
    from app.demo_data import klein_catalog
    for package in ("streamlit", "numpy", "Pillow", "PyYAML"):
        print(f"{package}: {importlib.metadata.version(package)}")
    counts = {split: len(structure_catalog(root, split)) for split in ("test", "val")}
    if counts != {"test": 8, "val": 2}:
        raise ValueError(f"Demo assets incomplete: {counts}. Import the demo ZIP first.")
    if any(len(klein_catalog(root, split)) != counts[split] for split in counts):
        raise ValueError("Klein saved evidence incomplete")
    print("Saved evidence: TEST 8, VAL 2; all catalog hashes verified")
    if inference:
        prepare_models(root, "all", verify_only=True)
        from app.runtime import inference_python
        worker = inference_python(root)
        code = ("import torch,diffusers,transformers,accelerate,bitsandbytes,cv2; "
                "assert torch.cuda.is_available(), 'Klein requires CUDA'; "
                "print('CUDA:',torch.cuda.get_device_name()); "
                "print('torch:',torch.__version__)")
        subprocess.run([str(worker), "-c", code], check=True)
        print(f"Inference interpreter: {worker}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--archive", type=Path, required=True)
    listing = commands.add_parser("list", help="Print demo asset paths (what export zips / what is committed).")
    listing.add_argument("--materialize", action="store_true",
                         help="Copy assets stored elsewhere (Sim sources) to their served path first.")
    unpack = commands.add_parser("import")
    unpack.add_argument("--archive", type=Path, required=True)
    unpack.add_argument("--sha256", required=True)
    models = commands.add_parser("models")
    models.add_argument("--which", choices=["all", "klein", "colour"], default="all")
    models.add_argument("--verify-only", action="store_true")
    check = commands.add_parser("doctor")
    check.add_argument("--inference", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "export":
        export_assets(root, args.archive.resolve())
    elif args.command == "list":
        list_assets(root, args.materialize)
    elif args.command == "import":
        import_assets(root, args.archive.resolve(), args.sha256)
    elif args.command == "models":
        prepare_models(root, args.which, args.verify_only)
    else:
        doctor(root, args.inference)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, importlib.metadata.PackageNotFoundError) as error:
        raise SystemExit(str(error))

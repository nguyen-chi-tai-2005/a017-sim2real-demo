"""Shared TV4 image paths, validation and report helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def image_paths(root: Path) -> dict[str, Path]:
    """Index images by exact root-relative POSIX path, preserving nested sequences."""
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    paths = {
        path.relative_to(root).as_posix(): path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    if len({name.casefold() for name in paths}) != len(paths):
        raise ValueError(f"Case-insensitive file name collision in {root}")
    return paths


def read_rgb(path: Path) -> Image.Image:
    """Fully decode an image in raw raster orientation, then convert to RGB."""
    with Image.open(path) as image:
        image.load()
        return image.convert("RGB")


def check_output(output: Path, *inputs: Path) -> None:
    """Keep generated directories and their inputs disjoint."""
    output = output.resolve()
    for path in inputs:
        path = path.resolve()
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError(f"Output overlaps input: {output} / {path}")


def save_image(image: Image.Image, path: Path) -> None:
    """Encode an image without replacing an existing destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"quality": 95, "subsampling": 0} if path.suffix.lower() in {".jpg", ".jpeg"} else {}
    image_format = Image.registered_extensions()[path.suffix.lower()]
    stream = path.open("xb")
    try:
        with stream:
            image.save(stream, format=image_format, **options)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

import hashlib
import json

import pytest

from src.data.prepare_bdd_lora import split_group
from src.evaluation.realism_kid import unique_image_files
from src.style_transfer.diffusion_controlnet import resolve_lora_weights
from src.style_transfer.lora_finetune import manifest_inputs, parameters_digest, validate_rows


def row(group, split, digest="a", source_split="train"):
    return {"group": group, "split": split, "sha256": digest, "source_split": source_split}


def test_explicit_adapter_filename_for_offline_loading(tmp_path):
    p = tmp_path / "custom.safetensors"
    p.write_bytes(b"fixture")
    assert resolve_lora_weights(str(p)) == (str(tmp_path), p.name)
    assert resolve_lora_weights(str(tmp_path)) == (str(tmp_path), p.name)
    (tmp_path / "other.safetensors").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="zero or multiple"):
        resolve_lora_weights(str(tmp_path))
    c = tmp_path / "pytorch_lora_weights.safetensors"
    c.write_bytes(b"fixture")
    assert resolve_lora_weights(str(tmp_path)) == (str(tmp_path), c.name)


def test_realism_input_list_counts_uppercase_extensions_once(tmp_path):
    (tmp_path / "a.JPG").write_bytes(b"fixture")
    (tmp_path / "manifest.json").write_text("{}")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "b.PnG").write_bytes(b"fixture")
    files = unique_image_files(tmp_path)
    assert len(files) == 2 and len({x.casefold() for x in files}) == 2


def test_source_splits_hashes_and_groups_cannot_leak():
    validate_rows([row("a", "train"), row("b", "validation", "b")])
    with pytest.raises(ValueError, match="disjoint"):
        validate_rows([row("a", "train"), row("a", "validation", "b")])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_rows([row("a", "train"), row("b", "validation")])
    with pytest.raises(ValueError, match="source BDD100K train"):
        validate_rows([row("a", "train", source_split="val"), row("b", "validation", "b")])
    assert split_group("same_video_group") == split_group("same_video_group")


def test_dataset_manifest_checks_actual_bytes_before_training(tmp_path):
    rows = []
    for i in range(80):
        p = tmp_path / f"{i}.jpg"
        content = f"fixture {i}".encode()
        p.write_bytes(content)
        r = row(
            f"group_{i}", "train" if i < 64 else "validation", hashlib.sha256(content).hexdigest()
        )
        r["file_name"] = p.name
        rows.append(r)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"images": rows}))
    _, digest = manifest_inputs(str(path))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "0.jpg").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Source hash mismatch"):
        manifest_inputs(str(path))


def test_frozen_parameter_digest_distinguishes_adapter_from_base_changes():
    import torch

    model = torch.nn.Linear(3, 2)
    model.weight.requires_grad_(False)
    frozen = parameters_digest(model, False)
    adapter = parameters_digest(model, True)
    with torch.no_grad():
        model.bias.add_(1)
    assert parameters_digest(model, False) == frozen
    assert parameters_digest(model, True) != adapter
    with torch.no_grad():
        model.weight.add_(1)
    assert parameters_digest(model, False) != frozen

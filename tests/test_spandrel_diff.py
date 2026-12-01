from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from spandrel_diff import (
    EngineKind,
    GgufError,
    InputMode,
    ModelLayout,
    load_registry,
    read_gguf_header,
    resolve_model,
)


def _write_string(stream, value: str) -> None:
    encoded = value.encode("utf-8")
    stream.write(struct.pack("<Q", len(encoded)))
    stream.write(encoded)


def _write_gguf(
    path: Path,
    *,
    architecture: str | None = None,
    name: str | None = None,
    version: int = 3,
) -> Path:
    pairs: list[tuple[str, str]] = []
    if architecture is not None:
        pairs.append(("general.architecture", architecture))
    if name is not None:
        pairs.append(("general.name", name))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(b"GGUF")
        stream.write(struct.pack("<I", version))
        stream.write(struct.pack("<Q", 0))
        stream.write(struct.pack("<Q", len(pairs)))
        for key, value in pairs:
            _write_string(stream, key)
            stream.write(struct.pack("<I", 8))
            _write_string(stream, value)
    return path


def test_default_registry_loads_all_catalog_cards() -> None:
    reg = load_registry()
    assert len(reg.cards) >= 26
    assert reg.get("kandinsky_imagesr_2_0_gguf") is not None
    assert reg.get("qwen_image_2_1_sr_gguf") is not None
    assert reg.get("qwen_image_2_1_gguf") is not None
    assert reg.get("seedvr2_gguf") is not None


def test_gguf_header_reader_and_errors(tmp_path: Path) -> None:
    gguf = _write_gguf(
        tmp_path / "m.gguf", architecture="qwen_image_2_1", name="Qwen Test"
    )
    info = read_gguf_header(gguf)
    assert info.architecture == "qwen_image_2_1"
    assert info.name == "Qwen Test"

    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE12345678")
    with pytest.raises(GgufError, match="magic"):
        read_gguf_header(bad)


def test_resolve_lifts_transformer_subdir_to_kandinsky_bundle(tmp_path: Path) -> None:
    bundle = tmp_path / "GGUF"
    (bundle / "transformer").mkdir(parents=True)
    (bundle / "vae").mkdir(parents=True)
    (bundle / "model_index.json").write_text(
        json.dumps({"_class_name": "KandinskyImageSRPipeline"}),
        encoding="utf-8",
    )
    (bundle / "transformer" / "config.json").write_text("{}", encoding="utf-8")
    vae = bundle / "vae" / "diffusion_pytorch_model.safetensors"
    vae.write_bytes(b"vae")
    _write_gguf(
        bundle / "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf",
        architecture="kandinsky-imagesr",
    )

    # User accidentally picked the `transformer/` subfolder!
    resolved = resolve_model(bundle / "transformer")

    assert resolved.layout == ModelLayout.DIFFUSERS_BUNDLE
    assert resolved.engine == EngineKind.KANDINSKY_PYTORCH
    assert resolved.root_dir == bundle
    assert resolved.bundle_dir == bundle
    assert resolved.lifted_from == bundle / "transformer"
    assert resolved.components.vae == vae
    assert resolved.card is not None
    assert resolved.card.id == "kandinsky_imagesr_2_0_gguf"
    assert resolved.input_mode == InputMode.PROMPT_FREE


def test_resolve_qwen_image_2_1_sr_with_shared_encoders_and_skips_lora(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "Qwen-Image-2.1-SR"
    model_dir.mkdir()
    dit = _write_gguf(
        model_dir / "qwen-image-2.1-Q4_K_M.gguf",
        architecture="qwen_image_2_1",
    )
    # LoRA sitting in the same folder must be skipped.
    (model_dir / "sr_lora.safetensors").write_bytes(b"lora" * 1024)

    shared = tmp_path / "shared_cache"
    (shared / "vae").mkdir(parents=True)
    (shared / "llm").mkdir(parents=True)
    shared_vae = shared / "vae" / "qwen_image_2.1_vae_bf16.safetensors"
    shared_vae.write_bytes(b"vae")
    shared_llm = _write_gguf(
        shared / "llm" / "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
        architecture="qwen3vl",
    )
    shared_mmproj = _write_gguf(
        shared / "llm" / "mmproj-F16.gguf",
        architecture="clip",
    )

    resolved = resolve_model(model_dir, shared_dirs=[shared])

    assert resolved.layout == ModelLayout.SPLIT_DIRECTORY
    assert resolved.engine == EngineKind.SD_CPP
    assert resolved.primary_path == dit
    assert resolved.card is not None
    assert resolved.card.id == "qwen_image_2_1_sr_gguf"
    assert resolved.components.vae == shared_vae
    assert resolved.components.t5_or_llm == shared_llm
    assert resolved.components.mmproj == shared_mmproj
    assert resolved.missing_components == ()
    assert resolved.input_mode == InputMode.REF_IMAGES
    assert resolved.defaults.steps == 20
    assert resolved.defaults.cfg == 3.0


def test_resolve_reports_missing_components_with_repo_hints(tmp_path: Path) -> None:
    model_dir = tmp_path / "Qwen-Image-2.1-SR"
    model_dir.mkdir()
    _write_gguf(
        model_dir / "qwen-image-2.1-Q4_K_M.gguf",
        architecture="qwen_image_2_1",
    )

    resolved = resolve_model(model_dir)

    roles = {m.role for m in resolved.missing_components}
    assert roles == {"vae", "llm", "mmproj"}
    mmproj_hint = next(m for m in resolved.missing_components if m.role == "mmproj")
    assert "Qwen3-VL-8B-Instruct-GGUF" in mmproj_hint.repo_id


def test_resolve_prefers_card_declared_files_when_multiple_variants_exist(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "Qwen-Image-2.1-GGUF"
    model_dir.mkdir()
    # Larger legacy/alternate GGUF alongside the card-declared Unsloth file.
    alt = _write_gguf(
        model_dir / "Qwen-Image-2.1-Q4.gguf",
        architecture="qwen_image",
    )
    alt.write_bytes(alt.read_bytes() + b"\x00" * 4096)
    declared = _write_gguf(
        model_dir / "qwen-image-2.1-Q4_K_M.gguf",
        architecture="qwen_image",
    )
    _write_gguf(
        model_dir / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
        architecture="qwen3vl",
    )
    declared_llm = _write_gguf(
        model_dir / "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
        architecture="qwen3vl",
    )

    resolved = resolve_model(model_dir)
    assert resolved.card is not None
    assert resolved.card.id == "qwen_image_2_1_gguf"
    assert resolved.primary_path == declared
    assert resolved.components.t5_or_llm == declared_llm

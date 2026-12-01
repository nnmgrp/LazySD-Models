"""Folder and file layout sniffer for diffusion / generative SR models.

Unifies the directory-structure heuristics from LazySD-UI's model_sniffer with
header-only GGUF probing and automatic parent-lifting (e.g. selecting
``.../transformer`` resolves up to the bundle root containing ``model_index.json``).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .gguf import GgufError, GgufInfo, read_gguf_header
from .types import ComponentFiles, ModelLayout

WEIGHT_SUFFIXES = frozenset({".gguf", ".safetensors", ".ckpt", ".bin"})
_IGNORED_DIRS = frozenset(
    {".git", ".cache", "__pycache__", "images", "assets", "examples", ".huggingface"}
)
_COMPONENT_SUBDIRS = frozenset(
    {
        "transformer",
        "transformers",
        "unet",
        "dit",
        "diffusion_model",
        "diffusion_models",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "text_encoder_3",
        "text_encoders",
        "clip",
        "llm",
        "mmproj",
        "vision",
    }
)
_SCAN_SUBDIRS = (
    "transformer",
    "transformers",
    "unet",
    "dit",
    "diffusion_model",
    "diffusion_models",
    "vae",
    "text_encoder",
    "text_encoder_2",
    "text_encoders",
    "clip",
    "llm",
    "mmproj",
    "vision",
)
_TEXT_ENCODER_GGUF_ARCHES = frozenset(
    {
        "qwen2",
        "qwen3",
        "qwen2vl",
        "qwen3vl",
        "qwen25vl",
        "llama",
        "t5",
        "t5encoder",
        "gemma",
        "gemma2",
        "gemma3",
        "mistral",
        "clip",
    }
)
_DIFFUSION_ARCH_HINTS = frozenset(
    {
        "flux",
        "flux2",
        "flux3",
        "sd1",
        "sd2",
        "sdxl",
        "sd3",
        "qwen_image",
        "qwen_image_2_1",
        "z_image",
        "moss_image",
        "seedvr2",
        "wan",
        "ltxv",
        "hunyuan",
        "hidream",
    }
)
_QUANT_RE = re.compile(
    r"(q8_0|q6_k|q5_k_m|q5_k_s|q5_0|q4_k_m|q4_k_s|q4_k_xl|q4_0|q3_k_m|q3_k_s|"
    r"q2_k|iq4_nl|iq4_xs|bf16|fp16|f16|fp8|fp4|nvfp4|int8|int4|w4a4|w4a8)",
    re.I,
)
_SHARD_RE = re.compile(
    r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})(?P<ext>\.safetensors|\.gguf)$",
    re.I,
)


@dataclass(frozen=True)
class SniffResult:
    layout: ModelLayout
    primary_path: Path
    root_dir: Path
    architecture: str | None = None
    name: str | None = None
    bundle_dir: Path | None = None
    components: ComponentFiles = ComponentFiles()
    quant: str | None = None
    lifted_from: Path | None = None
    note: str | None = None


def detect_quant(name: str) -> str | None:
    match = _QUANT_RE.search(name)
    return match.group(1).lower() if match else None


def is_lora_file(path: Path) -> bool:
    stem = path.stem.lower()
    parent = path.parent.name.lower()
    return parent in ("lora", "loras") or "lora" in stem


def _has_sibling_components(parent: Path, child: Path) -> bool:
    if (parent / "model_index.json").is_file():
        return True
    for sibling_name in (
        "vae",
        "text_encoder",
        "text_encoders",
        "llm",
        "mmproj",
        "clip",
    ):
        sibling = parent / sibling_name
        if sibling.is_dir() and sibling != child:
            return True
    # Also lift if parent directly holds a GGUF file (like Kandinsky bundle root).
    try:
        for entry in parent.iterdir():
            if entry.is_file() and entry.suffix.lower() == ".gguf":
                return True
    except OSError:
        pass
    return False


def maybe_lift_directory(directory: Path) -> tuple[Path, Path | None]:
    """Lift ``.../transformer`` (or ``.../unet``, ``.../vae``) to its model root."""

    if (directory / "model_index.json").is_file():
        return directory, None

    if directory.name.lower() in _COMPONENT_SUBDIRS:
        parent = directory.parent
        if (
            parent != directory
            and parent.is_dir()
            and _has_sibling_components(parent, directory)
        ):
            return parent, directory
    return directory, None


def _iter_weight_files(directory: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()

    def collect(folder: Path) -> None:
        if not folder.is_dir() or folder.name.lower() in _IGNORED_DIRS:
            return
        try:
            entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in WEIGHT_SUFFIXES:
                continue
            # Collapse sharded safetensors to shard 00001 only.
            shard = _SHARD_RE.match(entry.name)
            if shard and int(shard.group("idx")) != 1:
                continue
            resolved = entry.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(entry)

    collect(directory)
    for sub in _SCAN_SUBDIRS:
        collect(directory / sub)
    return found


def _classify_component(path: Path, root: Path, gguf_arch: str | None) -> str:
    name = path.stem.lower()
    parent = path.parent.name.lower() if path.parent != root else ""
    arch = (gguf_arch or "").lower()

    if (
        "mmproj" in name
        or parent in ("mmproj", "vision")
        or ("vision" in name and "qwen_image" not in name and "qwen-image" not in name)
    ):
        return "mmproj"

    if (
        parent == "vae"
        or "vae" in name
        or name == "ae"
        or name.startswith(("ae_", "ae-"))
    ):
        return "vae"

    if parent == "clip" or any(
        tok in name for tok in ("clip_l", "clip-l", "clip_g", "clip-g")
    ):
        return "clip_l"

    is_qwen_dit = "qwen_image" in name or "qwen-image" in name
    if (
        parent in ("text_encoder", "text_encoder_2", "text_encoders", "llm")
        or arch in _TEXT_ENCODER_GGUF_ARCHES
        or (
            not is_qwen_dit
            and any(
                tok in name
                for tok in (
                    "t5xxl",
                    "t5_xxl",
                    "umt5",
                    "qwen2.5",
                    "qwen2_5",
                    "qwen3",
                    "qwen_3",
                    "qwen-3",
                    "text_encoder",
                    "text-encoder",
                    "gemma",
                    "llama",
                    "mistral",
                )
            )
        )
    ):
        return "t5_or_llm"

    return "model"


def _find_bundle_gguf(bundle: Path) -> Path | None:
    candidates: list[Path] = []
    for pattern in ("*.gguf", "transformer/*.gguf", "unet/*.gguf"):
        candidates.extend(sorted(bundle.glob(pattern)))
        if len(candidates) >= 8:
            break
    for candidate in candidates[:8]:
        if candidate.is_file():
            return candidate
    return None


def _bundle_architecture(
    bundle: Path, model_index: dict[str, object]
) -> tuple[str, Path | None]:
    gguf = _find_bundle_gguf(bundle)
    if gguf is not None:
        try:
            info = read_gguf_header(gguf)
        except GgufError:
            info = None
        if info is not None and info.architecture:
            return info.architecture.lower(), gguf

    class_name = str(model_index.get("_class_name") or "").lower()
    if "kandinsky" in class_name and ("sr" in class_name or "super" in class_name):
        return "kandinsky-imagesr", gguf
    if "kandinsky" in class_name:
        return "kandinsky", gguf
    if class_name:
        return class_name, gguf
    return "diffusers", gguf


def _find_bundle_vae(bundle: Path) -> Path | None:
    vae_dir = bundle / "vae"
    if not vae_dir.is_dir():
        return None
    for pattern in ("*.safetensors", "*.bin"):
        matches = sorted(vae_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def sniff_path(path: str | Path) -> SniffResult:
    """Inspect a local directory or model file without loading weights."""

    target = Path(path)
    if target.is_dir():
        root, lifted_from = maybe_lift_directory(target)
        model_index_path = root / "model_index.json"
        if model_index_path.is_file():
            try:
                model_index = json.loads(
                    model_index_path.read_text(encoding="utf-8", errors="replace")
                )
            except (OSError, json.JSONDecodeError) as exc:
                return SniffResult(
                    layout=ModelLayout.UNKNOWN,
                    primary_path=root,
                    root_dir=root,
                    lifted_from=lifted_from,
                    note=f"cannot read model_index.json: {exc}",
                )
            if not isinstance(model_index, dict):
                return SniffResult(
                    layout=ModelLayout.UNKNOWN,
                    primary_path=root,
                    root_dir=root,
                    lifted_from=lifted_from,
                    note="model_index.json is not a JSON object",
                )
            arch, gguf = _bundle_architecture(root, model_index)
            return SniffResult(
                layout=ModelLayout.DIFFUSERS_BUNDLE,
                primary_path=root,
                root_dir=root,
                architecture=arch,
                name=root.name,
                bundle_dir=root,
                components=ComponentFiles(vae=_find_bundle_vae(root)),
                quant=detect_quant(gguf.name) if gguf is not None else None,
                lifted_from=lifted_from,
            )

        # Non-bundle directory (split or standalone GGUF / safetensors)
        files = [f for f in _iter_weight_files(root) if not is_lora_file(f)]
        if not files:
            return SniffResult(
                layout=ModelLayout.UNKNOWN,
                primary_path=root,
                root_dir=root,
                lifted_from=lifted_from,
                note=(
                    "model_index.json и файлы весов (.gguf/.safetensors/.ckpt) "
                    "не найдены в каталоге"
                ),
            )

        gguf_infos: dict[Path, GgufInfo | None] = {}
        for candidate in files:
            if candidate.suffix.lower() == ".gguf":
                try:
                    gguf_infos[candidate] = read_gguf_header(candidate)
                except GgufError:
                    gguf_infos[candidate] = None
            else:
                gguf_infos[candidate] = None

        buckets: dict[str, list[Path]] = {
            "model": [],
            "vae": [],
            "clip_l": [],
            "t5_or_llm": [],
            "mmproj": [],
        }
        for candidate in files:
            info = gguf_infos[candidate]
            role = _classify_component(
                candidate,
                root,
                info.architecture if info is not None else None,
            )
            buckets[role].append(candidate)

        if not buckets["model"]:
            return SniffResult(
                layout=ModelLayout.UNKNOWN,
                primary_path=root,
                root_dir=root,
                components=ComponentFiles(
                    vae=buckets["vae"][0] if buckets["vae"] else None,
                    clip_l=buckets["clip_l"][0] if buckets["clip_l"] else None,
                    t5_or_llm=buckets["t5_or_llm"][0] if buckets["t5_or_llm"] else None,
                    mmproj=buckets["mmproj"][0] if buckets["mmproj"] else None,
                ),
                lifted_from=lifted_from,
                note=(
                    "В каталоге найдены только вспомогательные компоненты "
                    "(VAE/TE/mmproj), но не основной файл модели"
                ),
            )

        def _rank(candidate: Path) -> tuple[int, int, int, str]:
            info = gguf_infos[candidate]
            arch = (info.architecture or "").lower() if info is not None else ""
            is_known = 1 if arch in _DIFFUSION_ARCH_HINTS else 0
            is_gguf = 1 if candidate.suffix.lower() == ".gguf" else 0
            try:
                size = candidate.stat().st_size
            except OSError:
                size = 0
            return (is_known, is_gguf, size, candidate.name.lower())

        primary = max(buckets["model"], key=_rank)
        primary_info = gguf_infos[primary]
        primary_arch = (
            primary_info.architecture.lower()
            if primary_info is not None and primary_info.architecture
            else None
        )
        components = ComponentFiles(
            vae=buckets["vae"][0] if buckets["vae"] else None,
            clip_l=buckets["clip_l"][0] if buckets["clip_l"] else None,
            t5_or_llm=buckets["t5_or_llm"][0] if buckets["t5_or_llm"] else None,
            mmproj=buckets["mmproj"][0] if buckets["mmproj"] else None,
        )
        return SniffResult(
            layout=ModelLayout.SPLIT_DIRECTORY,
            primary_path=primary,
            root_dir=root,
            architecture=primary_arch,
            name=root.name,
            components=components,
            quant=detect_quant(primary.name),
            lifted_from=lifted_from,
        )

    # Single file path
    suffix = target.suffix.lower()
    if suffix == ".gguf":
        info = read_gguf_header(target)
        return SniffResult(
            layout=ModelLayout.SINGLE_GGUF,
            primary_path=target,
            root_dir=target.parent,
            architecture=info.architecture.lower() if info.architecture else None,
            name=info.name or target.stem,
            quant=detect_quant(target.name),
        )
    if suffix in (".safetensors", ".ckpt"):
        return SniffResult(
            layout=ModelLayout.SINGLE_CHECKPOINT,
            primary_path=target,
            root_dir=target.parent,
            name=target.stem,
            quant=detect_quant(target.name),
        )
    return SniffResult(
        layout=ModelLayout.UNKNOWN,
        primary_path=target,
        root_dir=target.parent,
        note=f"unsupported model file extension {suffix or '<none>'}",
    )


def search_shared_component(
    shared_dirs: Iterable[Path],
    *,
    expected_name: str,
    role: str,
) -> Path | None:
    """Safely locate a declared component file in shared cache directories.

    Matches exact filename first (depth 0..2), then falls back to prefix/stem
    match only when ``expected_name`` is specific enough to prevent cross-model
    mixups.
    """

    expected_basename = Path(expected_name).name.lower() if expected_name else ""
    if not expected_basename:
        return None
    expected_stem = Path(expected_basename).stem

    role_subdirs = {
        "vae": ("vae", "models/vae"),
        "t5_or_llm": ("text_encoders", "text_encoder", "llm", "models/text_encoders"),
        "mmproj": ("mmproj", "vision", "text_encoders", "llm"),
        "clip_l": ("clip", "text_encoders"),
    }.get(role, ())

    for base in shared_dirs:
        if not base.is_dir():
            continue
        # 1. Fast direct checks
        for sub in ("", *role_subdirs):
            folder = base / sub if sub else base
            direct = folder / expected_basename
            if direct.is_file():
                return direct

        # 2. Shallow walk (depth <= 2) for exact filename or strong stem match
        stem_fallback: Path | None = None
        for root_str, dirs, files in os.walk(base):
            rel_parts = Path(root_str).relative_to(base).parts
            dirs[:] = [d for d in dirs if d.lower() not in _IGNORED_DIRS]
            if len(rel_parts) >= 2:
                dirs[:] = []
            for fname in sorted(files):
                low = fname.lower()
                if low == expected_basename:
                    return Path(root_str) / fname
                if (
                    stem_fallback is None
                    and len(expected_stem) >= 8
                    and Path(low).suffix in WEIGHT_SUFFIXES
                    and expected_stem in low
                ):
                    stem_fallback = Path(root_str) / fname
        if stem_fallback is not None:
            return stem_fallback
    return None

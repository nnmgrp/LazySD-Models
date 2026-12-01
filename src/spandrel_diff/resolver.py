"""High-level model resolver combining GGUF probe, sniffer, cards & shared cache."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from .registry import ModelCardRegistry, load_registry, parse_card_dict
from .sniffer import search_shared_component, sniff_path
from .types import (
    ComponentFiles,
    EngineKind,
    InferenceDefaults,
    InputMode,
    MissingComponent,
    ModelCard,
    ModelLayout,
    ResolvedDiffusionModel,
)

ENV_SHARED_DIRS = ("SPANDREL_DIFF_SHARED_DIRS", "CHAINNER_SDCPP_SHARED_DIR")

_REF_IMAGE_ARCHES = frozenset({"qwen_image", "qwen_image_2_1"})
_KANDINSKY_ARCHES = frozenset(
    {"kandinsky", "kandinsky-imagesr", "kandinsky-imagesr2", "kandinsky_imagesr_2_0"}
)


def default_shared_directories(
    extra: Iterable[str | Path] = (),
) -> list[Path]:
    """Collect configured shared component/encoder directories."""

    dirs: list[Path] = []
    for raw in extra:
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir() and p not in dirs:
            dirs.append(p)

    for env_key in ENV_SHARED_DIRS:
        value = os.environ.get(env_key, "")
        for part in value.split(os.pathsep):
            part = part.strip()
            if not part:
                continue
            p = Path(part)
            if p.is_dir() and p not in dirs:
                dirs.append(p)
    return dirs


def _infer_engine(
    layout: ModelLayout, arch: str | None, card: ModelCard | None
) -> EngineKind:
    if layout == ModelLayout.UNKNOWN:
        return EngineKind.UNKNOWN
    if layout == ModelLayout.DIFFUSERS_BUNDLE:
        if (arch or "").lower() in _KANDINSKY_ARCHES:
            return EngineKind.KANDINSKY_PYTORCH
        if card is not None and card.engine in (
            "kandinsky_pytorch",
            "sdnq",
            "nunchaku",
            "orbitquant",
        ):
            return EngineKind(card.engine)
        return EngineKind.DIFFUSERS

    if card is not None:
        try:
            return EngineKind(card.engine)
        except ValueError:
            pass
    if (arch or "").lower() in _KANDINSKY_ARCHES:
        return EngineKind.KANDINSKY_PYTORCH
    return EngineKind.SD_CPP


def _load_local_card(root_dir: Path) -> ModelCard | None:
    local_card = root_dir / "model_card.json"
    if not local_card.is_file():
        return None
    try:
        data = json.loads(local_card.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return parse_card_dict(data, source_path=local_card)


def _prefer_local_declared(
    root_dir: Path, declared_names: Iterable[str]
) -> Path | None:
    """Return the first declared filename that exists directly in ``root_dir``."""

    for raw in declared_names:
        text = str(raw or "").strip()
        if not text:
            continue
        rel = Path(text)
        for candidate in (root_dir / rel, root_dir / rel.name):
            if candidate.is_file():
                return candidate
    return None


def _apply_card_local_preferences(
    root_dir: Path,
    primary_path: Path,
    components: ComponentFiles,
    card: ModelCard | None,
    *,
    is_directory_layout: bool,
    vae_override: str | Path | None,
    clip_l_override: str | Path | None,
    t5_or_llm_override: str | Path | None,
    mmproj_override: str | Path | None,
) -> tuple[Path, ComponentFiles]:
    """Prefer files explicitly declared in the matched card when variants coexist."""

    if card is None or not is_directory_layout or not root_dir.is_dir():
        return primary_path, components

    args = card.engine_args
    dm_candidates: list[str] = []
    if args.get("diffusion_model"):
        dm_candidates.append(str(args["diffusion_model"]))
    for tr in card.transformers:
        if tr.get("path"):
            dm_candidates.append(str(tr["path"]))
    preferred_primary = _prefer_local_declared(root_dir, dm_candidates)
    if preferred_primary is not None:
        primary_path = preferred_primary

    vae = components.vae
    if vae_override is None:
        pref_vae = _prefer_local_declared(
            root_dir, (args.get("vae", ""), args.get("vae_file", ""))
        )
        if pref_vae is not None:
            vae = pref_vae

    clip_l = components.clip_l
    if clip_l_override is None:
        pref_clip = _prefer_local_declared(root_dir, (args.get("clip_l", ""),))
        if pref_clip is not None:
            clip_l = pref_clip

    t5_or_llm = components.t5_or_llm
    if t5_or_llm_override is None:
        llm_candidates = [
            args.get("llm", ""),
            args.get("llm_file", ""),
            args.get("t5xxl", ""),
            args.get("t5", ""),
        ]
        for te in card.text_encoders:
            if te.get("path"):
                llm_candidates.append(str(te["path"]))
        pref_llm = _prefer_local_declared(root_dir, llm_candidates)
        if pref_llm is not None:
            t5_or_llm = pref_llm

    mmproj = components.mmproj
    if mmproj_override is None:
        pref_mmproj = _prefer_local_declared(
            root_dir, (args.get("llm_vision", ""), args.get("mmproj", ""))
        )
        if pref_mmproj is not None:
            mmproj = pref_mmproj

    return (
        primary_path,
        ComponentFiles(vae=vae, clip_l=clip_l, t5_or_llm=t5_or_llm, mmproj=mmproj),
    )


def _resolve_missing_and_shared(
    components: ComponentFiles,
    card: ModelCard | None,
    shared_dirs: list[Path],
    *,
    is_bundle: bool,
) -> tuple[ComponentFiles, tuple[MissingComponent, ...]]:
    if card is None or is_bundle:
        return components, ()

    args = card.engine_args
    vae = components.vae
    clip_l = components.clip_l
    t5_or_llm = components.t5_or_llm
    mmproj = components.mmproj
    missing: list[MissingComponent] = []

    def try_shared(role: str, declared: str) -> Path | None:
        if not declared or not shared_dirs:
            return None
        return search_shared_component(shared_dirs, expected_name=declared, role=role)

    # VAE
    decl_vae = str(args.get("vae") or args.get("vae_file") or "").strip()
    if vae is None and decl_vae:
        vae = try_shared("vae", decl_vae)
        if vae is None:
            missing.append(
                MissingComponent(
                    role="vae",
                    expected_file=Path(decl_vae).name,
                    repo_id=str(args.get("vae_repo") or ""),
                    remote_path=str(args.get("vae_remote") or ""),
                )
            )

    # LLM / T5
    decl_llm = str(args.get("llm") or args.get("t5xxl") or args.get("t5") or "").strip()
    if t5_or_llm is None and decl_llm:
        t5_or_llm = try_shared("t5_or_llm", decl_llm)
        if t5_or_llm is None:
            repo_id = str(args.get("llm_repo") or "")
            remote = str(args.get("llm_file") or decl_llm)
            if not repo_id and card.text_encoders:
                src = card.text_encoders[0].get("source") or {}
                repo_id = str(src.get("repo_id") or "")
                remote = str(src.get("file_path") or remote)
            missing.append(
                MissingComponent(
                    role="llm",
                    expected_file=Path(decl_llm).name,
                    repo_id=repo_id,
                    remote_path=remote,
                )
            )

    # MMProj / Vision
    decl_vision = str(args.get("llm_vision") or args.get("mmproj") or "").strip()
    if mmproj is None and decl_vision:
        mmproj = try_shared("mmproj", decl_vision)
        if mmproj is None:
            missing.append(
                MissingComponent(
                    role="mmproj",
                    expected_file=Path(decl_vision).name,
                    repo_id=str(
                        args.get("llm_vision_repo") or args.get("llm_repo") or ""
                    ),
                    remote_path=decl_vision,
                )
            )

    # CLIP-L
    decl_clip = str(args.get("clip_l") or "").strip()
    if clip_l is None and decl_clip:
        clip_l = try_shared("clip_l", decl_clip)
        if clip_l is None:
            missing.append(
                MissingComponent(
                    role="clip_l",
                    expected_file=Path(decl_clip).name,
                    repo_id=str(args.get("clip_l_repo") or ""),
                    remote_path=decl_clip,
                )
            )

    return (
        ComponentFiles(vae=vae, clip_l=clip_l, t5_or_llm=t5_or_llm, mmproj=mmproj),
        tuple(missing),
    )


def resolve_model(
    path: str | Path,
    *,
    shared_dirs: Iterable[str | Path] = (),
    extra_card_dirs: Iterable[str | Path] = (),
    registry: ModelCardRegistry | None = None,
    card_id: str | None = None,
    vae_override: str | Path | None = None,
    clip_l_override: str | Path | None = None,
    t5_or_llm_override: str | Path | None = None,
    mmproj_override: str | Path | None = None,
) -> ResolvedDiffusionModel:
    """Resolve a local model directory or file using sniffer + model cards."""

    sniff = sniff_path(path)
    if sniff.layout == ModelLayout.UNKNOWN:
        return ResolvedDiffusionModel(
            layout=ModelLayout.UNKNOWN,
            engine=EngineKind.UNKNOWN,
            primary_path=sniff.primary_path,
            root_dir=sniff.root_dir,
            name=sniff.name or sniff.root_dir.name,
            architecture=sniff.architecture,
            components=sniff.components,
            lifted_from=sniff.lifted_from,
            note=sniff.note,
        )

    reg = (
        registry if registry is not None else load_registry(extra_dirs=extra_card_dirs)
    )
    local_card = _load_local_card(sniff.root_dir)
    preferred_engine = (
        EngineKind.KANDINSKY_PYTORCH
        if sniff.layout == ModelLayout.DIFFUSERS_BUNDLE
        and (sniff.architecture or "").lower() in _KANDINSKY_ARCHES
        else EngineKind.SD_CPP
    )
    card = local_card or reg.match(
        architecture=sniff.architecture,
        filename=sniff.primary_path.name if sniff.primary_path.is_file() else "",
        folder_name=sniff.root_dir.name,
        preferred_engine=preferred_engine,
        card_id=card_id,
    )

    architecture = sniff.architecture
    if architecture is None and card is not None and card.target_architecture:
        architecture = card.target_architecture

    # Apply explicit manual overrides on top of sniffed folder components.
    base_components = ComponentFiles(
        vae=Path(vae_override) if vae_override is not None else sniff.components.vae,
        clip_l=(
            Path(clip_l_override)
            if clip_l_override is not None
            else sniff.components.clip_l
        ),
        t5_or_llm=(
            Path(t5_or_llm_override)
            if t5_or_llm_override is not None
            else sniff.components.t5_or_llm
        ),
        mmproj=(
            Path(mmproj_override)
            if mmproj_override is not None
            else sniff.components.mmproj
        ),
    )
    primary_path, base_components = _apply_card_local_preferences(
        sniff.root_dir,
        sniff.primary_path,
        base_components,
        card,
        is_directory_layout=(sniff.layout == ModelLayout.SPLIT_DIRECTORY),
        vae_override=vae_override,
        clip_l_override=clip_l_override,
        t5_or_llm_override=t5_or_llm_override,
        mmproj_override=mmproj_override,
    )

    shared = default_shared_directories(shared_dirs)
    resolved_components, missing = _resolve_missing_and_shared(
        base_components,
        card,
        shared,
        is_bundle=(sniff.bundle_dir is not None),
    )

    engine = _infer_engine(sniff.layout, architecture, card)
    if card is not None:
        defaults = card.defaults
    else:
        arch_low = (architecture or "").lower()
        mode = (
            InputMode.REF_IMAGES
            if arch_low in _REF_IMAGE_ARCHES
            else (
                InputMode.PROMPT_FREE
                if arch_low in _KANDINSKY_ARCHES
                else InputMode.AUTO
            )
        )
        defaults = InferenceDefaults(input_mode=mode)

    return ResolvedDiffusionModel(
        layout=sniff.layout,
        engine=engine,
        primary_path=primary_path,
        root_dir=sniff.root_dir,
        name=sniff.name or sniff.root_dir.name,
        architecture=architecture,
        bundle_dir=sniff.bundle_dir,
        components=resolved_components,
        card=card,
        defaults=defaults,
        missing_components=missing,
        quant=sniff.quant,
        lifted_from=sniff.lifted_from,
    )

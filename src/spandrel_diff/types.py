"""Immutable data structures for spandrel_diff."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class ModelLayout(str, Enum):
    """Detected on-disk organization of a diffusion model."""

    DIFFUSERS_BUNDLE = "diffusers_bundle"
    SPLIT_DIRECTORY = "split_directory"
    SINGLE_GGUF = "single_gguf"
    SINGLE_CHECKPOINT = "single_checkpoint"
    UNKNOWN = "unknown"


class EngineKind(str, Enum):
    """Target runtime engine family."""

    SD_CPP = "sd_cpp"
    KANDINSKY_PYTORCH = "kandinsky_pytorch"
    DIFFUSERS = "diffusers"
    SDNQ = "sdnq"
    NUNCHAKU = "nunchaku"
    ORBITQUANT = "orbitquant"
    QUANTFUNC = "quantfunc"
    UNKNOWN = "unknown"


class InputMode(str, Enum):
    """How an input image should be fed for editing / SR models."""

    AUTO = "auto"
    INIT_IMAGE = "init_image"
    REF_IMAGES = "ref_images"
    PROMPT_FREE = "prompt_free"


@dataclass(frozen=True)
class InferenceDefaults:
    """Recommended inference defaults carried by a model card."""

    steps: int | None = None
    cfg: float | None = None
    sampler: str | None = None
    denoise_strength: float | None = None
    creativity: int | None = None
    input_mode: InputMode = InputMode.AUTO


@dataclass(frozen=True)
class ComponentFiles:
    """Resolved auxiliary component paths alongside a primary model."""

    vae: Path | None = None
    clip_l: Path | None = None
    t5_or_llm: Path | None = None
    mmproj: Path | None = None

    @property
    def any_present(self) -> bool:
        return any(
            item is not None
            for item in (self.vae, self.clip_l, self.t5_or_llm, self.mmproj)
        )


@dataclass(frozen=True)
class MissingComponent:
    """One component declared by a model card that could not be found locally."""

    role: str
    expected_file: str = ""
    repo_id: str = ""
    remote_path: str = ""

    def describe(self) -> str:
        bits = [self.role]
        if self.expected_file:
            bits.append(self.expected_file)
        if self.repo_id:
            hint = (
                f"{self.repo_id}::{self.remote_path}"
                if self.remote_path
                else self.repo_id
            )
            bits.append(f"({hint})")
        return " ".join(bits)


@dataclass(frozen=True)
class ModelCard:
    """Parsed view of a LazySD-Models / Spandrel-Diff JSON card."""

    id: str
    name: str
    family: str
    target_architecture: str
    engine: str
    pipeline: str = "text_to_image"
    input_mode: InputMode = InputMode.AUTO
    gguf_architectures: tuple[str, ...] = ()
    description: str = ""
    engine_args: dict[str, Any] = field(default_factory=dict)
    transformers: tuple[dict[str, Any], ...] = ()
    text_encoders: tuple[dict[str, Any], ...] = ()
    scheduler_presets: dict[str, dict[str, Any]] = field(default_factory=dict)
    requirements: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    source_path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def defaults(self) -> InferenceDefaults:
        preset = self.scheduler_presets.get("default") or {}
        steps = preset.get("steps")
        cfg = preset.get("cfg", self.raw.get("default_cfg"))
        sampler = preset.get("sampler")
        strength = preset.get("denoise_strength", preset.get("strength"))
        creativity = preset.get("creativity")
        return InferenceDefaults(
            steps=int(steps) if steps is not None else None,
            cfg=float(cfg) if cfg is not None else None,
            sampler=str(sampler) if sampler else None,
            denoise_strength=float(strength) if strength is not None else None,
            creativity=int(creativity) if creativity is not None else None,
            input_mode=self.input_mode,
        )


@dataclass(frozen=True)
class ResolvedDiffusionModel:
    """Complete, lazy (zero-weight-load) resolution of a local model path."""

    layout: ModelLayout
    engine: EngineKind
    primary_path: Path
    root_dir: Path
    name: str
    architecture: str | None = None
    bundle_dir: Path | None = None
    components: ComponentFiles = field(default_factory=ComponentFiles)
    card: ModelCard | None = None
    defaults: InferenceDefaults = field(default_factory=InferenceDefaults)
    missing_components: tuple[MissingComponent, ...] = ()
    quant: str | None = None
    lifted_from: Path | None = None
    note: str | None = None

    @property
    def is_diffusers_bundle(self) -> bool:
        return self.bundle_dir is not None

    @property
    def input_mode(self) -> InputMode:
        return self.defaults.input_mode

"""Model card registry loader and matcher (LazySD-Models compatible)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from .types import EngineKind, InputMode, ModelCard

_ENV_CARD_DIRS = "SPANDREL_DIFF_CARD_DIRS"


def _parse_input_mode(
    value: object, *, target_arch: str = "", pipeline: str = ""
) -> InputMode:
    text = str(value or "").strip().lower()
    if text in ("ref_images", "ref_image", "ref"):
        return InputMode.REF_IMAGES
    if text in ("init_image", "init", "img2img"):
        return InputMode.INIT_IMAGE
    if text in ("prompt_free", "none"):
        return InputMode.PROMPT_FREE
    arch = target_arch.lower()
    if arch in ("qwen_image", "qwen_image_2_1"):
        return InputMode.REF_IMAGES
    if "kandinsky" in arch and "sr" in arch:
        return InputMode.PROMPT_FREE
    if pipeline == "image_to_image":
        return InputMode.INIT_IMAGE
    return InputMode.AUTO


def parse_card_dict(data: dict, *, source_path: Path | None = None) -> ModelCard:
    """Parse one LazySD-Models JSON dict into an immutable :class:`ModelCard`."""

    card_id = str(data.get("id") or (source_path.stem if source_path else "unknown"))
    target_arch = str(data.get("target_architecture") or "").strip().lower()
    pipeline = str(data.get("pipeline") or "text_to_image").strip().lower()
    gguf_arches = tuple(
        str(item).strip().lower()
        for item in (data.get("gguf_architectures") or [])
        if str(item).strip()
    )
    if target_arch and target_arch not in gguf_arches:
        gguf_arches = (*gguf_arches, target_arch)

    return ModelCard(
        id=card_id,
        name=str(data.get("name") or card_id).strip(),
        family=str(data.get("family") or "").strip().lower(),
        target_architecture=target_arch,
        engine=str(data.get("engine") or "unknown").strip().lower(),
        pipeline=pipeline,
        input_mode=_parse_input_mode(
            data.get("input_mode"), target_arch=target_arch, pipeline=pipeline
        ),
        gguf_architectures=gguf_arches,
        description=str(data.get("description") or "").strip(),
        engine_args=dict(data.get("engine_args") or {}),
        transformers=tuple(data.get("transformers") or ()),
        text_encoders=tuple(data.get("text_encoders") or ()),
        scheduler_presets=dict(data.get("scheduler_presets") or {}),
        requirements=dict(data.get("requirements") or {}),
        tags=tuple(str(t).strip().lower() for t in (data.get("tags") or []) if t),
        source_path=source_path,
        raw=dict(data),
    )


def default_card_directories() -> list[Path]:
    """Locate built-in ``models/`` directory plus env-configured directories."""

    dirs: list[Path] = []
    pkg_root = Path(__file__).resolve().parent
    # Works both in source checkout (<repo>/src/spandrel_diff -> <repo>/models)
    # and when bundled/installed (<pkg>/models).
    for candidate in (pkg_root / "models", pkg_root.parents[1] / "models"):
        if candidate.is_dir() and candidate not in dirs:
            dirs.append(candidate)

    env_val = os.environ.get(_ENV_CARD_DIRS, "")
    for raw in env_val.split(os.pathsep):
        raw = raw.strip()
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir() and p not in dirs:
            dirs.append(p)
    return dirs


class ModelCardRegistry:
    """In-memory catalog of :class:`ModelCard` definitions."""

    def __init__(self, cards: Iterable[ModelCard] = ()) -> None:
        self._by_id: dict[str, ModelCard] = {}
        for card in cards:
            self._by_id[card.id] = card

    @property
    def cards(self) -> tuple[ModelCard, ...]:
        return tuple(self._by_id.values())

    def get(self, card_id: str) -> ModelCard | None:
        return self._by_id.get(card_id)

    def add_directory(self, directory: str | Path) -> int:
        folder = Path(directory)
        if not folder.is_dir():
            return 0
        loaded = 0
        for json_file in sorted(folder.glob("*.json")):
            if json_file.name.lower() == "index.json":
                continue
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or not data.get("id"):
                continue
            card = parse_card_dict(data, source_path=json_file)
            self._by_id[card.id] = card
            loaded += 1
        return loaded

    def match(
        self,
        *,
        architecture: str | None = None,
        filename: str = "",
        folder_name: str = "",
        preferred_engine: EngineKind | str | None = None,
        card_id: str | None = None,
    ) -> ModelCard | None:
        """Pick the best matching card for a probed model without false matches."""

        if card_id:
            exact = self.get(card_id)
            if exact is not None:
                return exact

        arch = (architecture or "").strip().lower()
        fname = filename.strip().lower()
        dname = folder_name.strip().lower()
        pref_engine = (
            preferred_engine.value
            if isinstance(preferred_engine, EngineKind)
            else str(preferred_engine or "").strip().lower()
        )

        best_card: ModelCard | None = None
        best_score = 0

        for card in self._by_id.values():
            score = 0

            # 1. Exact declared diffusion_model / transformer path match
            declared_names: set[str] = set()
            dm = card.engine_args.get("diffusion_model")
            if dm:
                declared_names.add(Path(str(dm)).name.lower())
            for tr in card.transformers:
                p = tr.get("path")
                if p:
                    declared_names.add(Path(str(p)).name.lower())

            if fname and fname in declared_names:
                score += 100

            # 2. Architecture match
            if arch:
                if arch == card.target_architecture or arch in card.gguf_architectures:
                    score += 50
                elif arch == "flux" and card.target_architecture.startswith("flux"):
                    score += 20
                elif "kandinsky" in arch and card.family == "kandinsky":
                    score += 45

            # 3. Folder/filename SR disambiguation (e.g. Qwen-Image-2.1-SR vs base)
            if score > 0:
                is_sr_hint = any(
                    tok in f"{dname} {fname}"
                    for tok in ("-sr", "_sr", "imagesr", "detailscale", "seedvr")
                )
                if is_sr_hint and card.pipeline == "super_resolution":
                    score += 25
                elif not is_sr_hint and card.pipeline != "super_resolution":
                    score += 10

                if (
                    pref_engine
                    and pref_engine != "unknown"
                    and card.engine == pref_engine
                ):
                    score += 15

            if score > best_score:
                best_score = score
                best_card = card

        return best_card if best_score >= 45 else None


def load_registry(
    extra_dirs: Iterable[str | Path] = (),
    *,
    include_defaults: bool = True,
) -> ModelCardRegistry:
    """Build a :class:`ModelCardRegistry` from default + extra directories."""

    registry = ModelCardRegistry()
    if include_defaults:
        for folder in default_card_directories():
            registry.add_directory(folder)
    for folder in extra_dirs:
        registry.add_directory(folder)
    return registry

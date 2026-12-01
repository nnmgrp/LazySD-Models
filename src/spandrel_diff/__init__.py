"""Zero-dependency diffusion model cards, GGUF probe and folder sniffer."""

from .gguf import GgufError, GgufInfo, read_gguf_header
from .registry import ModelCardRegistry, default_card_directories, load_registry
from .resolver import default_shared_directories, resolve_model
from .sniffer import SniffResult, detect_quant, maybe_lift_directory, sniff_path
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

__version__ = "0.1.0"

__all__ = [
    "ComponentFiles",
    "EngineKind",
    "GgufError",
    "GgufInfo",
    "InferenceDefaults",
    "InputMode",
    "MissingComponent",
    "ModelCard",
    "ModelCardRegistry",
    "ModelLayout",
    "ResolvedDiffusionModel",
    "SniffResult",
    "__version__",
    "default_card_directories",
    "default_shared_directories",
    "detect_quant",
    "load_registry",
    "maybe_lift_directory",
    "read_gguf_header",
    "resolve_model",
    "sniff_path",
]

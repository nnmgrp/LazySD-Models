"""Header-only GGUF v2/v3 metadata reader (zero tensor payload reads)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

_GGUF_UINT8 = 0
_GGUF_INT8 = 1
_GGUF_UINT16 = 2
_GGUF_INT16 = 3
_GGUF_UINT32 = 4
_GGUF_INT32 = 5
_GGUF_FLOAT32 = 6
_GGUF_BOOL = 7
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_UINT64 = 10
_GGUF_INT64 = 11
_GGUF_FLOAT64 = 12

_FIXED_SIZES = {
    _GGUF_UINT8: 1,
    _GGUF_INT8: 1,
    _GGUF_UINT16: 2,
    _GGUF_INT16: 2,
    _GGUF_UINT32: 4,
    _GGUF_INT32: 4,
    _GGUF_FLOAT32: 4,
    _GGUF_BOOL: 1,
    _GGUF_UINT64: 8,
    _GGUF_INT64: 8,
    _GGUF_FLOAT64: 8,
}

_ARCH_KEY = "general.architecture"
_NAME_KEY = "general.name"

MAX_STRING_BYTES = 16 * 1024 * 1024
MAX_ARRAY_ITEMS = 50_000_000
MAX_PAIRS = 10_000_000


class GgufError(ValueError):
    """Raised when a file is not a valid GGUF v2/v3 header."""


@dataclass(frozen=True)
class GgufInfo:
    version: int
    architecture: str | None
    name: str | None
    tensor_count: int
    metadata_kv_count: int
    file_size: int


class _Reader:
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self.offset = 0

    def read(self, size: int) -> bytes:
        if size < 0:
            raise GgufError("negative read size")
        data = self._stream.read(size)
        if len(data) != size:
            raise GgufError(
                f"truncated GGUF header at offset {self.offset}: "
                f"wanted {size} bytes, got {len(data)}"
            )
        self.offset += size
        return data

    def seek(self, size: int) -> None:
        if size < 0:
            raise GgufError("negative skip size")
        self._stream.seek(size, 1)
        self.offset += size

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self, *, keep: bool) -> str | None:
        length = self.u64()
        if length > MAX_STRING_BYTES:
            raise GgufError(
                f"GGUF string of {length} bytes at offset {self.offset} exceeds "
                f"the {MAX_STRING_BYTES}-byte metadata limit"
            )
        if not keep:
            self.seek(length)
            return None
        raw = self.read(length)
        return raw.decode("utf-8", errors="replace")


def _skip_value(reader: _Reader, value_type: int, *, depth: int = 0) -> None:
    if depth > 8:
        raise GgufError("GGUF metadata array nesting is too deep")

    fixed = _FIXED_SIZES.get(value_type)
    if fixed is not None:
        reader.seek(fixed)
        return

    if value_type == _GGUF_STRING:
        reader.string(keep=False)
        return

    if value_type == _GGUF_ARRAY:
        item_type = reader.u32()
        count = reader.u64()
        if count > MAX_ARRAY_ITEMS:
            raise GgufError(f"GGUF array with {count} items is too large")
        item_fixed = _FIXED_SIZES.get(item_type)
        if item_fixed is not None:
            if count * item_fixed > 0x7FFF_FFFF_FFFF:
                raise GgufError("GGUF array byte size overflow")
            reader.seek(count * item_fixed)
            return
        for _ in range(count):
            _skip_value(reader, item_type, depth=depth + 1)
        return

    raise GgufError(f"unknown GGUF metadata value type {value_type}")


def _read_string_value(reader: _Reader, value_type: int) -> str | None:
    if value_type != _GGUF_STRING:
        _skip_value(reader, value_type)
        return None
    return reader.string(keep=True)


def read_gguf_header(path: str | Path) -> GgufInfo:
    """Read only the GGUF header and key metadata of ``path``."""

    path = Path(path)
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        raise GgufError(f"cannot stat GGUF file {path}: {exc}") from exc

    try:
        with path.open("rb") as stream:
            reader = _Reader(stream)
            if reader.read(4) != GGUF_MAGIC:
                raise GgufError(f"{path} is not a GGUF file (bad magic)")
            version = reader.u32()
            if version not in SUPPORTED_VERSIONS:
                raise GgufError(
                    f"unsupported GGUF version {version} in {path}; "
                    f"only v2 and v3 are supported"
                )
            tensor_count = reader.u64()
            kv_count = reader.u64()
            if kv_count > MAX_PAIRS:
                raise GgufError(f"GGUF metadata has too many pairs ({kv_count})")

            architecture: str | None = None
            name: str | None = None
            for _ in range(kv_count):
                key = reader.string(keep=True)
                value_type = reader.u32()
                if key == _ARCH_KEY:
                    architecture = _read_string_value(reader, value_type)
                elif key == _NAME_KEY:
                    name = _read_string_value(reader, value_type)
                else:
                    _skip_value(reader, value_type)
    except OSError as exc:
        raise GgufError(f"cannot read GGUF file {path}: {exc}") from exc

    return GgufInfo(
        version=version,
        architecture=architecture,
        name=name,
        tensor_count=tensor_count,
        metadata_kv_count=kv_count,
        file_size=file_size,
    )

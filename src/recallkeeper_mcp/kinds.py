from __future__ import annotations

from typing import Literal, get_args

MemoryKind = Literal["fact", "decision", "preference", "rule", "event"]

MEMORY_KINDS: tuple[MemoryKind, ...] = get_args(MemoryKind)


def parse_kind(value: str) -> MemoryKind:
    if value not in MEMORY_KINDS:
        raise ValueError(f"Invalid kind {value!r}; expected one of {', '.join(MEMORY_KINDS)}")
    return value

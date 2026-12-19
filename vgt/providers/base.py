"""Provider registry shared by the LLM, image and TTS stages."""
from __future__ import annotations

from typing import Any, Callable, Dict


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


_REGISTRY: Dict[str, Dict[str, Callable[[Dict[str, Any]], Any]]] = {
    "llm": {},
    "images": {},
    "tts": {},
}


def register(kind: str, name: str, factory: Callable[[Dict[str, Any]], Any]) -> None:
    if kind not in _REGISTRY:
        raise ProviderError(f"unknown provider kind: {kind}")
    _REGISTRY[kind][name] = factory


def available(kind: str) -> list[str]:
    return sorted(_REGISTRY.get(kind, {}))


def get_provider(kind: str, cfg: Dict[str, Any]):
    cfg = cfg or {}
    name = str(cfg.get("provider") or "stub")
    table = _REGISTRY.get(kind) or {}
    if name not in table:
        raise ProviderError(
            f"unknown {kind} provider {name!r}; available: {', '.join(sorted(table))}"
        )
    return table[name](cfg)

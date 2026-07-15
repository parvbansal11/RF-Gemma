"""Reasoners: smoke (CPU), local-transformers Gemma, and Unsloth-served Gemma."""

from typing import Any

from rf_gemma.reasoners.base import Reasoner
from rf_gemma.reasoners.smoke import SmokeReasoner
from rf_gemma.reasoners.gemma import GemmaReasoner
from rf_gemma.reasoners.unsloth_gemma import UnslothGemmaReasoner

__all__ = [
    "Reasoner",
    "SmokeReasoner",
    "GemmaReasoner",
    "UnslothGemmaReasoner",
    "try_make_reasoner",
]


def try_make_reasoner(kind: str = "smoke", **kwargs: Any) -> Reasoner:
    """Factory. kind ∈ {smoke, unsloth, gemma}.

    ``unsloth`` is the GPU hero path (local Unsloth Studio server). It probes the
    server on construction and falls back to the CPU smoke reasoner if the server
    is unreachable (unless ``strict=True`` is passed).
    """
    kind = (kind or "smoke").lower()
    if kind in {"unsloth", "unsloth_gemma", "gemma4", "gpu"}:
        return UnslothGemmaReasoner(**kwargs)
    if kind == "gemma":
        return GemmaReasoner(**kwargs)
    return SmokeReasoner()

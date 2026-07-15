"""Real Gemma 4 reasoner over a local Unsloth Studio OpenAI-compatible server.

This is the GPU hero path. Unsloth Studio serves ``unsloth/gemma-4-12B-it-qat-GGUF``
(a vision-language model) at ``http://127.0.0.1:8888`` with an OpenAI-compatible
``/v1/chat/completions`` endpoint. CSI spectrograms (and optional non-RGB ablation
renders) are sent as ``image_url`` data URIs; the RF card is sent as text. The
server returns ``reasoning_content`` separately, which we capture only for the
demo trace and never treat as the answer.

Server quirks handled (verified against Unsloth Studio 2026.7.x):
  * models must be explicitly loaded via ``POST /v1/load`` before inference;
  * thinking is controlled by BOTH a top-level ``enable_thinking`` and
    ``chat_template_kwargs.enable_thinking`` (the two serving layers differ);
  * responses (and stream deltas) carry ``reasoning_content`` alongside
    ``content`` — content is the only field surfaced as the judgment.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

import requests

from rf_gemma.control.modes import SYSTEM_POLICY
from rf_gemma.reasoners.base import Reasoner
from rf_gemma.reasoners.smoke import SmokeReasoner
from rf_gemma.schemas import AblationTrack, Judgment, Mode, Policy, ScenePack

DEFAULT_BASE_URL = os.environ.get("RF_GEMMA_BASE_URL", "http://127.0.0.1:8888/v1")
DEFAULT_MODEL = os.environ.get("RF_GEMMA_MODEL", "unsloth/gemma-4-12B-it-qat-GGUF")
# The Unsloth Studio server issues a per-install API key. Export it locally:
#   export RF_GEMMA_API_KEY="sk-unsloth-..."
# It is intentionally NOT committed. The placeholder will 401 until you set it.
DEFAULT_API_KEY = os.environ.get("RF_GEMMA_API_KEY", "set-RF_GEMMA_API_KEY-env-var")

# Strict output contract mirrors rf_gemma.schemas.Judgment (Part D.2).
_JSON_INSTRUCTION = (
    "Respond with ONLY a single JSON object, no prose, no markdown fences, "
    "with EXACTLY these keys:\n"
    '  "situation": string  — pose + activity in plain language\n'
    '  "action_hypothesis": string — your single best guess of the movement\n'
    '  "alternatives": array of strings — other plausible movements, ranked\n'
    '  "confidence": number in [0,1]\n'
    '  "policy": one of "suppress" | "log" | "escalate"\n'
    '  "evidence": array of strings — cite the RF patterns you used\n'
    '  "thinking": string — one short line of reasoning'
)


class UnslothGemmaReasoner(Reasoner):
    """Vision-language Gemma 4 judgment via a local Unsloth Studio server."""

    name = "unsloth_gemma"

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str = DEFAULT_API_KEY,
        enable_thinking: bool = False,
        max_tokens: int = 640,
        temperature: float = 0.2,
        timeout: float = 600.0,
        auto_load: bool = True,
        strict: bool = False,
        max_images: int = 4,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.strict = strict  # if True, raise instead of falling back to smoke
        self.max_images = max_images
        self._load_error: str | None = None
        self._session = requests.Session()
        self._session.headers.update(
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        )
        self.last_raw: dict[str, Any] | None = None
        if auto_load:
            try:
                self.ensure_loaded()
            except Exception as e:  # noqa: BLE001 — availability is probed, not fatal
                self._load_error = str(e)

    # ------------------------------------------------------------------ setup
    def _get(self, path: str) -> requests.Response:
        return self._session.get(f"{self.base_url}{path}", timeout=30)

    def _post(self, path: str, payload: dict, timeout: float | None = None) -> requests.Response:
        return self._session.post(
            f"{self.base_url}{path}", json=payload, timeout=timeout or self.timeout
        )

    def status(self) -> dict[str, Any]:
        r = self._get("/status")
        r.raise_for_status()
        return r.json()

    def ensure_loaded(self, retries: int = 3) -> dict[str, Any]:
        """Load the target model into the server if it is not already active.

        Retries transient failures (e.g. a 401 while the local Studio is briefly
        re-authenticating) instead of latching unavailable on a one-time blip.
        """
        import time as _time

        last: Exception | None = None
        for attempt in range(retries):
            try:
                st = self.status()
                loaded = set(st.get("loaded") or [])
                if self.model in loaded and st.get("active_model") == self.model:
                    self._load_error = None
                    return st
                r = self._post("/load", {"model_path": self.model})
                r.raise_for_status()
                info = r.json()
                if info.get("status") not in {"loaded", "already_loaded"} and not info.get("model"):
                    raise RuntimeError(f"unexpected /v1/load response: {info}")
                if not info.get("is_vision", True):
                    raise RuntimeError(f"model {self.model} is not a vision model")
                self._load_error = None
                return info
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt < retries - 1:
                    _time.sleep(1.5)
        raise last if last else RuntimeError("ensure_loaded failed")

    @property
    def available(self) -> bool:
        if self._load_error is not None:
            try:
                self.ensure_loaded(retries=2)
            except Exception as e:  # noqa: BLE001
                self._load_error = str(e)
        return self._load_error is None

    # -------------------------------------------------------------- inference
    def _build_messages(
        self, pack: ScenePack, mode: Mode, prompt: str, track: AblationTrack
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": f"{prompt}\n\n{_JSON_INSTRUCTION}"}]
        for img_path in pack.hero_image_paths(track)[: max(0, self.max_images)]:
            content.append(
                {"type": "image_url", "image_url": {"url": _data_uri(img_path)}}
            )
        # CARD_ONLY track deliberately sends no images (integrity: prove multimodality).
        return [
            {"role": "system", "content": SYSTEM_POLICY},
            {"role": "user", "content": content},
        ]

    def judge(
        self,
        pack: ScenePack,
        mode: Mode,
        prompt: str,
        track: AblationTrack = AblationTrack.HERO,
    ) -> Judgment:
        if not self.available:
            if self.strict:
                raise RuntimeError(f"Unsloth Gemma unavailable: {self._load_error}")
            fb = SmokeReasoner().judge(pack, mode, prompt, track)
            fb.thinking = f"[unsloth unavailable: {self._load_error}] " + fb.thinking
            return fb

        payload = {
            "model": self.model,
            "messages": self._build_messages(pack, mode, prompt, track),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "enable_thinking": self.enable_thinking,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        try:
            r = self._post("/chat/completions", payload)
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # noqa: BLE001
            if self.strict:
                raise
            fb = SmokeReasoner().judge(pack, mode, prompt, track)
            fb.thinking = f"[unsloth request failed: {e}] " + fb.thinking
            return fb

        self.last_raw = data
        msg = (data.get("choices") or [{}])[0].get("message", {})
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        return _parse_judgment(content, mode, reasoning, track)

    def judge_from_images(
        self, image_paths: list[str], mode: Mode, prompt: str, track: AblationTrack = AblationTrack.HERO
    ) -> Judgment:
        """Judge from an explicit list of images (temporal strips / skeleton strips)."""
        if not self.available:
            raise RuntimeError(f"Unsloth Gemma unavailable: {self._load_error}")
        content: list[dict[str, Any]] = [{"type": "text", "text": f"{prompt}\n\n{_JSON_INSTRUCTION}"}]
        for p in image_paths[: max(1, self.max_images)]:
            content.append({"type": "image_url", "image_url": {"url": _data_uri(p)}})
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_POLICY},
                {"role": "user", "content": content},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "enable_thinking": self.enable_thinking,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        r = self._post("/chat/completions", payload)
        r.raise_for_status()
        data = r.json()
        self.last_raw = data
        msg = (data.get("choices") or [{}])[0].get("message", {})
        return _parse_judgment(msg.get("content") or "", mode, msg.get("reasoning_content") or "", track)

    def chat_text(self, system: str, user: str, max_tokens: int = 200) -> str:
        """Plain text→text call (used by the eval cross-check judge; no images)."""
        if not self.available:
            raise RuntimeError(f"Unsloth Gemma unavailable: {self._load_error}")
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": 0.0,
            "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False},
        }
        r = self._post("/chat/completions", payload)
        r.raise_for_status()
        return (r.json().get("choices") or [{}])[0].get("message", {}).get("content") or ""


def _data_uri(path: str | Path) -> str:
    p = Path(path)
    b64 = base64.b64encode(p.read_bytes()).decode()
    ext = p.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
    return f"data:image/{mime};base64,{b64}"


def _extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    # Strip ```json ... ``` fences if present.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        m = re.search(r"\{.*\}", text, flags=re.S)
        candidate = m.group(0) if m else None
    if candidate is None:
        return None
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _coerce_policy(value: Any) -> Policy:
    s = str(value or "").strip().lower()
    for p in Policy:
        if p.value in s:
            return p
    return Policy.LOG


def _coerce_conf(value: Any) -> float:
    try:
        c = float(value)
    except Exception:  # noqa: BLE001
        return 0.4
    return max(0.0, min(1.0, c))


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(x) for x in value]


def _parse_judgment(
    content: str, mode: Mode, reasoning: str, track: AblationTrack
) -> Judgment:
    data = _extract_json(content)
    if data is not None:
        thinking = str(data.get("thinking", "")).strip()
        if reasoning:
            thinking = (thinking + "\n" + reasoning).strip() if thinking else reasoning
        return Judgment(
            situation=str(data.get("situation") or content[:240] or "no situation"),
            alternatives=_as_str_list(data.get("alternatives")),
            confidence=_coerce_conf(data.get("confidence", 0.4)),
            policy=_coerce_policy(data.get("policy")),
            evidence=_as_str_list(data.get("evidence")) + [f"track={track.value}"],
            thinking=thinking or "parsed_json",
            mode=mode,
            action_hypothesis=(str(data["action_hypothesis"]) if data.get("action_hypothesis") else None),
        )
    # Unparseable — degrade to a cautious LOG rather than inventing structure.
    return Judgment(
        situation=(content[:400] or "No parseable judgment from model"),
        alternatives=[],
        confidence=0.3,
        policy=Policy.LOG,
        evidence=["raw_text_fallback", f"track={track.value}"],
        thinking=(reasoning or "parse_fallback")[:600],
        mode=mode,
    )

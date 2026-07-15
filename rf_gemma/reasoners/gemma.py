"""Optional real Gemma 4 reasoner. Falls back cleanly if model unavailable."""

from __future__ import annotations

import json
import re
from typing import Any

from rf_gemma.reasoners.base import Reasoner
from rf_gemma.reasoners.smoke import SmokeReasoner
from rf_gemma.schemas import AblationTrack, Judgment, Mode, Policy, ScenePack


class GemmaReasoner(Reasoner):
    name = "gemma"

    def __init__(self, model_id: str = "google/gemma-4-12b-it", device: str = "cpu"):
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None
        self._load_error: str | None = None
        try:
            self._init_model()
        except Exception as e:  # noqa: BLE001 — optional path
            self._load_error = str(e)

    def _init_model(self) -> None:
        # Lazy import — heavy deps
        from transformers import AutoProcessor, AutoModelForCausalLM
        import torch

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.float32,
            device_map=None,
        )
        self._model.to(self.device)
        self._model.eval()

    @property
    def available(self) -> bool:
        return self._model is not None and self._processor is not None

    def judge(
        self,
        pack: ScenePack,
        mode: Mode,
        prompt: str,
        track: AblationTrack = AblationTrack.HERO,
    ) -> Judgment:
        if not self.available:
            # Hard fallback keeps E2E alive on CPU without weights
            fb = SmokeReasoner().judge(pack, mode, prompt, track)
            fb.thinking = f"[gemma unavailable: {self._load_error}] " + fb.thinking
            return fb

        from PIL import Image
        import torch

        images = []
        for p in pack.hero_image_paths(track):
            images.append(Image.open(p).convert("RGB"))
        # Minimal generate — exact API may vary by Gemma 4 release; keep guarded
        inputs = self._processor(text=prompt, images=images or None, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=256)
        text = self._processor.batch_decode(out, skip_special_tokens=True)[0]
        return _parse_judgment(text, mode)


def _parse_judgment(text: str, mode: Mode) -> Judgment:
    # Try JSON block
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            data: dict[str, Any] = json.loads(m.group(0))
            return Judgment(
                situation=str(data.get("situation", text[:240])),
                alternatives=list(data.get("alternatives") or []),
                confidence=float(data.get("confidence", 0.4)),
                policy=Policy(str(data.get("policy", "log"))),
                evidence=list(data.get("evidence") or []),
                thinking=str(data.get("thinking", "")),
                mode=mode,
                action_hypothesis=data.get("action_hypothesis"),
            )
        except Exception:  # noqa: BLE001
            pass
    return Judgment(
        situation=text[:400] or "No parseable judgment",
        alternatives=[],
        confidence=0.3,
        policy=Policy.LOG,
        evidence=["raw_text"],
        thinking="parse_fallback",
        mode=mode,
    )


def try_make_reasoner(kind: str = "smoke", **kwargs: Any) -> Reasoner:
    if kind == "gemma":
        return GemmaReasoner(**kwargs)
    return SmokeReasoner()

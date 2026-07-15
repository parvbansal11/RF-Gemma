"""Real forced-choice action recognition eval (Part E Phase 3/8: "forced 27-way").

This is a *measurement* prompt, distinct from the open-language hero path. Gemma
sees ONLY the CSI spectrogram (no labels, no card text with the answer) and must
pick one action from the protocol's candidate list by its letter. We then compute
top-1 accuracy against the ground-truth action folder. Chance level is 1/N so the
report always states it for honest framing.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rf_gemma.actions import action_description
from rf_gemma.data.mmfi_loader import MMFiSequence
from rf_gemma.reasoners.unsloth_gemma import UnslothGemmaReasoner, _data_uri

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _candidate_block(candidates: list[str]) -> tuple[str, dict[str, str]]:
    lines, mapping = [], {}
    for i, act in enumerate(candidates):
        # allow >26 by using AA, AB, ... but protocols are <=27; extend safely
        letter = _LETTERS[i] if i < 26 else _LETTERS[i // 26 - 1] + _LETTERS[i % 26]
        lines.append(f"{letter}) {action_description(act)}")
        mapping[letter] = act
    return "\n".join(lines), mapping


def _parse_choice(text: str, mapping: dict[str, str]) -> str | None:
    if not text:
        return None
    # Prefer an explicit "answer: X" or leading letter followed by ) or .
    m = re.search(r"\b([A-Z]{1,2})\b\s*[\).:\-]", text.strip())
    if m and m.group(1) in mapping:
        return mapping[m.group(1)]
    for tok in re.findall(r"[A-Z]{1,2}", text):
        if tok in mapping:
            return mapping[tok]
    return None


def classify_sequence(
    reasoner: UnslothGemmaReasoner,
    seq: MMFiSequence,
    spec_path: str | Path,
    candidates: list[str],
    max_tokens: int = 24,
) -> dict[str, Any]:
    block, mapping = _candidate_block(candidates)
    prompt = (
        "You are given a WiFi CSI amplitude heatmap (3 stacked antenna bands, "
        "y=subcarrier, x=time). It captures one person performing ONE action. "
        "Pick the single most likely action from this list and answer with ONLY "
        "its letter.\n\n" + block + "\n\nAnswer with one letter:"
    )
    payload = {
        "model": reasoner.model,
        "messages": [
            {"role": "system", "content": "You are an RF action classifier. Reply with one letter only."},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _data_uri(spec_path)}},
            ]},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = reasoner._post("/chat/completions", payload)
    r.raise_for_status()
    content = (r.json().get("choices") or [{}])[0].get("message", {}).get("content") or ""
    pred = _parse_choice(content, mapping)
    return {
        "id": f"{seq.scene}/{seq.subject}/{seq.action}",
        "true": seq.action,
        "pred": pred,
        "correct": bool(pred == seq.action),
        "raw": content.strip()[:40],
    }


def forced_choice_eval(results: list[dict[str, Any]], n_candidates: int) -> dict[str, Any]:
    n = len(results)
    correct = sum(1 for r in results if r["correct"])
    parsed = sum(1 for r in results if r["pred"] is not None)
    return {
        "n": n,
        "top1_accuracy": correct / n if n else 0.0,
        "chance_level": 1.0 / n_candidates if n_candidates else 0.0,
        "n_candidates": n_candidates,
        "parse_rate": parsed / n if n else 0.0,
        "results": results,
    }

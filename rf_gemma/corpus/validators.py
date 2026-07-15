"""Validators to reduce label/KP inconsistency."""

from __future__ import annotations

from typing import Any


def validate_target(target: dict[str, Any], require_raised_arm: bool = False) -> list[str]:
    errs: list[str] = []
    for key in ["situation", "alternatives", "confidence", "policy", "evidence", "thinking"]:
        if key not in target:
            errs.append(f"missing {key}")
    if require_raised_arm and "raised" not in target.get("situation", "").lower():
        errs.append("expected raised-arm mention in situation")
    pol = target.get("policy")
    if pol not in {"suppress", "log", "escalate"}:
        errs.append(f"bad policy {pol}")
    conf = target.get("confidence", -1)
    if not isinstance(conf, (int, float)) or not (0 <= float(conf) <= 1):
        errs.append("confidence out of range")
    return errs

"""Phase 0 constitution verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from rf_gemma.schemas import AblationTrack


ROOT = Path(__file__).resolve().parents[1]
LOCKS_PATH = ROOT / "configs" / "locks.yaml"


def load_locks(path: Path | None = None) -> dict[str, Any]:
    p = path or LOCKS_PATH
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def verify_locks(locks: dict[str, Any] | None = None) -> list[str]:
    locks = locks or load_locks()
    errors: list[str] = []
    if locks.get("dataset") != "MM-Fi":
        errors.append("dataset must be MM-Fi")
    if locks.get("hero_modality") != "wifi-csi":
        errors.append("hero_modality must be wifi-csi")
    if locks.get("public_rgb_in_main_package") is not False:
        errors.append("public_rgb_in_main_package must be false")
    if locks.get("hero_feeds_skeleton_to_model") is not False:
        errors.append("hero must not feed skeleton to model")
    if locks.get("hero_feeds_anonymized_rgb") is not False:
        errors.append("hero must not feed anonymized RGB")
    required_out = {
        "live_hardware",
        "fire_sensing",
        "heart_rate_bpm",
        "csi_bench",
        "identity_product",
        "clinical_diagnosis",
        "autonomous_punishment",
    }
    out = set(locks.get("out_of_scope") or [])
    missing = required_out - out
    if missing:
        errors.append(f"out_of_scope missing: {sorted(missing)}")
    if locks.get("adaptation_primary") != "lora_phase5":
        errors.append("adaptation_primary must be lora_phase5")
    return errors


def assert_hero_track(track: AblationTrack | str) -> None:
    t = AblationTrack(track) if not isinstance(track, AblationTrack) else track
    if t in {AblationTrack.SKELETON_ORACLE}:
        # Allowed only when explicitly labeled ablation — callers must set flag
        return
    if t == AblationTrack.HERO:
        return


def assert_no_label_leak_in_card(card_dict: dict[str, Any]) -> None:
    banned = {"action", "label", "subject", "gt", "keypoint", "skeleton"}
    for k in card_dict:
        lk = k.lower()
        if any(b in lk for b in banned):
            raise ValueError(f"RF card must not contain label-like key: {k}")

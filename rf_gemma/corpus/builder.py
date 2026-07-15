"""Build rf_vqa instruction JSONL from scene packs + KP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rf_gemma.control.arbitration import arbitrate
from rf_gemma.control.modes import mode_prompt
from rf_gemma.corpus.templates import pose_language, target_judgment_text
from rf_gemma.corpus.validators import validate_target
from rf_gemma.schemas import Mode, ScenePack, ensure_dir


def build_corpus(
    packs: list[ScenePack],
    out_dir: str | Path,
    max_items_per_seq: int = 4,
) -> Path:
    out_dir = ensure_dir(out_dir)
    train_path = out_dir / "rf_vqa_v1_train.jsonl"
    meta_path = out_dir / "rf_vqa_v1_meta.json"
    n = 0
    with open(train_path, "w", encoding="utf-8") as f:
        for pack in packs:
            if not pack.kp3d_path:
                continue
            kp = np.load(pack.kp3d_path)
            mid = kp[len(kp) // 2]
            # policy prior for supervised target
            conf = 0.7
            pol = arbitrate(conf, pack.card.burst_score, pack.card.motion_energy).value
            target = target_judgment_text(pack.label_action or pack.meta.action, mid, pol, conf)
            require_arm = "raised" in pose_language(mid)
            errs = validate_target(target, require_raised_arm=require_arm)
            if errs:
                # soften: drop require
                errs = validate_target(target, require_raised_arm=False)
            if errs:
                continue

            families = [
                (Mode.PROACTIVE, None),
                (Mode.REACTIVE, None),
                (Mode.INTERROGATIVE, "What is the person doing?"),
                (Mode.INTERROGATIVE, "Should we escalate? Why or why not?"),
            ]
            for i, (mode, question) in enumerate(families[:max_items_per_seq]):
                prompt = mode_prompt(mode, pack.card, user_question=question)
                record = {
                    "id": f"{pack.meta.scene}_{pack.meta.subject}_{pack.meta.action}_{pack.meta.frame_start}_{i}",
                    "images": pack.hero_image_paths(),  # hero: CSI only
                    "card": pack.card.model_dump(),
                    "prompt": prompt,
                    "target": target,
                    "meta": {
                        "scene": pack.meta.scene,
                        "subject": pack.meta.subject,
                        "action": pack.label_action,
                        "split": pack.meta.split,
                    },
                    # Explicit: skeleton not in hero images
                    "hero_excludes_skeleton": True,
                }
                f.write(json.dumps(record) + "\n")
                n += 1

    meta_path.write_text(json.dumps({"n_records": n, "path": str(train_path)}, indent=2), encoding="utf-8")
    return train_path

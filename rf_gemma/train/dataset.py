"""JSONL dataset for LoRA SFT."""

from __future__ import annotations

import json
from pathlib import Path

# NOTE: intentionally torch-free. torch's DataLoader accepts any map-style object
# implementing __len__/__getitem__, so we avoid importing torch here — that keeps
# the whole rf_gemma package importable on machines without the heavy LoRA stack.


class RFVQAJsonl:
    def __init__(self, path: str | Path, tokenizer, max_len: int = 128):
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.rows: list[dict] = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        target = row["target"]
        answer = (
            f"situation: {target['situation']}\n"
            f"policy: {target['policy']}\n"
            f"confidence: {target['confidence']}\n"
            f"hypothesis: {target.get('action_hypothesis', '')}"
        )
        # Text-only smoke: image paths recorded but tiny-gpt2 is text LM
        text = row["prompt"] + "\n\n" + answer
        toks = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = toks["input_ids"][0]
        labels = input_ids.clone()
        return {
            "input_ids": input_ids,
            "attention_mask": toks["attention_mask"][0],
            "labels": labels,
            "n_images": len(row.get("images") or []),
            "hero_excludes_skeleton": bool(row.get("hero_excludes_skeleton", True)),
        }

"""Phase 5 LoRA SFT — full recipe with CPU 1-step smoke using tiny-gpt2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rf_gemma.schemas import ensure_dir
from rf_gemma.train.dataset import RFVQAJsonl


def run_lora_sft(
    corpus_jsonl: str | Path,
    save_dir: str | Path,
    base_model: str = "sshleifer/tiny-gpt2",
    rank: int = 8,
    alpha: int = 16,
    lr: float = 2e-4,
    max_steps: int = 1,
    max_seq_len: int = 128,
    device: str = "cpu",
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    save_dir = ensure_dir(save_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model)
    # tiny-gpt2 modules
    target_modules = ["c_attn"]
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora)
    model.to(device)
    model.train()

    ds = RFVQAJsonl(corpus_jsonl, tokenizer, max_len=max_seq_len)
    if len(ds) == 0:
        raise RuntimeError("empty corpus for LoRA")
    # Assert hero corpus does not claim skeleton inputs
    assert ds[0]["hero_excludes_skeleton"] is True

    loader = DataLoader(ds, batch_size=1, shuffle=True)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)

    losses: list[float] = []
    step = 0
    for batch in loader:
        if step >= max_steps:
            break
        opt.zero_grad()
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device),
        )
        loss = out.loss
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        step += 1

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    report = {
        "base_model": base_model,
        "rank": rank,
        "alpha": alpha,
        "steps": step,
        "losses": losses,
        "save_dir": str(save_dir),
        "device": device,
        "note": "CPU smoke uses tiny-gpt2; swap base_model to Gemma 4 for full Phase 5.",
    }
    (save_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

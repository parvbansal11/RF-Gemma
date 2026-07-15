# Deepest Implementation TODO — MM-Fi × Gemma 4 E2E

Mirror of Parts A–J. Every file that must exist is listed.

## STEP 1 — Spec lock
- [x] `docs/MMFI_GEMMA4_E2E_TECHNICAL_REPORT.md`
- [x] `TODO.md` (this file)
- [x] `README.md`
- [x] `configs/locks.yaml`
- [x] `configs/default.yaml`
- [x] `configs/smoke.yaml`
- [x] `configs/lora.yaml`
- [x] `requirements.txt`
- [x] `pyproject.toml`

## STEP 2 — Package core
- [x] `rf_gemma/__init__.py`
- [x] `rf_gemma/actions.py`
- [x] `rf_gemma/schemas.py`
- [x] `rf_gemma/phase0_locks.py`

## STEP 3 — Phase 1 data
- [x] `rf_gemma/data/__init__.py`
- [x] `rf_gemma/data/mmfi_loader.py`
- [x] `rf_gemma/data/synthetic.py`
- [x] `rf_gemma/data/splits.py`
- [x] `scripts/01_prepare_synthetic_mmfi.py`

## STEP 4 — Phase 2 scene builder
- [x] `rf_gemma/scene/__init__.py`
- [x] `rf_gemma/scene/spectrogram.py`
- [x] `rf_gemma/scene/rf_card.py`
- [x] `rf_gemma/scene/skeleton3d.py`
- [x] `rf_gemma/scene/rf_video.py`
- [x] `rf_gemma/scene/projectors.py`
- [x] `rf_gemma/scene/builder.py`
- [x] `scripts/02_build_scenes.py`

## STEP 5 — Control plane
- [x] `rf_gemma/control/__init__.py`
- [x] `rf_gemma/control/triggers.py`
- [x] `rf_gemma/control/arbitration.py`
- [x] `rf_gemma/control/modes.py`

## STEP 6 — Reasoners
- [x] `rf_gemma/reasoners/__init__.py`
- [x] `rf_gemma/reasoners/base.py`
- [x] `rf_gemma/reasoners/smoke.py`
- [x] `rf_gemma/reasoners/gemma.py`
- [x] `scripts/03_zero_shot_probe.py`

## STEP 7 — Phase 4 corpus
- [x] `rf_gemma/corpus/__init__.py`
- [x] `rf_gemma/corpus/templates.py`
- [x] `rf_gemma/corpus/validators.py`
- [x] `rf_gemma/corpus/builder.py`
- [x] `scripts/04_build_corpus.py`

## STEP 8 — Phase 5 LoRA
- [x] `rf_gemma/train/__init__.py`
- [x] `rf_gemma/train/dataset.py`
- [x] `rf_gemma/train/lora_sft.py`
- [x] `scripts/05_train_lora.py`

## STEP 9 — Phase 6 eval
- [x] `rf_gemma/eval/__init__.py`
- [x] `rf_gemma/eval/metrics.py`
- [x] `rf_gemma/eval/ablations.py`
- [x] `rf_gemma/eval/harness.py`
- [x] `scripts/06_eval.py`

## STEP 10 — Phase 7 demo
- [x] `rf_gemma/demo/__init__.py`
- [x] `rf_gemma/demo/timeline.py`
- [x] `rf_gemma/demo/app.py`
- [x] `scripts/07_demo.py`

## STEP 11 — Runtime + Phase 8/9
- [x] `rf_gemma/pipeline/__init__.py`
- [x] `rf_gemma/pipeline/runtime.py`
- [x] `rf_gemma/pipeline/e2e.py`
- [x] `scripts/00_verify_locks.py`
- [x] `scripts/08_metrics_report.py`
- [x] `scripts/09_stretch_stubs.py`
- [x] `scripts/run_smoke_e2e.py`

## STEP 12 — Tests (CPU smoke through Part J)
- [x] `tests/test_phase0_locks.py`
- [x] `tests/test_mmfi_loader.py`
- [x] `tests/test_scene_builder.py`
- [x] `tests/test_control_plane.py`
- [x] `tests/test_reasoner_contract.py`
- [x] `tests/test_corpus.py`
- [x] `tests/test_lora_smoke.py`
- [x] `tests/test_eval_ablations.py`
- [x] `tests/test_demo_timeline.py`
- [x] `tests/test_smoke_e2e.py`
- [x] `tests/conftest.py`

## Verified CPU smoke
- [x] `python scripts/run_smoke_e2e.py` → status OK, phases 0–9
- [x] `pytest tests/ -q` → 10 passed

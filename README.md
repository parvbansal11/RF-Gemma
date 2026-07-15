# RF-Gemma Body Reasoner

Private, camera-free activity monitoring on WiFi. The system reads ambient WiFi
channel-state information (CSI) from the MM-Fi dataset, extracts motion physics
from the signal, and uses a local Gemma 4 model to describe what is happening and
decide when a person should be notified. It reduces alarm fatigue by handling
routine movement automatically and surfacing only atypical events for review.

Dataset: MM-Fi (NeurIPS 2023), CC BY-NC 4.0. Research and demonstration use only.

## What it does

- **Physics-forward perception.** Real signal processing over CSI amplitude and
  phase produces an interpretable physics card (Doppler intensity, radial
  velocity sign, envelope shape, onset timing, periodicity, transients).
- **Vision-language reasoning.** A local Gemma 4 12B model reads a temporal CSI
  strip plus the physics card and returns a structured judgment: situation,
  action hypothesis, alternatives, confidence, cited evidence, and a policy.
- **Explainable arbitration.** A calibrated layer maps the reasoning to
  suppress, log, or escalate. Escalation is reserved for the abrupt, high
  intensity, downward signature and is a hypothesis for human review.
- **Audit, not leakage.** 3D ground-truth keypoints are used only for
  verification and are never provided to the model.

## Architecture

```
MM-Fi CSI (.mat, amplitude + phase)
  -> physics extraction (rf_gemma/scene/physics.py)
  -> temporal CSI strip render (rf_gemma/scene/spectrogram.py)
  -> control plane: proactive / reactive / interrogative (rf_gemma/control)
  -> Gemma 4 vision judgment (rf_gemma/reasoners/unsloth_gemma.py)
  -> arbitration: suppress / log / escalate (rf_gemma/control/arbitration.py)
  -> dual alarm timeline + report / demo UI (rf_gemma/demo)
  -> 3D keypoints for audit only (rf_gemma/scene/skeleton3d.py)
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Model serving: a local Unsloth Studio instance serving
`unsloth/gemma-4-12B-it-qat-GGUF` on `127.0.0.1:8888`. Export your server key
(it is not committed):

```bash
export RF_GEMMA_API_KEY="sk-unsloth-..."
```

Dataset: place the MM-Fi environment directory (for example `E01`) outside the
repository and pass its parent path with `--mmfi-root`. Raw data is never
committed (see `.gitignore`).

## Run

```bash
pytest tests/ -q                              # unit tests (CPU)
python scripts/12_real_e2e_unsloth.py         # end-to-end report on real data
python scripts/13_build_demo_site.py          # build the interactive demo site
```

## Repository layout

```
rf_gemma/
  data/       MM-Fi loader (amp+phase), official splits, synthetic twin
  scene/      physics extractor, temporal strip, skeleton points, projectors
  control/    modes, triggers, arbitration
  reasoners/  Unsloth Gemma (hero), CPU smoke, local Transformers
  eval/       forced-choice, metrics, ablations, harness
  demo/       interactive site, report UI, dual timeline
scripts/      numbered pipeline stages (00-13)
tests/        unit tests
docs/         technical report
```

## Honest scope

WiFi activity sensing is coarse; the value is explainable reasoning and alert
triage, not millimetre pose accuracy. Frozen Gemma provides a zero-shot baseline;
fine-tuning is out of scope for this build. Escalations are hypotheses for human
review, not automated actions. This is not a medical device.

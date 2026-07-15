<div align="center">

<img src="docs/media/banner.gif" alt="Live 3D replay of real MM-Fi 17-keypoint motion in three monitored rooms" width="920"/>

# RF-Gemma

### The WiFi in your walls can see. We taught it to explain itself.

**Camera-free body sensing from WiFi channel state information, reasoned over by Gemma 4, with physics it can cite and alerts it can justify.**

[**Live Demo**](https://parvbansal11.github.io/RF-Gemma/) · [Monitoring Station](https://parvbansal11.github.io/RF-Gemma/#/station) · [Technical Report](https://parvbansal11.github.io/RF-Gemma/#/technical) · [Quickstart](#quickstart-runs-on-the-bundled-sample) · [Design Spec](docs/MMFI_GEMMA4_E2E_TECHNICAL_REPORT.md)

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Gemma%204-12B%20QAT%20vision-2563EB)
![Dataset](https://img.shields.io/badge/MM--Fi-NeurIPS%202023-0F172A)
![Data License](https://img.shields.io/badge/data-CC%20BY--NC%204.0-64748B)
![Tests](https://img.shields.io/badge/tests-8%20passed-166534)

</div>

---

No cameras. No wearables. No pose labels fed to the model. A person moves through a room and the WiFi channel ripples; we turn that ripple into physics a vision-language model can actually reason about, and it answers in plain language with evidence, confidence, and a policy: **suppress**, **log**, or **escalate**.

Every number, quote, and pixel below comes from a real evaluation run on the real MM-Fi dataset with a real local Gemma 4 12B. Nothing is mocked, nothing is hardcoded.

## The replay is real

Ground-truth 17-keypoint motion from MM-Fi, animated live in the dashboard. It is the audit panel: the model never sees it on the camera-free path.

| Master Bedroom · stretching | Hall · mark time | Kids' Room · squat |
|:---:|:---:|:---:|
| <img src="docs/media/replay_master_bedroom.gif" width="270"/> | <img src="docs/media/replay_hall.gif" width="270"/> | <img src="docs/media/replay_kids_room.gif" width="270"/> |

## What one run proved

| | Result | Meaning |
|---|---|---|
| **Alarm reduction** | **100%** (6 raw energy alarms, 0 reasoned escalations) | A dumb threshold cried wolf six times; the reasoner stayed calm on benign motion |
| **Integrity** | **Verified** (reading changed: true, policy changed: true) | Swap the real CSI for noise and the judgment collapses from 0.65 to 0.45 confidence, so it is reading the signal, not hallucinating |
| **KP cross-check** | **1.00 agreement** on the squat room | A separate judge compared WiFi-only Gemma against a body-tracking reference it never saw: motion level, direction, and rhythm all matched |
| **Action ID (frozen)** | 17% top-1 vs 4% chance, 27-way | Honest zero-shot baseline, no LoRA yet; fine-grained action naming is the fine-tune phase |

The integrity check, verbatim from the run:

> **Real CSI** (LOG, 0.65): "The subject is engaged in a rhythmic, sustained body movement with moderate intensity, likely a repetitive upper-body or trunk motion."
>
> **Noise instead of CSI** (SUPPRESS, 0.45): "The subject is currently stationary or in a static pose with high ambient signal noise."

## How it works

```mermaid
flowchart LR
    A["MM-Fi replay<br/>CSI amp + phase<br/>3x114x10 per frame"] --> B["RF Scene Builder<br/>physics card + temporal strip<br/>(doppler, velocity sign, cadence,<br/>envelope, transients)"]
    B --> C{"Rolling buffer<br/>control plane"}
    C -->|"every k windows"| P["Proactive"]
    C -->|"doppler transition"| R["Reactive"]
    C -->|"human question"| I["Interrogative"]
    P --> G["Gemma 4 12B vision<br/>local Unsloth Studio"]
    R --> G
    I --> G
    G --> J["Structured judgment<br/>situation, alternatives, confidence,<br/>evidence, reasoning trace"]
    J --> K["Arbitration<br/>suppress / log / escalate"]
    K --> UI["Dashboard<br/>+ 3D KP replay (audit only)"]
```

The trick that makes a frozen VLM useful here: **do the perception in signal processing, let the model do the reasoning.** Raw CSI spectrograms are unreadable to a zero-shot model. Antenna-pair conjugate phase, however, yields a doppler measurement that cleanly separates motion intensity, and the model reasons over those numbers the way a person reads instruments.

Real physics cards from the three rooms:

| Room | doppler | velocity sign | envelope | what Gemma concluded |
|---|---|---|---|---|
| Master Bedroom | 0.66 | -0.05 | sustained | rhythmic sustained trunk motion, LOG |
| Hall | 0.67 | +0.36 | spike | quick forward reach toward sensor, LOG |
| Kids' Room | 0.80 | -0.44 | sustained | rhythmic downward motion (true answer: squat), LOG |

## Three modes, one buffer

The control plane streams CSI through a rolling window buffer and only calls the model when a mode fires:

- **Proactive**, a periodic status check: *"A sudden, high-intensity forward-reaching or stepping motion occurring at the very beginning of the observation window."* (LOG, 0.72)
- **Reactive**, fired by the largest doppler transition in the buffer: *"A person is performing a brief, non-rhythmic reaching motion or a slight shift in posture toward the sensor."* (LOG, 0.68)
- **Interrogative**, a human asks and the model answers from evidence: *"A quick reach or lean forward."* (LOG, 0.65)

Each mode is also judged on a timestamped keypoint-frame strip as a clearly labelled **oracle upper bound**, never mixed into the camera-free claim.

## The dashboard

A white-and-blue monitoring station: floor-plan room tiles with live mini replays, per-room reasoning with physics chips, an alarm-fatigue timeline, and the integrity panel. Family view on the surface, engineering truth one click down.

| | |
|:---:|:---:|
| <img src="docs/media/01_landing.png" alt="Landing page with live 3D replay"/> | <img src="docs/media/02_station.png" alt="Monitoring station room tiles"/> |
| <img src="docs/media/03_room_reasoning.png" alt="Room detail with Gemma reasoning"/> | <img src="docs/media/04_timeline_integrity.png" alt="Alarm fatigue timeline and integrity check"/> |

## Quickstart (runs on the bundled sample)

Two real MM-Fi sequences ship in [`sample_data/`](sample_data/) (CC BY-NC 4.0, attributed), so the pipeline runs from a bare clone:

```bash
git clone https://github.com/parvbansal11/RF-Gemma.git && cd RF-Gemma
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# CPU end-to-end on the bundled sample, no GPU or server needed
python scripts/12_real_e2e_unsloth.py --mmfi-root sample_data --reasoner smoke

# tests
pytest tests/ -q
```

For real Gemma judgments, run [Unsloth Studio](https://unsloth.ai) locally serving `unsloth/gemma-4-12B-it-qat-GGUF` on `127.0.0.1:8888`, then:

```bash
export RF_GEMMA_API_KEY="sk-unsloth-..."   # your local Studio key, never committed
python scripts/12_real_e2e_unsloth.py --mmfi-root sample_data --reasoner unsloth
```

Full dataset: download MM-Fi from the [official toolbox](https://github.com/ybhbingo/MMFi_dataset) and point `--mmfi-root` at its parent directory. Rebuild the website with `scripts/13_build_site_data.py` (real model run) then `scripts/15_prepare_site_assets.py` and `scripts/14_build_site.py`.

## Repo tour

```
rf_gemma/
  data/         MM-Fi loader (amp + phase), official splits (subject-disjoint)
  scene/        physics extraction, temporal strips, 3D KP renders
  control/      rolling buffer, proactive/reactive/interrogative, arbitration
  reasoners/    Unsloth Gemma 4 vision client + CPU smoke reasoner
  eval/         forced-choice, KP cross-check judge, integrity ablations
scripts/        numbered pipeline stages (00 locks ... 15 site assets)
sample_data/    2 real MM-Fi sequences (CC BY-NC 4.0) so it runs out of the box
docs/           live site (GitHub Pages) + media + full design spec
```

## Honest scope, on purpose

- WiFi CSI to pose is coarse; MM-Fi's own paper ranks WiFi below LiDAR and RGB for pose estimation. The value here is open-language reasoning plus semantic arbitration, not millimetre accuracy.
- **Escalate is a hypothesis for human review, never an autonomous action.** This is not a medical device.
- Frozen zero-shot Gemma cannot finely name 27 WiFi actions (17% vs 4% chance). That is exactly what the deferred LoRA phase is for, and we report it rather than hide it.
- Negative result we kept: antenna asymmetry does not resolve left vs right (co-located antennas), so we never sell that signal.
- MM-Fi covers daily and rehab actions only: no fire, no heart rate, no live capture.
- Ground-truth keypoints are audit and evaluation only. The camera-free path never sees them, enforced by a no-leak assertion in the scene builder.

## Roadmap

Phase 5 LoRA on KP-grounded instruction pairs (the action-ID unlock) · cross-environment stress tests (E02 to E04) · Gemma 4 E4B for the on-device story · calibration curves for escalate precision.

## License and citation

Code: MIT. Bundled data excerpt and the MM-Fi dataset: **CC BY-NC 4.0** (non-commercial, attribution), see [`sample_data/README.md`](sample_data/README.md).

```bibtex
@inproceedings{yang2023mmfi,
  title={MM-Fi: Multi-Modal Non-Intrusive 4D Human Dataset for Versatile Wireless Sensing},
  author={Yang, Jianfei and Huang, He and Zhou, Yunjiao and Chen, Xinyan and Xu, Yuecong and Yuan, Shenghai and Zou, Han and Lu, Chris Xiaoxuan and Xie, Lihua},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks},
  year={2023}
}
```

<div align="center">
<sub>Built as a research demo. Real dataset, real model, real judgments, honestly reported.</sub>
</div>

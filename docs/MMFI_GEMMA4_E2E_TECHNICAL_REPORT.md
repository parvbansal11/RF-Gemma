# MM-Fi × Gemma 4  
## End-to-End Technical Report  
### Privacy-preserving multimodal RF body reasoning with explainable alert arbitration

**Status:** Design lock based on verified MM-Fi public release facts  
**Dataset:** MM-Fi only (NeurIPS 2023)  
**Model family:** Gemma 4 (multimodal + thinking; prefer 12B Unified or E4B for edge narrative)  
**Hardware for demo:** None required (offline replay)

---

# Part A — Problem, thesis, and non-goals

## A.1 Problem

Traditional safety / care monitoring suffers from **alarm fatigue**: passive, high-noise triggers without semantic context. Two structural failures:

1. **Cloud + cameras** → latency, privacy risk, face-bearing video leaving the edge  
2. **Black-box pattern matching** → class scores without forensic, reasoned verification  

## A.2 Thesis

> Turn public MM-Fi **WiFi CSI** into multimodal RF scenes for **Gemma 4**, reason about human pose/action in open language under **proactive / reactive / interrogative** control, gate notifications through a **semantic alert arbitration** layer (suppress / log / escalate), and verify visually with **3D 17-keypoint** ground truth — **without** using subject RGB as the hero inference path.

## A.3 Non-goals (explicit)

| Out of scope | Why |
|--------------|-----|
| Live WiFi AP / ESP32 capture | Demo is software replay |
| Fire / smoke sensing | Not in MM-Fi |
| Heart-rate BPM | Not in MM-Fi |
| CSI-Bench fall/fan/breath | Different dataset; single-dataset lock |
| Identity as a product | Privacy / ethics |
| Claiming raw public RGB in main download | Officially withheld |
| Clinical diagnosis / autonomous punishment | Escalate = hypothesis + human review |

---

# Part B — Dataset reality (verified)

## B.1 Scale

| Item | Value |
|------|------:|
| Subjects | 40 |
| Environments | 4 (`E01`–`E04`) |
| Actions | 27 (`A01`–`A27`) |
| Sequences | 1080 |
| Frames / sequence | 297 (~10 Hz, ~30 s) |
| Total frames | ~320.76k |
| License | CC BY-NC 4.0 |

**Downloads:** Google Drive / Baidu (main, four parts) + optional separate anonymized RGB (Ali Cloud / form).  
**Toolbox:** [ybhbingo/MMFi_dataset](https://github.com/ybhbingo/MMFi_dataset)

## B.2 What is in the MAIN public package (easy)

Under `E*/S*/A*/`:

| Path | Actual content | Format | Loader |
|------|----------------|--------|--------|
| `wifi-csi/` | CSI **amplitude** `CSIamp` | `frameXXX.mat` ~3×114×10 | `input_wifi-csi` |
| `depth/` | Depth maps (→ meters) | `frameXXX.png` 640×480 | `input_depth` |
| `lidar/` | Point cloud (x,y,z) | `frameXXX.bin` | `input_lidar` |
| `mmwave/` | Points (x,y,z,d,I) | `frameXXX.bin` | `input_mmwave` |
| `rgb/` | **2D KP only** (not photos) | `frameXXX.npy` 17×2 | `input_rgb` |
| `infra1/`, `infra2/` | **2D KP only** | `frameXXX.npy` 17×2 | `input_infra*` |
| `ground_truth.npy` | **3D KP GT** 17×3 over sequence | `.npy` | `output` |
| Action | Folder `Axx` | metadata | `action` |
| Temporal segments | `.csv` in dataset dir | ranges | **manual** (not in loader) |

**Official fact:** raw `rgb` / `infra1` / `infra2` **images are not in the main public release**; keypoints are substituted.

## B.3 Separate / not easy

| Item | Status |
|------|--------|
| Anonymized RGB (face blur) | Separate zip/form — camera path |
| Dense pose / 3D position cubes | Claimed in paper; **no loader/format** |
| Calibration extrinsics files | Not documented as released |
| Fire, HR, fall labels | Absent |

## B.4 Pose: 2D vs 3D

- **2D:** 17×2 in `rgb`/`infra*` folders  
- **3D:** triangulated + optimized GT in `ground_truth.npy` (paper: HRNet-w48 → triangulate → refine; README says ResNet-48 — naming conflict)  
- **Demo visual lock:** animate **3D skeletons** so motion (depth, twist, lunge) is visible  

## B.5 Action list (semantic vocabulary)

Daily (protocol 1): A02–A05, A13–A14, A17–A23, A27  
Rehab (protocol 2): A01, A06–A12, A15–A16, A24–A26  
All = protocol 3  

---

# Part C — System definition

## C.1 Product name (internal)

**RF-Gemma Body Reasoner** — MM-Fi replay → multimodal CSI scenes → Gemma 4 → structured judgment + alert policy → 3D KP forensic panel.

## C.2 Architecture

```
MM-Fi sequence
    │
    ├─► RF Scene Builder
    │     CSI → spectrogram image(s) + optional RF video strip
    │     RF card JSON (stats, no leaked labels)
    │     optional: depth / mmWave / LiDAR projected frames (ablation)
    │     3D skeleton render from ground_truth (AUDIT ONLY)
    │
    ├─► Control plane
    │     Proactive tick | Reactive trigger | Interrogative Q
    │     Alert Arbitration (suppress | log | escalate)
    │
    └─► Gemma 4 (thinking)
          Hero inputs: CSI vision + RF card + policy text
          Outputs: situation, alternatives, confidence, policy, evidence
                │
                ▼
          UI: CSI | Gemma trace | 3D KP truth | dual alarm timeline
```

## C.3 Interaction modes

| Mode | Trigger | Role |
|------|---------|------|
| **Proactive** | Every *k* frames | Continuous semantic status; default **suppress** |
| **Reactive** | RF Δenergy / transition | Auto triage: benign vs atypical → policy |
| **Interrogative** | Human (or forensic auto-ask) | “What / why / confirm?” |
| **Arbitration** | Wraps all modes | Maps reasoning → **suppress / log / escalate** (anti–alarm-fatigue) |

## C.4 Public-safety integration (honest)

Not “detect all emergencies.”  
**Semantic triage + explainable escalation** on human motion from RF, with sparse alerts vs energy spam — privacy-native, on-device-capable, auditable.

## C.5 Multimodal input policy

| Track | Gemma inputs | Purpose |
|-------|--------------|---------|
| **Hero** | CSI spectrogram video/frames + RF card | Privacy claim |
| **Ablation A** | Hero + depth frames | Non-RGB fusion |
| **Ablation B** | Hero + mmWave/LiDAR projections | Wireless fusion |
| **Ablation C** | Hero + skeleton video | Upper bound (must label as oracle) |
| **Ablation D** | Anonymized RGB (if obtained) | Camera baseline — **not** privacy hero |
| **Integrity** | Wrong CSI / shuffled RF video / card-only | Prove multimodality |

**Hard rule:** hero inference never feeds `ground_truth` or skeleton as the answer.

---

# Part D — Technical pipeline (data → model → UI)

## D.1 RF Scene Builder

**Per window** (e.g. 10–30 CSI frames @ dataset rate, or full 297 for sequence demos):

1. Load `CSIamp` via official loader (NaN fill + optional re-render without their min-max if you want stable viz)  
2. Build **spectrogram / time×subcarrier heatmap** PNG(s)  
3. Build **RF video**: ordered spectrogram frames or scrolling strip  
4. Compute **RF card** (examples): motion energy, Δenergy, spectral flatness, short-time variance, burst score  
5. Render **3D skeleton** from `ground_truth.npy` for UI/eval only  
6. Optional: depth colormap video; mmWave/LiDAR scatter projections  

**Output pack:**

```
scenes/E0x/Sxx/Axx/f###/
  csi_spec.png | csi_strip.mp4
  card.json
  skeleton3d.mp4          # audit
  meta.json               # scene, subject, action, split — labels for train/eval files only
  kp3d.npy                # hidden from Gemma hero path
```

## D.2 Gemma I/O contract

**System policy (reactive/proactive example):**

> You are an RF body monitor. Use only provided CSI evidence (+ optional non-RGB sensors if present). Describe pose, hypothesize action, list alternatives, confidence, and policy ∈ {suppress, log, escalate}. Cite RF evidence. Do not invent limbs unsupported by evidence. Escalate is a hypothesis for human review.

**Structured output fields:**

1. `situation` — pose + activity language  
2. `alternatives` — ranked  
3. `confidence` — 0–1 or calibrated bins  
4. `policy` — suppress | log | escalate  
5. `evidence` — bullet refs to RF patterns  
6. `thinking` — shown in demo  

## D.3 Alert arbitration rules (MM-Fi-honest)

| Policy | When |
|--------|------|
| **suppress** | High confidence match to benign daily/rehab; stable RF |
| **log** | Ambiguous (L/R twist, partial), medium confidence |
| **escalate** | High burst + poor match to expected action family + unstable aftermath — **hypothesis only** |

**Demo mic drop:** dual timeline — energy-threshold alarms (dense) vs reasoned escalations (sparse).

## D.4 UI (visual credibility)

- Left: CSI / RF video (input)  
- Center: Gemma thinking + policy chip  
- Right: **animated 3D 17 KP** (truth)  
- Bottom: alarm fatigue contrast timeline  
- Optional panel: depth or mmWave ablation  

---

# Part E — Phased execution plan  
### (every phase, with the LoRA phase called out)

---

## Phase 0 — Constitution & locks  
**Goal:** Freeze claims so engineering doesn’t drift.  
**Deliverables:** This report as spec; I/O schema; non-goals list; hero vs ablation matrix.  
**Exit:** Written lock: MM-Fi only; CSI-hero; 3D KP verify; four control modes; no fire/HR.

---

## Phase 1 — Environment & data acquisition  
**Goal:** Reproducible local MM-Fi.  
**Work:**

- Download Drive/Baidu four parts; verify tree `E*/S*/A*/{wifi-csi,depth,lidar,mmwave,rgb,infra1,infra2,ground_truth.npy}`  
- Install toolbox deps; run `make_dataset` smoke test for `wifi-csi`, `depth`, GT  
- Record disk size, missing files, empty `frame*` skips (loader already skips size-0)  
- Decide splits: start `random_split`; plan `cross_subject_split` / `cross_scene_split` for hard eval  

**Exit:** One script loads CSI + GT + action for any `(E,S,A,frame)`.

---

## Phase 2 — RF Scene Builder (critical quality gate)  
**Goal:** Make CSI *legible* to a vision-language model.  
**Work:**

- Spectrogram design (colormap, clipping, per-link vs stacked antennas)  
- Temporal RF video encoding  
- RF card feature set v1  
- 3D skeleton renderer (matplotlib/Three.js) synced to frame index  
- Optional depth / mmWave / LiDAR projectors  

**Exit:** Side-by-side human check: for 20 actions, RF video “looks different” in ways that correlate with 3D motion.  
**If this fails, do not fine-tune yet.**

---

## Phase 3 — Zero-shot Gemma ceiling (no LoRA yet)  
**Goal:** Measure what frozen Gemma 4 already gets from RF images.  
**Work:**

- Prompt library (pose describe, action hypothesize, policy, temporal change)  
- Run on held-out subjects  
- Score: action paraphrase / forced 27-way; pose checklist vs 3D KP; policy sanity  

**Exit:** Baseline numbers + failure gallery (what RF renders Gemma cannot read).  
**Decision:** If near chance → iterate Phase 2. If partial signal → proceed to instruction data.

---

## Phase 4 — Instruction corpus (KP-grounded language)  
**Goal:** Build train/val targets without leaking GT into inputs.  
**Work:**

- Templates from **3D KP geometry** + action name → natural language  
- Families: pose, action, temporal, discriminate L/R, abstain, policy  
- Semi-automatic rewrite + validators (must mention raised arm if KP says so, etc.)  
- Human gold subset for eval (e.g. 500–2000 items)  
- Store as chat/instruction JSONL: `{csi_images|video, card, messages}` / `{target}`  

**Exit:** Versioned dataset `rf_vqa_v1` with train/val/test by subject or scene.

---

## Phase 5 — ★ LoRA adaptation (THE fine-tune phase) ★  

**Goal:** Teach Gemma to map **CSI multimodal inputs → KP-grounded reasoning + policy**, without full-model cost and while preserving general ability.

### E.5.1 Why LoRA here (not earlier, not only later)

| Stage | Full FT | LoRA | Frozen |
|-------|---------|------|--------|
| Phase 3 probe | — | — | ✓ |
| Domain shift CSI→language | Heavy | **✓ best ROI** | Weak |
| On-device / 12B story | Hard | **✓** | ✓ but weaker task skill |
| Risk of catastrophic forgetting | High | **Lower** | None |

**LoRA is the primary adaptation method for this project.**

### E.5.2 What to LoRA-tune

**Recommended base:** Gemma 4 **12B Unified** (native image/video; encoder-free story; thinking)  
**Edge alternate:** E4B if the demo must stress on-device memory  

**Trainable modules (typical):**

- LoRA on attention (Q/K/V/O) and MLP projections in the **decoder LLM**  
- If the stack exposes vision projector / early multimodal adapters: include light LoRA there **only if** CSI domain gap is large after LLM-only LoRA  
- Keep vision backbone frozen first (if separate encoder exists on non-Unified variants); on **Unified**, follow that model’s recommended multimodal LoRA recipe (same weights see image patches)

**Do not LoRA on:** labels injected as text shortcuts, skeleton images in the hero train split.

### E.5.3 Training objective

Supervised instruction tuning (SFT):

- Input: CSI image(s)/RF video + RF card + mode prompt  
- Target: structured answer (situation…policy) + optional short thinking  
- Optional multi-task mix: 70% open describe, 20% action force, 10% policy/arbitration  

**Loss:** standard next-token CE on assistant tokens only.

### E.5.4 Hyperparameter starting point (to tune empirically)

| Knob | Starting point |
|------|----------------|
| Rank *r* | 16–64 (start **32**) |
| α | 2r (e.g. 64) |
| Dropout | 0.05–0.1 |
| LR | 1e-4 – 2e-4 (LoRA) |
| Epochs | 1–3 on full instruction set |
| Batch | as VRAM allows + grad accum |
| Sequence | images at mid token budget (balance detail vs cost) |
| Precision | bf16 / QLoRA 4-bit if VRAM-bound |

### E.5.5 Data splits for LoRA (must)

- **Train subjects ≠ test subjects** (cross_subject) for the credibility claim  
- Hold out at least one **environment** for a cross_scene stress test  
- Never train on anonymized RGB in the hero LoRA run  

### E.5.6 LoRA deliverables

- Adapter weights (`lora_rf_gemma_v1`)  
- Merge recipe or runtime adapter load  
- Train log: loss curves, val RF-VQA score vs Phase 3 baseline  
- Negative: wrong-CSI eval must remain broken (no label memorization)

### E.5.7 Optional LoRA stage 5b (only if needed)

**Policy-focused LoRA** or continued SFT on arbitration-heavy pairs if escalate precision is poor.  
Still LoRA — not a second full model.

### E.5.8 What is *not* the LoRA phase

- Phase 2 rendering fixes  
- Phase 7 UI  
- Training a separate CSI→KP CNN (optional specialist; not required for Gemma hero)

---

## Phase 6 — Hardening & ablations  

**Goal:** Make claims falsifiable.  
**Work:**

- Cross-subject / cross-scene numbers  
- Integrity: wrong spectrogram, card-only, shuffled RF video  
- Fusion ablations: +depth, +mmWave, +LiDAR, +skeleton-oracle  
- Calibration: confidence vs correctness; escalate precision (alarm fatigue metric)  
- Latency on target GPU/NPU for on-device narrative  

**Exit:** Ablation table + “energy alarms vs reasoned escalations” count on fixed replay.

---

## Phase 7 — Demo system  

**Goal:** Judge-visible end-to-end.  
**Work:**

- Replay player over MM-Fi sequences  
- Proactive / reactive / interrogative UX  
- Arbitration chips + dual timeline  
- 3D KP sync  
- One-click integrity ablation  

**Scripted beats:**

1. Benign rehab → suppress (energy would spam)  
2. Clear action → language matches 3D skeleton  
3. Confusable L/R → log + alternatives  
4. Reactive spike → reasoned triage  
5. Interrogative “why no alarm?”  
6. Wrong CSI → collapse  

---

## Phase 8 — Evaluation report & release hygiene  

**Metrics:**

| Axis | Metric |
|------|--------|
| Action | Top-1 / paraphrase accuracy |
| Pose language | Checklist vs 3D KP (arms, torso, stance) |
| Open RF-VQA | Rubric / judge on gold set |
| Alarm fatigue | Escalations / window vs energy baseline |
| Integrity | Δ score under wrong CSI |
| Efficiency | Tokens/s, VRAM, adapter size |

**Artifacts:** adapters, scene builder, eval scripts, report — respect **CC BY-NC** on MM-Fi (no commercial relicensing of data).

---

## Phase 9 — Stretch (optional, after core)

- QLoRA → smaller edge deployment  
- Tool-calling agent over RF windows  
- Temporal segment CSV for finer reactive boundaries  
- Separate paper on CSI→language vs CSI→KP regression  
- **Not:** fire, HR, CSI-Bench merge unless a v2 project  

---

# Part F — Where LoRA sits in the stack (clarity diagram)

```
Phase 0–2   Data + renders          →  no learning
Phase 3     Frozen Gemma            →  baseline
Phase 4     Instruction JSONL       →  no weight update yet
Phase 5     ★ LoRA SFT on Gemma ★   →  ONLY primary weight adaptation
Phase 5b    Optional policy LoRA    →  still adapters
Phase 6–8   Eval, demo, report      →  frozen adapters (+ decode settings)
```

**Specialist CNNs** (optional CSI→action) may be trained with normal full FT — that is **not** the Gemma LoRA phase and must not replace the multimodal reasoning claim.

---

# Part G — End-to-end data flow (runtime)

```
MM-Fi frame t
  → CSI mat → spectrogram (+ RF video buffer)
  → card.json
  → trigger?
        proactive: every k
        reactive: Δenergy / segment boundary
        interrogative: user text
  → Gemma4(+LoRA): images/video + card + policy
  → structured JSON
  → arbitration finalize
  → UI update + optional notify
  → forensic: show GT 3D KP for same t
```

---

# Part H — Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Bad spectrograms → LoRA memorizes actions from card leakage | Strip labels from cards; integrity ablations |
| WiFi pose is coarse (paper: WiFi HPE weaker than LiDAR/RGB) | Sell **language + policy**, not mm-level MPJPE SOTA |
| Alarm-fatigue story overclaims “emergencies” | Escalate = hypothesis; MM-Fi = daily/rehab |
| Using anonymized RGB in hero | Breaks privacy narrative — ablation only |
| Cross-subject collapse (common in WiFi) | Report honestly; few-shot CSI examples as stretch |
| CC BY-NC | Non-commercial research/demo framing |

---

# Part I — Locked decisions summary

| Decision | Lock |
|----------|------|
| Dataset | **MM-Fi only** |
| Hero sense | **WiFi CSI** → image/video + RF card |
| Easy extra sensors | Depth, mmWave, LiDAR (ablations) |
| Pose verify | **3D 17 KP** animation |
| Public RGB | **Not** in main package; keypoints instead |
| Model | **Gemma 4** multimodal + thinking |
| Adaptation | **LoRA in Phase 5** (core learning step) |
| Modes | Proactive, reactive, interrogative + arbitration |
| Demo | Replay + dual alarm timeline + 3D truth |
| Out | Fire, HR, live hardware, identity, CSI-Bench |

---

# Part J — Closing statement

You have a single, credible, public dataset (**MM-Fi**) whose easy contents are **CSI, depth, LiDAR, mmWave, 2D KP streams, 3D pose GT, and 27 actions** — not subject RGB in the main dump. The system converts CSI into Gemma-native vision, reasons with thinking under proactive/reactive/interrogative control, and reduces alarm noise via semantic arbitration, with **3D keypoints** as forensic proof.  

**Learning happens once, cleanly: Phase 5 LoRA SFT** on KP-grounded RF instruction data, after renders (Phase 2) and zero-shot baselines (Phase 3) prove the signal exists. Everything after that is hardening, demo, and honest evaluation.

That is the full end-to-end quality report — problem through phases, dataset truth, technical contracts, and the exact LoRA phase.

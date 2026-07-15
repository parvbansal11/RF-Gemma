"""Build the interactive product demo site from a REAL run on E01.

Produces one self-contained HTML file. Each moment (signal strip, physics card,
Gemma assessment, keypoints) is generated live by the running system on a
held-out subject, then embedded so the page replays the flow offline.

Usage:
  python scripts/13_build_demo_site.py --subject S02
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.control.arbitration import energy_alarm, finalize_policy  # noqa: E402
from rf_gemma.control.modes import mode_prompt  # noqa: E402
from rf_gemma.data.mmfi_loader import MMFiSequence  # noqa: E402
from rf_gemma.demo.site import render_demo_site  # noqa: E402
from rf_gemma.reasoners import try_make_reasoner  # noqa: E402
from rf_gemma.scene.builder import SceneBuilder  # noqa: E402
from rf_gemma.schemas import Mode  # noqa: E402

# A representative session in one room: a person is mostly at rest, with
# occasional movement. For each action we sample rest -> movement -> rest windows
# so the stream reflects real density (quiet most of the time, motion in bursts).
SESSION_ACTIONS = ["A02", "A06", "A12", "A22", "A26", "A27"]


def strip_b64(path: str, size=(760, 150)) -> str:
    img = Image.open(path).convert("RGB").resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def kp_2d(gt_frame: np.ndarray) -> list[list[float]]:
    """Project GT (17,3) to normalised 2D (x right, y down with head at top)."""
    x = gt_frame[:, 0]
    hy = -gt_frame[:, 1]  # height up
    nx = (x - x.min()) / (np.ptp(x) + 1e-6)
    ny = 1.0 - (hy - hy.min()) / (np.ptp(hy) + 1e-6)  # 0 = top
    return [[float(a), float(b)] for a, b in zip(nx, ny)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmfi-root", default="/Users/parvbansal/Downloads/GOOGLE HACK")
    ap.add_argument("--subject", default="S02")
    ap.add_argument("--window", type=int, default=40)
    ap.add_argument("--model", default="unsloth/gemma-4-12B-it-qat-GGUF")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "demo_site" / "index.html"))
    args = ap.parse_args()

    out_dir = ROOT / "outputs" / "demo_site"
    builder = SceneBuilder(out_dir / "_scenes")
    reasoner = try_make_reasoner("unsloth", model=args.model, max_images=1, temperature=0.0)
    print(f"[reasoner] {reasoner.name} available={getattr(reasoner,'available',False)}")

    packs = []
    for act in SESSION_ACTIONS:
        seq = MMFiSequence(root=Path(args.mmfi_root), scene="E01", subject=args.subject, action=act)
        n = seq.n_frames()
        w = args.window
        # rest (start), movement (middle), rest (end)
        starts = [5, max(5, (n - w) // 2), max(5, n - w - 5)]
        for s in starts:
            pack = builder.build_window(seq, s, min(s + w, n),
                                        include_ablation_renders=False, build_strip=False)
            packs.append((act, seq, s, pack))

    energies = [p.card.motion_energy for _, _, _, p in packs]
    thr = float(np.median(energies))

    moments = []
    energy_alarms = escalations = suppressed = logged = 0
    inbox = []
    for k, (act, seq, s, pack) in enumerate(packs):
        ea = energy_alarm(pack.card, thr)
        mode = Mode.REACTIVE if ea else Mode.PROACTIVE
        j = finalize_policy(reasoner.judge(pack, mode, mode_prompt(mode, pack.card)), pack.card)
        gt_mid = seq.load_gt()[s + (args.window // 2)]
        moments.append({
            "t": (k + 1) * 4,
            "mode": mode.value,
            "strip": strip_b64(pack.csi_spec_path),
            "physics": {
                "doppler_energy": round(pack.card.doppler_energy or 0.0, 3),
                "velocity_sign": round(pack.card.velocity_sign or 0.0, 3),
                "envelope_shape": pack.card.envelope_shape or "flat",
                "onset_frac": round(pack.card.onset_frac or 0.0, 2),
                "periodicity": round(pack.card.periodicity or 0.0, 2),
                "transient_count": int(pack.card.transient_count or 0),
            },
            "situation": j.situation,
            "confidence": round(j.confidence, 2),
            "policy": j.policy.value,
            "evidence": j.evidence[:4],
            "kp": kp_2d(gt_mid),
            "energy_alarm": bool(ea),
        })
        energy_alarms += int(ea)
        if j.policy.value == "escalate":
            escalations += 1
            inbox.append({"title": f"t={(k+1)*4}s, Room A", "text": j.situation})
        elif j.policy.value == "log":
            logged += 1
        else:
            suppressed += 1
        print(f"  {act}: mode={mode.value} energy_alarm={ea} policy={j.policy.value} conf={j.confidence:.2f}")

    data = {
        "meta": {"title": "RF-Gemma Body Reasoner", "model": args.model,
                 "split": f"held-out subject {args.subject}"},
        "moments": moments,
        "summary": {"energy_alarms": energy_alarms, "escalations": escalations,
                    "logged": logged, "suppressed": suppressed},
        "inbox": inbox,
    }
    html = render_demo_site(data, args.out)
    print(f"\n[done] {len(moments)} moments · {energy_alarms} signal alarms -> "
          f"{escalations} escalations, {logged} logged, {suppressed} routine")
    print(f"  site: {html}")


if __name__ == "__main__":
    main()

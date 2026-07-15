"""Build site_data.json for the RF-Gemma product site — REAL data, no hardcoding.

Runs the rolling-buffer control plane (3 modes, hero CSI + skeleton oracle) on a
few real E01 sequences mapped to home 'rooms', plus the integrity ablation, the
KP cross-check, and the per-sequence eval table. Preserves the full technical
report (metrics / integrity / timeline / eval rows / footer) so the site's
Technical page loses no information. All images are base64-embedded so the site
is a self-contained single file.

Run:
  export RF_GEMMA_API_KEY="sk-unsloth-..."
  python scripts/13_build_site_data.py
"""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.actions import action_description, protocol_actions  # noqa: E402
from rf_gemma.control.arbitration import energy_alarm, finalize_policy  # noqa: E402
from rf_gemma.control.modes import mode_prompt  # noqa: E402
from rf_gemma.control.rolling import RollingBufferEngine  # noqa: E402
from rf_gemma.data.mmfi_loader import MMFiSequence  # noqa: E402
from rf_gemma.data.splits import make_official_splits  # noqa: E402
from rf_gemma.eval.cross_check import cross_check_eval, cross_check_one, kp_motion_reference  # noqa: E402
from rf_gemma.eval.forced_choice import classify_sequence, forced_choice_eval  # noqa: E402
from rf_gemma.eval.metrics import action_hit  # noqa: E402
from rf_gemma.reasoners import try_make_reasoner  # noqa: E402
from rf_gemma.scene.builder import SceneBuilder  # noqa: E402
from rf_gemma.schemas import AblationTrack, Mode  # noqa: E402

MMFI_ROOT = "/Users/parvbansal/Downloads/GOOGLE HACK"
OUT = ROOT / "outputs" / "site"

# Room → (subject, action). Chosen for variety; all REAL E01 sequences.
ROOMS = [
    {"id": "master_bedroom", "name": "Master Bedroom", "occupant": "Grandma", "subject": "S02", "action": "A01"},
    {"id": "hall",           "name": "Hall",           "occupant": "Grandpa", "subject": "S02", "action": "A06"},
    {"id": "kids_room",      "name": "Kids' Room",     "occupant": "Kids",    "subject": "S09", "action": "A12"},
]


def b64(path: str | None) -> str | None:
    if not path or not Path(path).exists():
        return None
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def embed_images(entry: dict) -> dict:
    entry = dict(entry)
    entry["csi_strip_img"] = b64(entry.pop("csi_strip", None))
    entry["skel_strip_img"] = b64(entry.pop("skel_strip", None))
    return entry


def worst_policy(modes: dict) -> str:
    order = {"suppress": 0, "log": 1, "escalate": 2}
    pols = [m["hero"]["policy"] for m in modes.values() if m.get("hero")]
    return max(pols, key=lambda p: order.get(p, 0)) if pols else "suppress"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reasoner = try_make_reasoner("unsloth", max_images=1, temperature=0.0)
    if not getattr(reasoner, "available", False):
        raise SystemExit(f"Unsloth Gemma unavailable: {getattr(reasoner,'_load_error',None)} "
                         f"(did you export RF_GEMMA_API_KEY?)")
    builder = SceneBuilder(OUT)
    engine = RollingBufferEngine(reasoner, window=40, stride=30, n_panels=5, skeleton_oracle=True)

    splits = make_official_splits(MMFI_ROOT, protocol="protocol3", split="cross_subject", seed=0)
    site: dict = {
        "generated_by": "scripts/13_build_site_data.py",
        "provenance": {
            "dataset": MMFI_ROOT, "split": splits.name, "protocol": "protocol3",
            "n_train": len(splits.train), "n_val": len(splits.val),
            "subject_disjoint": True, "split_note": splits.note,
            "model": reasoner.model, "reasoner": reasoner.name,
        },
        "rooms": [],
    }

    # ---------- per-room rolling analysis ----------
    for room in ROOMS:
        seq = MMFiSequence(root=Path(MMFI_ROOT), scene="E01", subject=room["subject"], action=room["action"])
        print(f"[room] {room['name']} = E01/{room['subject']}/{room['action']} ({action_description(room['action'])})")
        res = engine.run(seq, OUT / room["id"])
        modes = {name: embed_images(e) for name, e in res.modes.items()}
        # KP cross-check on the proactive hero situation (KP never entered the model input)
        kp = kp_motion_reference(seq.load_gt()[res.ticks[0].start:res.ticks[0].end])
        cc = cross_check_one(reasoner, res.modes["proactive"]["hero"]["situation"], kp)
        status = worst_policy(res.modes)
        site["rooms"].append({
            **room,
            "sequence": f"E01/{room['subject']}/{room['action']}",
            "true_action": action_description(room["action"]),
            "status": status,
            "energy_threshold": res.energy_threshold,
            "timeline": [{"t": t.t, "energy": t.energy, "doppler": t.doppler,
                          "energy_alarm": t.energy_alarm, "policy": t.policy} for t in res.ticks],
            "modes": modes,
            "cross_check": cc,
        })
        print(f"   status={status} cross_check={cc['consistent']}({cc['score']:.2f})")

    # ---------- shared eval: forced-choice + integrity + cross-check summary ----------
    candidates = protocol_actions("protocol3")
    val = splits.val
    eval_rows, fc_rows, cc_rows = [], [], []
    hits = 0
    n_eval = 6
    print(f"[eval] {n_eval} val sequences, {len(candidates)}-way forced choice + cross-check")
    for i, seq in enumerate(val[:n_eval]):
        n = seq.n_frames(); s = max(0, (n - 40) // 2)
        pack = builder.build_window(seq, s, min(s + 40, n), include_ablation_renders=(i == 0), build_strip=False)
        j = finalize_policy(reasoner.judge(pack, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, pack.card)), pack.card)
        hit = action_hit(j, seq.action); hits += int(hit)
        fc = classify_sequence(reasoner, seq, pack.csi_spec_path, candidates)
        fc_rows.append(fc)
        kp = kp_motion_reference(seq.load_gt()[s:min(s + 40, n)])
        cc = cross_check_one(reasoner, j.situation, kp); cc_rows.append(cc)
        eval_rows.append({
            "id": f"E01/{seq.subject}/{seq.action}", "true_action": seq.action,
            "true_desc": action_description(seq.action), "open_hit": bool(hit),
            "fc_pred": fc["pred"], "fc_correct": fc["correct"],
            "policy": j.policy.value, "confidence": j.confidence,
            "cross_check_score": cc["score"], "cross_check_consistent": cc["consistent"],
        })
        print(f"   [{i+1}/{n_eval}] {seq.subject}/{seq.action} fc={fc['pred']}({int(fc['correct'])}) cc={cc['score']:.2f} {j.policy.value}")

    # integrity ablation on first val sequence
    seq0 = val[0]; n0 = seq0.n_frames(); e0 = min(40, n0)
    ph = builder.build_window(seq0, 0, e0, include_ablation_renders=False, build_strip=False)
    pw = builder.build_window(seq0, 0, e0, wrong_csi=True, include_ablation_renders=False, build_strip=False)
    jh = reasoner.judge(ph, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, ph.card))
    jw = reasoner.judge(pw, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, pw.card), track=AblationTrack.WRONG_CSI)
    jc = reasoner.judge(ph, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, ph.card), track=AblationTrack.CARD_ONLY)

    fc_eval = forced_choice_eval(fc_rows, len(candidates))
    site["technical"] = {
        "metrics": {
            "alarm_reduction": None,  # filled per-room; global from hall timeline below
            "integrity_depends_on_image": bool(jh.situation.strip()[:80] != jw.situation.strip()[:80] or jh.policy != jw.policy),
            "action_id_top1": fc_eval["top1_accuracy"], "action_id_chance": fc_eval["chance_level"],
            "action_id_candidates": fc_eval["n_candidates"],
            "open_hit_rate": hits / n_eval,
            "cross_check": cross_check_eval(cc_rows),
        },
        "integrity": {
            "sequence": f"E01/{seq0.subject}/{seq0.action}",
            "hero": {"confidence": jh.confidence, "policy": jh.policy.value, "situation": jh.situation},
            "wrong_csi": {"confidence": jw.confidence, "policy": jw.policy.value, "situation": jw.situation},
            "card_only": {"confidence": jc.confidence, "policy": jc.policy.value},
            "reading_changed": bool(jh.situation.strip()[:80] != jw.situation.strip()[:80]),
            "policy_changed": bool(jh.policy != jw.policy),
        },
        "eval_rows": eval_rows,
        "footer": (
            "WiFi CSI→pose is coarse (MM-Fi paper: WiFi HPE trails LiDAR/RGB); the value is "
            "open-language reasoning + semantic arbitration, not mm-level accuracy. 'escalate' is a "
            "hypothesis for human review, never an autonomous action. MM-Fi covers daily/rehab actions "
            "only — no fire, heart-rate, or live capture. Dataset MM-Fi (NeurIPS 2023), CC BY-NC 4.0, "
            "non-commercial research/demo. Real E01 MM-Fi on-disk wifi-csi .mat + ground_truth.npy, "
            "official subject-disjoint split, unsloth_gemma vision judgments — no synthetic data, no "
            "hardcoded outputs."
        ),
    }

    # global alarm reduction from the Hall room timeline (the mark-time hero)
    hall = next((r for r in site["rooms"] if r["id"] == "hall"), site["rooms"][0])
    n_alarm = sum(1 for t in hall["timeline"] if t["energy_alarm"])
    n_esc = sum(1 for m in hall["modes"].values() if m["hero"]["policy"] == "escalate")
    site["technical"]["metrics"]["alarm_reduction"] = (1.0 - n_esc / n_alarm) if n_alarm else 1.0
    site["technical"]["metrics"]["energy_alarms"] = n_alarm
    site["technical"]["metrics"]["reasoned_escalations"] = n_esc

    site["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "site_data.json").write_text(json.dumps(site, indent=2), encoding="utf-8")
    mb = (OUT / "site_data.json").stat().st_size / 1e6
    print(f"\n[done] {site['elapsed_sec']}s → {OUT/'site_data.json'} ({mb:.1f} MB)")
    print(f"  rooms: {[ (r['name'], r['status']) for r in site['rooms'] ]}")
    print(f"  action-ID top1={fc_eval['top1_accuracy']:.2f} cross-check mean={site['technical']['metrics']['cross_check']['mean_score']:.2f}")


if __name__ == "__main__":
    main()

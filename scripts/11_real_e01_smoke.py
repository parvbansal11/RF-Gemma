"""Download ONLY official E01.zip, extract 2 sequences, run real-data smoke."""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

E01_FILE_ID = "1ExV3AQeHstQ3Z1VBFOC0z1BDtTD5nZ1B"
CSV_FILE_ID = "1IhzGDxCwglJPzfX8CSLWWdjxI4J9an4z"
RAW = ROOT / "data" / "mmfi_real" / "_download"
EXTRACTED = ROOT / "data" / "mmfi_real" / "extracted"
OUT = ROOT / "outputs" / "real_smoke"


def download_e01() -> Path:
    import gdown
    import shutil

    RAW.mkdir(parents=True, exist_ok=True)
    # cleanup incomplete parts
    for p in RAW.rglob("*.part"):
        print("Removing incomplete", p)
        p.unlink(missing_ok=True)

    dest = RAW / "E01.zip"
    if dest.exists() and dest.stat().st_size > 1_000_000_000:
        print("Reusing", dest, dest.stat().st_size / 1e9, "GB")
        return dest

    free = shutil.disk_usage(str(ROOT)).free
    print(f"Free disk: {free/1e9:.1f} GB (need ~23GB for E01.zip)")
    if free < 24e9:
        raise RuntimeError(f"Insufficient disk free={free/1e9:.1f}GB for E01.zip (~22.3GB)")

    url = f"https://drive.google.com/uc?id={E01_FILE_ID}"
    print("Downloading official E01.zip only...")
    gdown.download(url=url, output=str(dest), quiet=False, fuzzy=True)
    if not dest.exists():
        raise RuntimeError("E01.zip download failed")
    print("Downloaded", dest.stat().st_size / 1e9, "GB")

    # small csv optional
    csv_dest = RAW / "MMFi_action_segments.csv"
    if not csv_dest.exists():
        try:
            gdown.download(
                url=f"https://drive.google.com/uc?id={CSV_FILE_ID}",
                output=str(csv_dest),
                quiet=False,
                fuzzy=True,
            )
        except Exception as e:
            print("CSV download skipped:", e)
    return dest


def extract_two_sequences(zip_path: Path) -> Path:
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    existing = list(EXTRACTED.glob("E01/S*/A*/wifi-csi/frame001.mat"))
    if len(existing) >= 1:
        print("Already extracted sequences:", existing[:5])
        return EXTRACTED

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]
        # discover E01/Sxx/Ayy prefixes
        prefixes = []
        for n in names:
            m = re.search(r"(E01/S\d+/A\d+)/", n)
            if m:
                pref = m.group(1)
                if pref not in prefixes:
                    prefixes.append(pref)
        if not prefixes:
            raise RuntimeError("No E01/S*/A* paths inside E01.zip")
        # prefer A13/A04/A12 if present
        preferred = []
        for want in ["A13", "A04", "A12", "A01", "A05"]:
            for p in prefixes:
                if p.endswith(want) and p not in preferred:
                    preferred.append(p)
            if len(preferred) >= 2:
                break
        if len(preferred) < 2:
            preferred = prefixes[:2]
        print("Extracting prefixes:", preferred)

        selected = []
        for n in names:
            if any(n.startswith(p + "/") or n == p for p in preferred):
                # keep core modalities for smoke
                if any(
                    k in n
                    for k in (
                        "/wifi-csi/",
                        "ground_truth",
                        "/rgb/",
                        "/infra1/",
                        "/infra2/",
                        "/depth/",
                        "/lidar/",
                        "/mmwave/",
                    )
                ) or n.endswith("ground_truth.npy"):
                    selected.append(n)
        print("Extracting", len(selected), "files")
        for i, n in enumerate(selected):
            zf.extract(n, EXTRACTED)
            if (i + 1) % 200 == 0:
                print(f"  extracted {i+1}/{len(selected)}")
    return EXTRACTED


def find_root(base: Path) -> Path:
    if (base / "E01").exists():
        return base
    for p in base.rglob("E01"):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError(base)


def run_smoke(mmfi_root: Path) -> dict:
    from rf_gemma.control.arbitration import energy_alarm, finalize_policy
    from rf_gemma.control.modes import mode_prompt
    from rf_gemma.control.triggers import TriggerState, decide_trigger
    from rf_gemma.corpus.builder import build_corpus
    from rf_gemma.data.mmfi_loader import iter_sequences, load_frame
    from rf_gemma.demo.app import render_static_demo_page
    from rf_gemma.demo.timeline import DualTimeline
    from rf_gemma.reasoners.smoke import SmokeReasoner
    from rf_gemma.scene.builder import SceneBuilder
    from rf_gemma.schemas import AblationTrack, Mode, TimelineEvent

    seqs = list(iter_sequences(mmfi_root))
    if not seqs:
        raise RuntimeError(f"No sequences in {mmfi_root}")

    OUT.mkdir(parents=True, exist_ok=True)
    builder = SceneBuilder(OUT)
    reasoner = SmokeReasoner()
    packs = []
    report = {
        "mmfi_root": str(mmfi_root),
        "n_sequences": len(seqs),
        "sequences": [],
        "source": "official Google Drive E01.zip",
    }

    for seq in seqs[:2]:
        n = seq.n_frames()
        end = min(8, n)
        fr = load_frame(seq, 0)
        csi, gt = fr["csi"], fr["gt"]
        assert csi.ndim == 3, csi.shape
        assert gt.shape == (17, 3), gt.shape
        # sanity: real CSI shouldn't be tiny constant
        assert float(csi.std()) > 1e-6

        pack = builder.build_window(seq, 0, end)
        assert Path(pack.csi_spec_path).exists()
        assert Path(pack.skeleton_path).exists()
        assert Path(pack.kp3d_path).exists()
        assert pack.skeleton_path not in pack.hero_image_paths()

        j = finalize_policy(
            reasoner.judge(pack, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, pack.card)),
            pack.card,
        )
        wrong = builder.build_window(seq, 0, end, wrong_csi=True)
        jw = reasoner.judge(
            wrong,
            Mode.PROACTIVE,
            mode_prompt(Mode.PROACTIVE, wrong.card),
            track=AblationTrack.WRONG_CSI,
        )
        packs.append(pack)
        report["sequences"].append(
            {
                "id": f"{seq.scene}/{seq.subject}/{seq.action}",
                "n_frames": n,
                "csi_shape": list(map(int, csi.shape)),
                "gt_shape": list(map(int, gt.shape)),
                "csi_std": float(csi.std()),
                "has_depth": fr["depth"] is not None,
                "has_lidar": fr["lidar"] is not None,
                "has_mmwave": fr["mmwave"] is not None,
                "kp2d_shape": list(map(int, fr["kp2d_rgb"].shape)),
                "policy": j.policy.value,
                "confidence": j.confidence,
                "wrong_csi_confidence": jw.confidence,
                "csi_spec": pack.csi_spec_path,
            }
        )

    # limited replay first 12 frames
    seq = seqs[0]
    timeline = DualTimeline()
    state = TriggerState(t=0)
    last_pack = last_j = None
    max_t = min(12, seq.n_frames())
    t = 0
    q = "Why no alert?"
    while t < max_t:
        end = min(t + 4, max_t)
        pack = builder.build_window(seq, t, end)
        last_pack = pack
        mode = decide_trigger(state, pack.card, proactive_every_k=2, reactive_energy_delta=0.12, user_question=q if t == 0 else None)
        judgment = None
        if mode is not None:
            prompt = mode_prompt(mode, pack.card, user_question=q if mode == Mode.INTERROGATIVE else None)
            judgment = finalize_policy(reasoner.judge(pack, mode, prompt), pack.card)
            last_j = judgment
            if mode == Mode.PROACTIVE:
                state.last_proactive_t = t
            q = None
        state.last_energy = pack.card.motion_energy
        timeline.add(
            TimelineEvent(t=t, energy_alarm=energy_alarm(pack.card), reasoned_policy=judgment.policy if judgment else None, judgment=judgment)
        )
        state.t = end
        t = end

    corpus = build_corpus(packs, OUT / "corpus", max_items_per_seq=2)
    html = render_static_demo_page(
        last_pack.csi_spec_path,
        last_pack.skeleton_path,
        last_j.situation,
        last_j.policy.value,
        last_j.thinking,
        timeline.ascii(),
        OUT / "demo" / "real_smoke.html",
    )
    report.update(
        {
            "corpus": str(corpus),
            "demo_html": str(html),
            "timeline": timeline.counts(),
            "status": "OK",
            "truth": "REAL E01 MM-Fi wifi-csi .mat + ground_truth.npy loaded; pipeline smoke passed.",
        }
    )
    (OUT / "real_smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    z = download_e01()
    base = extract_two_sequences(z)
    root = find_root(base)
    print("MM-Fi root", root)
    report = run_smoke(root)
    print(json.dumps({k: report[k] for k in ("status", "n_sequences", "truth")}, indent=2))
    print("Report:", OUT / "real_smoke_report.json")


if __name__ == "__main__":
    main()

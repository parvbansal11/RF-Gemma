"""Download a minimal real MM-Fi subset from official Google Drive and smoke-test the pipeline."""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FOLDER_ID = "1zDbhfH3BV-xCZVUHmK65EgVV1HMDEYcz"
DRIVE_FOLDER = f"https://drive.google.com/drive/folders/{FOLDER_ID}"
OUT = ROOT / "data" / "mmfi_real"
RAW = OUT / "_download"
EXTRACTED = OUT / "extracted"


def list_drive_files() -> list[dict]:
    """Return [{id, name, size?}] for files in the shared folder."""
    import gdown
    from gdown.download_folder import _parse_google_drive_file, _download_and_parse_google_drive_link

    url = f"https://drive.google.com/drive/folders/{FOLDER_ID}"
    # gdown internal helper varies by version — fall back to download_folder dry approach
    try:
        from gdown.download_folder import parse_google_drive_file  # type: ignore
    except Exception:
        parse_google_drive_file = None

    # Robust approach: use gdown.session to fetch folder page HTML and parse file ids
    import requests

    sess = requests.Session()
    html = sess.get(url, timeout=60).text
    # file entries often appear as /file/d/<ID>/
    ids = re.findall(r"/file/d/([a-zA-Z0-9_-]+)", html)
    names = re.findall(r'data-id="([a-zA-Z0-9_-]+)"[^>]*>.*?aria-label="([^"]+)"', html, flags=re.S)
    # Simpler: collect unique file ids
    uniq = []
    seen = set()
    for i in ids:
        if i not in seen and i != FOLDER_ID:
            seen.add(i)
            uniq.append({"id": i, "name": i})
    print(f"Parsed {len(uniq)} file ids from folder HTML")
    return uniq


def download_one_zip_prefer_smallest() -> list[Path]:
    import gdown

    RAW.mkdir(parents=True, exist_ok=True)
    # If already have zips, reuse
    existing = list(RAW.glob("*.zip")) + list(RAW.rglob("*.zip"))
    if existing:
        print("Reusing existing zips:", [p.name for p in existing])
        return existing

    print("Attempting folder download via gdown (official MM-Fi Drive)...")
    print(DRIVE_FOLDER)
    try:
        gdown.download_folder(
            url=DRIVE_FOLDER,
            output=str(RAW),
            quiet=False,
            remaining_ok=True,
            use_cookies=False,
        )
    except Exception as e:
        print("download_folder failed:", e)
        # Try listing ids and download first file
        files = list_drive_files()
        if not files:
            raise RuntimeError("Could not list or download MM-Fi Drive folder")
        # download up to 2 files
        for meta in files[:2]:
            fid = meta["id"]
            url = f"https://drive.google.com/uc?id={fid}"
            print("Downloading file id", fid)
            gdown.download(url=url, output=str(RAW / f"{fid}.bin"), quiet=False, fuzzy=True)

    files = [p for p in RAW.rglob("*") if p.is_file()]
    print(f"Downloaded {len(files)} files")
    for p in files:
        print(f"  {p.relative_to(RAW)}  {p.stat().st_size / 1e6:.1f} MB")
    if not files:
        raise RuntimeError("No files downloaded from Google Drive")
    return files


def unzip_for_smoke(files: list[Path]) -> Path:
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    # Already extracted?
    if list(EXTRACTED.glob("E*/S*/A*/wifi-csi")) or list(EXTRACTED.glob("*/E*/S*/A*/wifi-csi")):
        print("Using existing extraction")
        return EXTRACTED

    zips = [p for p in files if p.suffix.lower() == ".zip"]
    # also detect zip magic
    if not zips:
        for p in files:
            try:
                if zipfile.is_zipfile(p):
                    zips.append(p)
            except Exception:
                pass
    if not zips:
        # maybe raw already is tree
        if list(RAW.glob("E*/S*/A*")):
            return RAW
        raise RuntimeError(f"No zip archives found. Files: {[p.name for p in files[:30]]}")

    zips = sorted(zips, key=lambda p: p.stat().st_size)
    print("Zip candidates:", [(z.name, round(z.stat().st_size / 1e9, 3)) for z in zips])

    # Extract ONLY the smallest zip for smoke
    zpath = zips[0]
    print("Extracting smallest part for smoke:", zpath.name, f"({zpath.stat().st_size/1e9:.2f} GB)")
    with zipfile.ZipFile(zpath, "r") as zf:
        # Prefer extracting a few sequences only if zip is huge
        members = zf.namelist()
        # Find first complete action folder members for wifi-csi + ground_truth
        action_prefix = None
        for name in members:
            if "/wifi-csi/" in name.replace("\\", "/") and name.lower().endswith(".mat"):
                # e.g. E01/S01/A01/wifi-csi/frame001.mat
                parts = Path(name).parts
                try:
                    e_idx = next(i for i, p in enumerate(parts) if p.startswith("E"))
                    action_prefix = "/".join(parts[e_idx : e_idx + 3])  # E/S/A
                    break
                except StopIteration:
                    continue
        if action_prefix is None:
            zf.extractall(EXTRACTED)
        else:
            # Extract up to 2 actions under same subject for smoke
            prefixes = []
            for name in members:
                parts = Path(name).parts
                try:
                    e_idx = next(i for i, p in enumerate(parts) if p.startswith("E"))
                except StopIteration:
                    continue
                pref = "/".join(parts[e_idx : e_idx + 3])
                if pref not in prefixes and parts[e_idx + 1].startswith("S") and parts[e_idx + 2].startswith("A"):
                    prefixes.append(pref)
                if len(prefixes) >= 2:
                    break
            print("Extracting prefixes:", prefixes)
            selected = [m for m in members if any(m.replace("\\", "/").startswith(p) or f"/{p}/" in m.replace("\\", "/") or m.replace("\\", "/").find(p) >= 0 for p in prefixes)]
            # also ground_truth at action root
            for m in members:
                norm = m.replace("\\", "/")
                if any(p in norm for p in prefixes) and (
                    "wifi-csi" in norm
                    or "ground_truth" in norm
                    or "/rgb/" in norm
                    or "/infra1/" in norm
                    or "/infra2/" in norm
                    or "/depth/" in norm
                    or "/lidar/" in norm
                    or "/mmwave/" in norm
                ):
                    selected.append(m)
            selected = sorted(set(selected))
            print(f"Members to extract: {len(selected)}")
            for m in selected:
                zf.extract(m, EXTRACTED)
    return EXTRACTED


def find_mmfi_root(base: Path) -> Path:
    if list(base.glob("E0*")):
        return base
    for cand in base.rglob("E0*"):
        if cand.is_dir() and re.fullmatch(r"E\d+", cand.name):
            return cand.parent
    raise FileNotFoundError(f"Could not locate E0x root under {base}")


def smoke_real(mmfi_root: Path) -> dict:
    from rf_gemma.control.arbitration import energy_alarm, finalize_policy
    from rf_gemma.control.modes import mode_prompt
    from rf_gemma.corpus.builder import build_corpus
    from rf_gemma.data.mmfi_loader import iter_sequences, load_frame
    from rf_gemma.demo.app import render_static_demo_page
    from rf_gemma.reasoners.smoke import SmokeReasoner
    from rf_gemma.scene.builder import SceneBuilder
    from rf_gemma.schemas import AblationTrack, Mode, TimelineEvent
    from rf_gemma.demo.timeline import DualTimeline
    from rf_gemma.control.triggers import TriggerState, decide_trigger
    from rf_gemma.control.arbitration import finalize_policy as fin

    seqs = list(iter_sequences(mmfi_root))
    if not seqs:
        raise RuntimeError(f"No sequences under {mmfi_root}")

    preferred = ["A13", "A04", "A12", "A01", "A05", "A14"]
    chosen = []
    for pref in preferred:
        for s in seqs:
            if s.action == pref and s not in chosen:
                chosen.append(s)
                break
        if len(chosen) >= 2:
            break
    if not chosen:
        chosen = seqs[:2]

    out = ROOT / "outputs" / "real_smoke"
    out.mkdir(parents=True, exist_ok=True)
    builder = SceneBuilder(out)
    reasoner = SmokeReasoner()
    packs = []
    reports: dict = {
        "mmfi_root": str(mmfi_root),
        "n_sequences_visible": len(seqs),
        "smoke_sequences": [],
        "source": "official Google Drive MM-Fi",
    }

    for seq in chosen:
        n = seq.n_frames()
        end = min(8, n)
        fr0 = load_frame(seq, 0)
        csi = fr0["csi"]
        gt = fr0["gt"]
        assert csi.ndim == 3, csi.shape
        assert gt.shape[-2:] == (17, 3) or gt.shape == (17, 3), gt.shape

        pack = builder.build_window(seq, 0, end)
        assert Path(pack.csi_spec_path).exists()
        assert Path(pack.skeleton_path).exists()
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
        reports["smoke_sequences"].append(
            {
                "scene": seq.scene,
                "subject": seq.subject,
                "action": seq.action,
                "n_frames": n,
                "csi_shape": list(map(int, csi.shape)),
                "gt_shape": list(map(int, gt.shape)),
                "has_depth": fr0["depth"] is not None,
                "has_lidar": fr0["lidar"] is not None,
                "has_mmwave": fr0["mmwave"] is not None,
                "kp2d_shape": list(map(int, fr0["kp2d_rgb"].shape)),
                "scene_pack": pack.csi_spec_path,
                "policy": j.policy.value,
                "confidence": j.confidence,
                "wrong_csi_confidence": jw.confidence,
                "energy_alarm": energy_alarm(pack.card),
            }
        )

    # Limited runtime replay over first ~12 frames only (not full 297)
    seq = chosen[0]
    timeline = DualTimeline()
    state = TriggerState(t=0)
    last_pack = None
    last_j = None
    max_t = min(12, seq.n_frames())
    window = 4
    t = 0
    user_q = "Why no alert?"
    while t < max_t:
        end = min(t + window, max_t)
        pack = builder.build_window(seq, t, end)
        last_pack = pack
        mode = decide_trigger(state, pack.card, proactive_every_k=2, reactive_energy_delta=0.12, user_question=user_q if t == 0 else None)
        judgment = None
        if mode is not None:
            prompt = mode_prompt(mode, pack.card, user_question=user_q if mode == Mode.INTERROGATIVE else None)
            judgment = fin(reasoner.judge(pack, mode, prompt), pack.card)
            last_j = judgment
            if mode.value == "proactive":
                state.last_proactive_t = t
            user_q = None
        state.last_energy = pack.card.motion_energy
        timeline.add(
            TimelineEvent(
                t=t,
                energy_alarm=energy_alarm(pack.card),
                reasoned_policy=judgment.policy if judgment else None,
                judgment=judgment,
            )
        )
        state.t = end
        t = end

    assert last_pack is not None and last_j is not None
    corpus = build_corpus(packs, out / "corpus", max_items_per_seq=2)
    html = render_static_demo_page(
        last_pack.csi_spec_path,
        last_pack.skeleton_path,
        last_j.situation,
        last_j.policy.value,
        last_j.thinking,
        timeline.ascii(),
        out / "demo" / "real_smoke.html",
    )
    reports["corpus"] = str(corpus)
    reports["demo_html"] = str(html)
    reports["timeline"] = timeline.counts()
    reports["status"] = "OK"
    reports["truth"] = (
        "Loaded REAL MM-Fi wifi-csi frame*.mat + ground_truth.npy from official Google Drive release; "
        "built spectrogram/skeleton; reasoner+arbitration+corpus+limited replay+demo HTML succeeded."
    )
    (out / "real_smoke_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


def main() -> None:
    files = download_one_zip_prefer_smallest()
    base = unzip_for_smoke(files)
    mmfi_root = find_mmfi_root(base)
    print("MM-Fi root:", mmfi_root)
    report = smoke_real(mmfi_root)
    print(json.dumps({k: report[k] for k in ("status", "n_sequences_visible", "truth")}, indent=2))
    print("Full report:", ROOT / "outputs" / "real_smoke" / "real_smoke_report.json")


if __name__ == "__main__":
    main()

"""Make the site lightweight and add the animated-KP data — NO model calls.

Reads the real outputs/site/site_data.json (heavy: base64 images inlined) and:
  1. exports every base64 image to outputs/site/assets/<hash>.png (downscaled,
     deduped by content) and replaces the base64 with a relative URL, so the
     page loads tiny and images stream in lazily;
  2. adds room["kp_frames"]: the real ground_truth.npy 17-keypoint sequence,
     downsampled and normalised to a unit box, ready for a live 3D replay
     (points only; MM-Fi joint order is undocumented so no bones are drawn);
  3. drops the per-mode skeleton PNG strips (the live replay replaces them) and
     keeps a single CSI strip per room.
Writes outputs/site/site_data.min.json.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "outputs" / "site"
ASSETS = SITE / "assets"
MMFI_ROOT = Path("/Users/parvbansal/Downloads/GOOGLE HACK")
N_ANIM_FRAMES = 60


def _write_asset(data_uri: str, max_w: int = 760) -> str:
    """Decode a data URI, downscale, dedupe by hash, write to assets/, return rel URL."""
    head, b64 = data_uri.split(",", 1)
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.width > max_w:
        img = img.resize((max_w, max(1, round(img.height * max_w / img.width))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    out = buf.getvalue()
    h = hashlib.sha1(out).hexdigest()[:16]
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / f"{h}.png").write_bytes(out)
    return f"assets/{h}.png"


def _kp_frames(sequence: str) -> dict:
    """Load ground_truth.npy for E0x/Sxx/Axx and return normalised animation frames.

    Orientation: render x=width, up=-y (MM-Fi image y grows downward), depth=z.
    Global (not per-frame) normalisation preserves real motion inside the box.
    """
    scene, subj, act = sequence.split("/")
    gt = np.load(MMFI_ROOT / scene / subj / act / "ground_truth.npy").astype(np.float32)  # (T,17,3)
    T = len(gt)
    idx = np.linspace(0, T - 1, min(N_ANIM_FRAMES, T)).astype(int)
    seq = gt[idx]  # (F,17,3)
    pts = np.stack([seq[..., 0], -seq[..., 1], seq[..., 2]], axis=-1)  # x, up, depth
    c = pts.reshape(-1, 3).mean(0)
    pts = pts - c
    scale = float(np.abs(pts).max()) + 1e-6
    pts = pts / scale
    return {
        "n_frames": int(len(idx)),
        "frame_idx": [int(i) for i in idx],
        "points": [[[round(float(v), 3) for v in j] for j in fr] for fr in pts],
    }


def main() -> None:
    src = json.loads((SITE / "site_data.json").read_text())
    # rooms
    for room in src.get("rooms", []):
        # one representative CSI strip for the room (from the reactive/event window)
        modes = room.get("modes", {})
        rep = modes.get("reactive") or next(iter(modes.values()), {})
        room["csi_strip_img"] = _write_asset(rep["csi_strip_img"]) if rep.get("csi_strip_img") else None
        # per-mode: keep judgments, drop heavy inlined images (replay + one strip cover it)
        for mk, mv in modes.items():
            mv.pop("csi_strip_img", None)
            mv.pop("skel_strip_img", None)
        room["kp_frames"] = _kp_frames(room["sequence"])
        print(f"  {room['name']:16} {room['sequence']}  kp_frames={room['kp_frames']['n_frames']}")

    # technical section images (if any base64), extract too
    def walk(o):
        if isinstance(o, dict):
            for k, v in list(o.items()):
                if isinstance(v, str) and v.startswith("data:image"):
                    o[k] = _write_asset(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(src.get("technical", {}))

    out = SITE / "site_data.min.json"
    out.write_text(json.dumps(src, separators=(",", ":")))
    kb = out.stat().st_size / 1024
    print(f"\nwrote {out} ({kb:.0f} KB, was {(SITE/'site_data.json').stat().st_size/1024:.0f} KB)")
    print(f"assets: {len(list(ASSETS.glob('*.png')))} files")


if __name__ == "__main__":
    main()

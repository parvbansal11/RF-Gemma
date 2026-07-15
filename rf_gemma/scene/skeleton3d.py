"""3D skeleton rendering for audit / demo truth panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def render_skeleton_frame(kp3d: np.ndarray, path: str | Path, elev: float = 15, azim: float = -60) -> Path:
    """Render one 3D stick figure to PNG using matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(3.2, 3.2), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0b0f14")
    fig.patch.set_facecolor("#0b0f14")

    x, y, z = kp3d[:, 0], kp3d[:, 1], kp3d[:, 2]
    # Plot as (x=width, depth=z, height=-y) — MM-Fi vertical axis is y (image-frame
    # y grows downward, so negate to put the head up). We deliberately draw POINTS
    # ONLY: the MM-Fi released toolbox does not document the 17-joint index order,
    # and the geometry does not match COCO, so any bone set would be a guess. Color
    # encodes height so the body shape is still legible.
    hx, hy, hz = x, z, -y
    ax.scatter(hx, hy, hz, c=hz, cmap="cool", s=42, depthshade=True, edgecolors="#0b0f14", linewidths=0.5)

    # Auto-scale to the actual keypoint bounds (MM-Fi GT lives ~3 m out in depth,
    # so fixed limits hid the whole body). Pad and equalize so the figure is not
    # squashed.
    def _lim(v: np.ndarray) -> tuple[float, float]:
        lo, hi = float(v.min()), float(v.max())
        pad = max(0.15, (hi - lo) * 0.15)
        return lo - pad, hi + pad
    ax.set_xlim(*_lim(hx))
    ax.set_ylim(*_lim(hy))
    ax.set_zlim(*_lim(hz))
    try:
        ax.set_box_aspect((np.ptp(hx) + 0.3, np.ptp(hy) + 0.3, np.ptp(hz) + 0.3))
    except Exception:  # noqa: BLE001 — older mpl
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_title("3D KP truth · points (order undocumented)", color="#94a3b8", fontsize=8)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def render_skeleton_strip(kp3d_seq: np.ndarray, out_dir: str | Path, stride: int = 1) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for t in range(0, len(kp3d_seq), stride):
        p = render_skeleton_frame(kp3d_seq[t], out_dir / f"skel_{t:03d}.png")
        paths.append(p)
    return paths

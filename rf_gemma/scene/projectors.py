"""Ablation projectors for depth / mmWave / LiDAR."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def render_depth(depth: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = np.asarray(depth, dtype=np.float32)
    d = d - np.nanmin(d)
    d = d / (np.nanmax(d) + 1e-8)
    img = (d * 255).astype(np.uint8)
    Image.fromarray(img, mode="L").convert("RGB").save(path)
    return path


def render_points(points: np.ndarray, path: str | Path, size: int = 128) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (size, size), (11, 15, 20))
    draw = ImageDraw.Draw(img)
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        img.save(path)
        return path
    xyz = pts[:, :3]
    # orthographic x-z
    x = xyz[:, 0]
    z = xyz[:, 2] if xyz.shape[1] > 2 else np.zeros(len(x))
    x = (x - x.min()) / (float(np.ptp(x)) + 1e-8)
    z = (z - z.min()) / (float(np.ptp(z)) + 1e-8)
    for xi, zi in zip(x, z):
        px = int(xi * (size - 4) + 2)
        py = int((1 - zi) * (size - 4) + 2)
        draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill=(125, 211, 252))
    img.save(path)
    return path

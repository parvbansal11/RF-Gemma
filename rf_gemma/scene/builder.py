"""Phase 2 RF Scene Builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rf_gemma.data.mmfi_loader import MMFiSequence
from rf_gemma.scene.physics import compute_physics_card
from rf_gemma.scene.projectors import render_depth, render_points
from rf_gemma.scene.rf_video import build_rf_frame_strip
from rf_gemma.scene.skeleton3d import render_skeleton_frame, render_skeleton_strip_tiled
from rf_gemma.scene.spectrogram import save_spectrogram, save_temporal_strip, wrong_spectrogram
from rf_gemma.schemas import SceneMeta, ScenePack, ensure_dir


class SceneBuilder:
    def __init__(self, outputs_root: str | Path):
        self.outputs_root = Path(outputs_root)

    def build_window(
        self,
        seq: MMFiSequence,
        start: int,
        end: int,
        split: str | None = None,
        include_ablation_renders: bool = True,
        wrong_csi: bool = False,
        rng: np.random.Generator | None = None,
        build_strip: bool = True,
    ) -> ScenePack:
        rng = rng or np.random.default_rng(0)
        out = ensure_dir(
            self.outputs_root / "scenes" / seq.scene / seq.subject / seq.action / f"f{start:03d}_{end:03d}"
        )
        csi, phase = seq.load_csi_window_ap(start, end)
        if wrong_csi:
            csi = wrong_spectrogram(csi, rng)
            phase = None  # integrity: destroy phase structure too

        card = compute_physics_card(csi, phase)
        # Hero image is the TEMPORAL strip (time L→R) so motion signatures survive;
        # a single averaged heatmap is kept alongside for reference.
        spec_path = save_temporal_strip(csi, out / "csi_spec.png")
        save_spectrogram(csi, out / "csi_avg.png")
        strip_paths = build_rf_frame_strip(csi, out / "rf_strip") if build_strip else []

        gt = seq.load_gt()[start:end]
        mid = gt[len(gt) // 2]
        skel_path = render_skeleton_frame(mid, out / "skeleton3d.png")
        # temporal KP strip = the oracle rolling-buffer input (labelled oracle; not hero)
        skel_strip_path = render_skeleton_strip_tiled(gt, out / "skeleton_strip.png", n_panels=6)
        kp_path = out / "kp3d.npy"
        np.save(kp_path, gt)

        depth_path = None
        mmwave_path = None
        lidar_path = None
        if include_ablation_renders:
            mid_idx = start + (end - start) // 2
            depth = seq.load_depth(mid_idx)
            if depth is not None:
                depth_path = str(render_depth(depth, out / "depth.png"))
            mmw = seq.load_pointcloud(mid_idx, "mmwave")
            if mmw is not None:
                mmwave_path = str(render_points(mmw, out / "mmwave.png"))
            lid = seq.load_pointcloud(mid_idx, "lidar")
            if lid is not None:
                lidar_path = str(render_points(lid, out / "lidar.png"))

        meta = SceneMeta(
            scene=seq.scene,
            subject=seq.subject,
            action=seq.action,
            frame_start=start,
            frame_end=end,
            split=split,
        )
        pack = ScenePack(
            meta=meta,
            card=card,
            csi_spec_path=str(spec_path),
            csi_strip_paths=[str(p) for p in strip_paths],
            skeleton_path=str(skel_path),
            skeleton_strip_path=str(skel_strip_path),
            kp3d_path=str(kp_path),
            depth_path=depth_path,
            mmwave_path=mmwave_path,
            lidar_path=lidar_path,
            label_action=seq.action,
        )
        (out / "card.json").write_text(card.model_dump_json(indent=2), encoding="utf-8")
        (out / "meta.json").write_text(
            json.dumps({**meta.model_dump(), "label_action": seq.action}, indent=2),
            encoding="utf-8",
        )
        (out / "scene_pack.json").write_text(pack.model_dump_json(indent=2), encoding="utf-8")
        return pack


def build_scene_for_sequence(
    seq: MMFiSequence,
    outputs_root: str | Path,
    window: int = 8,
    stride: int | None = None,
) -> list[ScenePack]:
    builder = SceneBuilder(outputs_root)
    n = seq.n_frames()
    stride = stride or window
    packs: list[ScenePack] = []
    for start in range(0, max(n - window + 1, 1), stride):
        end = min(start + window, n)
        if end - start < 2:
            continue
        packs.append(builder.build_window(seq, start, end))
    return packs

# MM-Fi sample excerpt (2 of 1,080 sequences)

## What this is

Two real sequences from the public MM-Fi dataset, included so the pipeline in this repo runs out of the box without downloading the full dataset:

| Path | Subject / Action | Activity |
| --- | --- | --- |
| `E01/S02/A06` | Subject 02, Action 06 | mark time |
| `E01/S09/A12` | Subject 09, Action 12 | squat |

Each sequence contains only the WiFi-CSI modality (per-frame `.mat` files with CSI amplitude and phase) plus `ground_truth.npy`, the 3D 17-keypoint human pose ground truth. The heavier modalities (depth, lidar, mmwave, rgb, infrared) are not included here; get them from the full dataset.

## License

MM-Fi is released under CC BY-NC 4.0 (non-commercial, attribution required). This excerpt is redistributed unmodified under the same license, for research and demo purposes only.

License text: https://creativecommons.org/licenses/by-nc/4.0/

## Attribution

Yang, Jianfei et al., "MM-Fi: Multi-Modal Non-Intrusive 4D Human Dataset for Versatile Wireless Sensing", NeurIPS Datasets and Benchmarks Track, 2023.

Dataset toolbox: https://github.com/ybhbingo/MMFi_dataset

```bibtex
@inproceedings{yang2023mmfi,
  title     = {MM-Fi: Multi-Modal Non-Intrusive 4D Human Dataset for Versatile Wireless Sensing},
  author    = {Yang, Jianfei and Huang, He and Zhou, Yunjiao and Chen, Xinyan and Xu, Yuecong and Yuan, Shenghai and Zou, Han and Lu, Chris Xiaoxuan and Xie, Lihua},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2023}
}
```

## Full dataset

Download links for the complete MM-Fi dataset (Google Drive / Baidu) are maintained in the official toolbox repository: https://github.com/ybhbingo/MMFi_dataset

## How to run against this excerpt

From the repo root:

```bash
python scripts/12_real_e2e_unsloth.py --mmfi-root sample_data --reasoner smoke
```

This runs on CPU with no GPU server needed. Use `--reasoner unsloth` with a local Unsloth Studio instance to get real Gemma judgments instead of the smoke stub.

Verified against this excerpt: `rf_gemma.data.mmfi_loader.iter_sequences('sample_data')` discovers both sequences, and `load_csi_window_ap(100, 140)` yields amplitude and phase windows of shape `(40, 3, 114, 10)` from which `rf_gemma.scene.physics.compute_physics_card` computes a positive Doppler energy for each sequence.

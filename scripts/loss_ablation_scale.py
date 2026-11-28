#!/usr/bin/env python
"""Scale of the amplitude loss for the loss-form ablation (LOSS_ABLATION_PLAN.md).

Reads the stored starts of the frozen design on the 8 development images (spectral-weight
ablation, runs real_frozen and complex_frozen) and computes, for each of the 80 starts, the ratio
of the unweighted intensity loss to the unweighted amplitude loss against the measurement:

    0.5 mean((|F x|^2 - y)^2)  /  0.5 mean((|F x| - sqrt(y))^2).

The scale c is the median of the 80 ratios, rounded to two significant digits, so that the
amplitude loss multiplied by c has the value of the intensity loss at the operating point of the
frozen design and keeps its balance with the regularization terms and the gradient clipping.
c_w is the same median with both losses weighted by the final spectral weight of the frozen
design (Gaussian with standard deviation 3.2 frequency pixels), for the variant that keeps the
weight: there the late-iteration losses are dominated by the low frequencies, where y is large.
Uses development images and their measurements only; no ground truth.

    python scripts/loss_ablation_scale.py --out results/loss_ablation/scale.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from pr_uq.physics.forward import forward_field  # noqa: E402
from pr_uq.losses.spectral_weight import SpectralAnnealer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ratios, wratios = {}, {}
    w = SpectralAnnealer(64, 64, 32.0, 3.2, total_steps=3000).weight_at(2999)
    wm = lambda t: (t * w).sum() / w.sum()  # noqa: E731
    for t in ("real", "complex"):
        r, rw = [], []
        for f in sorted((REPO / "results" / "spectral_ablation" / f"{t}_frozen" / "per_image").glob("image_*/members.npz")):
            z = np.load(f)
            y = torch.from_numpy(z["measurement"]).float()
            st = torch.from_numpy(z["stack_raw__real"] + 1j * z["stack_raw__imag"]).to(torch.complex64)
            for k in range(st.shape[0]):
                amp = forward_field(st[k], oversample=2).abs()
                li = 0.5 * ((amp ** 2 - y) ** 2).mean()
                la = 0.5 * ((amp - y.clamp_min(0).sqrt()) ** 2).mean()
                r.append(float(li / la))
                rw.append(float(wm((amp ** 2 - y) ** 2) / wm((amp - y.clamp_min(0).sqrt()) ** 2)))
        ratios[t], wratios[t] = r, rw
    allr = np.array(ratios["real"] + ratios["complex"])
    allw = np.array(wratios["real"] + wratios["complex"])
    c = float(f"{np.median(allr):.2g}")
    c_w = float(f"{np.median(allw):.2g}")
    out = {"n_starts": int(allr.size), "median_ratio": float(np.median(allr)), "c": c,
           "median_ratio_real": float(np.median(ratios["real"])), "median_ratio_complex": float(np.median(ratios["complex"])),
           "range": [float(allr.min()), float(allr.max())],
           "c_w": c_w, "median_ratio_weighted": float(np.median(allw)),
           "range_weighted": [float(allw.min()), float(allw.max())]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

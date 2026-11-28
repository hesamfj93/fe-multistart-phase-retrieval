#!/usr/bin/env python
"""Post hoc, stored results only: failure counts at several thresholds and digit recognizability.

Not part of any analysis plan.

1. Failure counts of K=1, selection and FE-softmax below 12, 15, 18 and 20 dB in every untrained
   run of Studies 1 to 3.
2. A small convolutional classifier is trained on MNIST test images that no study uses: the
   filtered held-out permutation from position 500 on, without the 3 smoke images (positions 0 to
   499 are used or reserved; the 8 development images are not in the permutation). 1000 of them
   are kept for validation. The images are prepared as in the studies (28 x 28 in [0, 1], zero
   padded to 32 x 32), with random shifts of up to 2 pixels during training. The classifier then
   labels every reconstruction after alignment to the ground truth: the real part for real
   objects, the magnitude for complex objects, clipped to [0, 1]. Reported: the fraction of images
   whose reconstruction gets the true label, per run and method, and pooled over the untrained
   reconstructions by PSNR band.
3. Net-ADM without noise (descriptive run of Study 3): median start FE and the t-based 95% CI of
   FE-softmax minus K=1.

    python scripts/posthoc_recognizability.py --out results/posthoc_recognizability
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from pr_uq.data.datasets import _read_idx  # noqa: E402
from pr_uq.data.splits import generate_split_lists, DEV_INDICES, HELDOUT_PERMUTATION_SEED  # noqa: E402
from pr_uq.metrics.alignment import align_to_gt  # noqa: E402

CAP = 60.0
THRESHOLDS = (12.0, 15.0, 18.0, 20.0)
BANDS = ((-1e9, 12), (12, 15), (15, 18), (18, 20), (20, 1e9))
RUNS = {  # name: (folder, complex object, classical (folder, key) or None)
    "S1 ours real, none": ("results/stage2_mnist_heldout", False, ("results/stage2_mnist_heldout_baselines", "hio_realpos_best5")),
    "S2 ours complex, none": ("results/stage3_complex_heldout", True, ("results/stage3_complex_heldout_baselines", "raar_sw_best5")),
    "S3 ours real, moderate": ("results/study3/real_ours_moderate", False, ("results/study3/real_hio81_moderate", "hio_realpos_best81")),
    "S3 ours real, strong": ("results/study3/real_ours_strong", False, ("results/study3/real_hio81_strong", "hio_realpos_best81")),
    "S3 ours complex, moderate": ("results/study3/complex_ours_moderate", True, ("results/study3/complex_raar50_moderate", "raar_sw_best50")),
    "S3 ours complex, strong": ("results/study3/complex_ours_strong", True, ("results/study3/complex_raar50_strong", "raar_sw_best50")),
    "S3 Net-ADM real, moderate": ("results/study3/real_netadm_moderate", False, None),
    "S3 Net-ADM real, strong": ("results/study3/real_netadm_strong", False, None),
}
METHODS = ("k1", "best_single_by_fe", "fe_softmax")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.c3 = nn.Conv2d(64, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.max_pool2d(F.relu(self.c3(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def mnist_test():
    raw = REPO / "data" / "MNIST" / "raw"
    imgs = _read_idx(raw / "t10k-images-idx3-ubyte.gz").astype("float32") / 255.0
    labs = _read_idx(raw / "t10k-labels-idx1-ubyte.gz").astype("int64")
    return np.pad(imgs, ((0, 0), (2, 2), (2, 2))), labs


def train_classifier(imgs, labs, seed=0):
    perm = np.random.RandomState(HELDOUT_PERMUTATION_SEED).permutation(10_000).tolist()
    pool = [i for i in perm if i not in set(DEV_INDICES)]
    smoke = set(generate_split_lists()["smoke"])
    train_ids = [i for i in pool[500:] if i not in smoke]
    rng = np.random.RandomState(seed)
    rng.shuffle(train_ids)
    val_ids, fit_ids = train_ids[:1000], train_ids[1000:]
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X = torch.from_numpy(imgs[fit_ids]).unsqueeze(1)
    Y = torch.from_numpy(labs[fit_ids])
    for ep in range(8):
        order = torch.randperm(len(X))
        for b in range(0, len(X), 128):
            idx = order[b:b + 128]
            xb = X[idx]
            sh = rng.randint(-2, 3, size=2)
            xb = torch.roll(xb, shifts=(int(sh[0]), int(sh[1])), dims=(2, 3))
            loss = F.cross_entropy(net(xb), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        acc = float((net(torch.from_numpy(imgs[val_ids]).unsqueeze(1)).argmax(1) == torch.from_numpy(labs[val_ids])).float().mean())
    return net, {"n_train": len(fit_ids), "n_val": len(val_ids), "val_accuracy": acc,
                 "excluded": "held-out permutation positions 0-499, development and smoke images"}


def cx(z, k):
    return torch.from_numpy(z[f"{k}__real"] + 1j * z[f"{k}__imag"]).to(torch.complex64)


def to_image(recon, gt, cplx):
    a = align_to_gt(recon, gt).aligned_recon.squeeze()
    v = a.abs() if cplx else a.real
    return v.clamp(0, 1).float()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    imgs, labs = mnist_test()
    net, info = train_classifier(imgs, labs)
    print("classifier", info)

    thr, rec, pooled = {}, {}, []
    for name, (folder, cplx, cl) in RUNS.items():
        dirs = sorted((REPO / folder / "per_image").glob("image_*"))
        P = {m: [] for m in METHODS}
        batch = {m: [] for m in METHODS + ("gt", "classical")}
        lab = []
        for d in dirs:
            m = json.loads((d / "metrics.json").read_text())
            z = np.load(d / "members.npz")
            ag = np.load(d / ("aggregates_v2.npz" if (d / "aggregates_v2.npz").exists() else "aggregates.npz"))
            gt = cx(z, "gt") if "gt__real" in z.files else torch.from_numpy(z["gt"]).to(torch.complex64)
            lab.append(int(labs[m["mnist_test_index"]]))
            batch["gt"].append((gt.abs() if cplx else gt.real).squeeze().float())
            for k in METHODS:
                p = min(float(m["methods"][k]["psnr"]), CAP)
                P[k].append(p)
                batch[k].append(to_image(cx(ag, f"recon_{k}"), gt, cplx))
            if cl is not None:
                b = np.load(REPO / cl[0] / "per_image" / d.name / "baselines.npz")
                batch["classical"].append(to_image(cx(b, f"recon_{cl[1]}"), gt, cplx))
        y = torch.tensor(lab)
        with torch.no_grad():
            pred = {k: net(torch.stack(v).unsqueeze(1)).argmax(1) for k, v in batch.items() if v}
        rec[name] = {k: float((pred[k] == y).float().mean()) for k in pred}
        rec[name]["n"] = len(lab)
        thr[name] = {k: {f"{t:g}": int((np.array(P[k]) < t).sum()) for t in THRESHOLDS} for k in METHODS}
        for k in METHODS:
            for p, ok in zip(P[k], (pred[k] == y).tolist()):
                pooled.append((p, ok))
        print(name, {k: round(v, 3) for k, v in rec[name].items() if k != "n"}, thr[name]["fe_softmax"])
    bands = []
    for lo, hi in BANDS:
        sel = [ok for p, ok in pooled if lo <= p < hi]
        bands.append({"band": [lo, hi], "n": len(sel), "recognized": float(np.mean(sel)) if sel else None})
    print(bands)

    na = REPO / "results/study3/real_netadm_none/per_image"
    fe, d = [], []
    for f in sorted(na.glob("image_*/metrics.json")):
        m = json.loads(f.read_text())
        fe += list(m["member_fe"])
        d.append(min(m["methods"]["fe_softmax"]["psnr"], CAP) - min(m["methods"]["k1"]["psnr"], CAP))
    d = np.array(d)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    netadm_none = {"n": len(d), "median_start_fe": float(np.median(fe)), "delta_mean": float(d.mean()),
                   "delta_ci": [float(d.mean() - h), float(d.mean() + h)]}
    print(netadm_none)
    (out / "recognizability.json").write_text(json.dumps({"classifier": info, "thresholds": thr, "recognized": rec,
                                                          "by_psnr_band": bands, "netadm_none": netadm_none}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Post hoc decomposition of the multi-start gain (sixth review), from stored results only.

For the eight runs of our solver and Net-ADM in Studies 1 to 3, per image:
  random   expected PSNR of one random start (mean of the five start PSNRs)
  K=1      start 0
  select   lowest-FE start
  equal    equal weights on the alignment to the lowest-FE start (from results/posthoc_review5)
  softmax  FE-softmax (T = 0.05)
  oracle   best start by PSNR (needs the ground truth)
Paired differences with t-based 95% CIs: select - random (choosing by FE), equal - random
(averaging), softmax - equal (FE weights on top of averaging), oracle - random (room left).
PSNR capped at 60 dB. Not part of any analysis plan.

    python scripts/posthoc_decomposition.py --out results/posthoc_review6
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from posthoc_review5 import RUNS, CAP, load, fused, score  # noqa: E402


def ci(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return {"mean": float(d.mean()), "ci": [float(d.mean() - h), float(d.mean() + h)]}


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
summary = {}
for name, (folder, cplx) in RUNS.items():
    rows = []
    for f in sorted((REPO / folder / "per_image").glob("image_*/members.npz")):
        m = json.loads((f.parent / "metrics.json").read_text())
        stack, gt, fe, mp = load(f)
        mp = np.minimum(mp, CAP)
        rows.append({"random": float(mp.mean()), "K=1": float(mp[0]), "select": float(mp[int(fe.argmin())]),
                     "equal": score(fused(stack, fe, math.inf), gt, cplx),
                     "softmax": min(m["methods"]["fe_softmax"]["psnr"], CAP), "oracle": float(mp.max()),
                     "random_pick_fail": float(np.mean(mp < 15)), "K1_fail": float(mp[0] < 15)})
    g = lambda k: np.array([r[k] for r in rows])
    summary[name] = {"images": len(rows), "means": {k: float(g(k).mean()) for k in ("random", "K=1", "select", "equal", "softmax", "oracle")},
                     "select-random": ci(g("select") - g("random")), "equal-random": ci(g("equal") - g("random")),
                     "softmax-equal": ci(g("softmax") - g("equal")), "softmax-random": ci(g("softmax") - g("random")),
                     "oracle-random": ci(g("oracle") - g("random")),
                     "failures_random_expected": float(g("random_pick_fail").sum()), "failures_K1": float(g("K1_fail").sum())}
    s = summary[name]
    print(f"{name:28s} " + " ".join(f"{k} {v:.2f}" for k, v in s["means"].items()) +
          f" | sel-rnd {s['select-random']['mean']:+.2f} [{s['select-random']['ci'][0]:.2f},{s['select-random']['ci'][1]:.2f}]"
          f" eq-rnd {s['equal-random']['mean']:+.2f} [{s['equal-random']['ci'][0]:.2f},{s['equal-random']['ci'][1]:.2f}]"
          f" sm-eq {s['softmax-equal']['mean']:+.2f} [{s['softmax-equal']['ci'][0]:.2f},{s['softmax-equal']['ci'][1]:.2f}]"
          f" orc-rnd {s['oracle-random']['mean']:+.2f}")
(out / "decomposition.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

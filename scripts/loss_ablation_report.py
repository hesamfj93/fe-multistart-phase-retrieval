#!/usr/bin/env python
"""Report and decision rule of the loss-form ablation (LOSS_ABLATION_PLAN.md).

Reads the ten development runs results/loss_ablation/{real,complex}_{frozen,amp,ampflat01,ampflat,
ampflat10} and the stored frozen runs of the spectral-weight ablation, summarizes the five starts of
each image, and applies the decision rule fixed in the plan before the runs:

    noise reference r(t) = |mean start PSNR(frozen, t) - mean start PSNR(stored frozen, t)|;
    a variant V is "materially better" on an object type t if
        median start FE(V, t)   <= 0.5 * median start FE(frozen, t)            and
        mean start PSNR(V, t)   >= mean start PSNR(frozen, t) + max(1.0 dB, r(t));
    V qualifies if it is materially better on at least one object type and its mean start
    PSNR on the other type is at least that of the frozen design minus 0.5 dB.

    Outcome A: no variant qualifies. The frozen design stays.
    Outcome B: the qualifying variant with the highest mean start PSNR, averaged over the two
               object types, is reported as a better base solver on the development images.

A start whose PSNR or FE is not finite counts as PSNR 0 dB and FE 1 (the FE of a zero field) and
is counted. A variant with an incomplete run does not qualify; an incomplete frozen run stops the
report without a decision. Also reported, without a decision: the gains of selection and
FE-softmax over the mean PSNR of the five starts, and of FE-softmax over K=1.

PSNR values are capped at 60 dB; a start or reconstruction below 15 dB is a failure.

    python scripts/loss_ablation_report.py --root results/loss_ablation \
        --stored results/spectral_ablation --out results/loss_ablation/report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VARIANTS = ("frozen", "amp", "ampflat01", "ampflat", "ampflat10")
TYPES = ("real", "complex")
N_IMAGES = 8
CAP, FAIL = 60.0, 15.0
FE_RATIO, PSNR_GAIN, PSNR_TOL = 0.5, 1.0, 0.5


def load_run(run_dir: Path) -> list[dict]:
    """Per-image metrics.json of a run, completed images only, ordered by image id."""
    out = []
    for mj in sorted((run_dir / "per_image").glob("image_*/metrics.json")):
        m = json.loads(mj.read_text(encoding="utf-8"))
        if m.get("status") == "ok":
            out.append(m)
    return out


def _clean(v, bad):
    x = np.asarray(v, dtype=float)
    n = int((~np.isfinite(x)).sum())
    return np.where(np.isfinite(x), x, bad), n


def summarize(ms: list[dict]) -> dict:
    """Start-level and aggregate statistics of one run (five starts per image)."""
    nonfinite = 0
    fe_all, ps_all, k1, fused, sel, oracle, sd, mean_start = [], [], [], [], [], [], [], []
    for m in ms:
        fe, a = _clean(m["member_fe"], 1.0)
        ps, b = _clean(m["member_psnr"], 0.0)
        nonfinite += max(a, b)
        ps = np.minimum(ps, CAP)
        fe_all += fe.tolist(); ps_all += ps.tolist()
        g = lambda k: float(min(_clean([m["methods"][k]["psnr"]], 0.0)[0][0], CAP))  # noqa: E731
        k1.append(g("k1")); fused.append(g("fe_softmax")); sel.append(g("best_single_by_fe"))
        oracle.append(float(ps.max())); sd.append(float(np.std(ps, ddof=1))); mean_start.append(float(ps.mean()))
    fe_all, ps_all = np.array(fe_all), np.array(ps_all)
    k1, fused, sel, mean_start = map(np.array, (k1, fused, sel, mean_start))
    return {
        "n_images": len(ms),
        "n_starts": int(fe_all.size),
        "nonfinite_starts": nonfinite,
        "median_start_fe": float(np.median(fe_all)),
        "mean_start_psnr": float(ps_all.mean()),
        "start_failures": int((ps_all < FAIL).sum()),
        "mean_within_image_sd_db": float(np.mean(sd)),
        "mean_k1_psnr": float(k1.mean()),
        "mean_selection_psnr": float(sel.mean()),
        "mean_fe_softmax_psnr": float(fused.mean()),
        "mean_best_start_psnr": float(np.mean(oracle)),
        "fe_softmax_failures": int((fused < FAIL).sum()),
        "mean_gain_fe_softmax_vs_k1_db": float((fused - k1).mean()),
        "mean_gain_selection_vs_mean_start_db": float((sel - mean_start).mean()),
        "mean_gain_fe_softmax_vs_mean_start_db": float((fused - mean_start).mean()),
    }


def decide(s: dict, noise_ref: dict) -> dict:
    """Apply the decision rule of the plan to summaries s[type][variant] (None if incomplete)."""
    rows = {}
    for v in VARIANTS[1:]:
        if any(s[t].get(v) is None for t in TYPES):
            rows[v] = {"incomplete": True, "qualifies": False}
            continue
        better, not_worse = {}, {}
        for t in TYPES:
            f, x = s[t]["frozen"], s[t][v]
            gain_needed = max(PSNR_GAIN, noise_ref[t])
            better[t] = (x["median_start_fe"] <= FE_RATIO * f["median_start_fe"]
                         and x["mean_start_psnr"] >= f["mean_start_psnr"] + gain_needed)
            not_worse[t] = x["mean_start_psnr"] >= f["mean_start_psnr"] - PSNR_TOL
        qualifies = any(better[t] and not_worse[o] for t, o in (("real", "complex"), ("complex", "real")))
        rows[v] = {"incomplete": False, "materially_better": better, "not_worse": not_worse, "qualifies": qualifies,
                   "mean_start_psnr_avg": float(np.mean([s[t][v]["mean_start_psnr"] for t in TYPES]))}
    qual = [v for v in rows if rows[v]["qualifies"]]
    selected = max(qual, key=lambda v: rows[v]["mean_start_psnr_avg"]) if qual else None
    return {"variants": rows, "outcome": "B" if selected else "A", "selected": selected}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="results/loss_ablation")
    ap.add_argument("--stored", default="results/spectral_ablation")
    ap.add_argument("--out", default="results/loss_ablation/report")
    a = ap.parse_args()
    root, stored, out = Path(a.root), Path(a.stored), Path(a.out)

    s, missing = {t: {} for t in TYPES}, []
    for t in TYPES:
        for v in VARIANTS:
            ms = load_run(root / f"{t}_{v}")
            if len(ms) != N_IMAGES:
                missing.append(f"{t}_{v}: {len(ms)} of {N_IMAGES} images")
                s[t][v] = None
                continue
            s[t][v] = summarize(ms)
    if any(s[t]["frozen"] is None for t in TYPES):
        print("Incomplete frozen run, no decision:\n  " + "\n  ".join(missing))
        return 1
    ref = {t: summarize(load_run(stored / f"{t}_frozen")) for t in TYPES}
    noise_ref = {t: abs(s[t]["frozen"]["mean_start_psnr"] - ref[t]["mean_start_psnr"]) for t in TYPES}

    d = decide(s, noise_ref)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"summaries": s, "stored_frozen": ref, "noise_reference_db": noise_ref,
                                                  "incomplete": missing, "decision": d,
                                                  "rule": {"fe_ratio": FE_RATIO, "psnr_gain_db": PSNR_GAIN,
                                                           "psnr_tolerance_db": PSNR_TOL}}, indent=2),
                                      encoding="utf-8")
    L = ["# Loss-form ablation, 8 development images", ""]
    for t in TYPES:
        L += [f"## {t} objects", "", f"Noise reference (frozen rerun against stored frozen run): {noise_ref[t]:.2f} dB", "",
              "| variant | median start FE | mean start PSNR | start failures | non-finite | within-image SD | K=1 | selection | FE-softmax | best start | fused failures | sel. - mean start | FE-sm. - mean start | FE-sm. - K=1 |",
              "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for v in VARIANTS:
            x = s[t][v]
            if x is None:
                L.append(f"| {v} | incomplete |" + " |" * 12)
                continue
            L.append(f"| {v} | {x['median_start_fe']:.4f} | {x['mean_start_psnr']:.2f} | "
                     f"{x['start_failures']}/{x['n_starts']} | {x['nonfinite_starts']} | {x['mean_within_image_sd_db']:.2f} | "
                     f"{x['mean_k1_psnr']:.2f} | {x['mean_selection_psnr']:.2f} | {x['mean_fe_softmax_psnr']:.2f} | "
                     f"{x['mean_best_start_psnr']:.2f} | {x['fe_softmax_failures']}/{x['n_images']} | "
                     f"{x['mean_gain_selection_vs_mean_start_db']:+.2f} | {x['mean_gain_fe_softmax_vs_mean_start_db']:+.2f} | "
                     f"{x['mean_gain_fe_softmax_vs_k1_db']:+.2f} |")
        L.append("")
    L += ["## Decision", "", "| variant | materially better (real, complex) | not worse (real, complex) | qualifies |",
          "|---|---|---|---|"]
    for v, r in d["variants"].items():
        if r["incomplete"]:
            L.append(f"| {v} | incomplete | incomplete | False |")
            continue
        L.append(f"| {v} | {r['materially_better']['real']}, {r['materially_better']['complex']} | "
                 f"{r['not_worse']['real']}, {r['not_worse']['complex']} | {r['qualifies']} |")
    L += ["", f"Outcome {d['outcome']}" + (f": selected variant `{d['selected']}`." if d["selected"]
                                         else ": the frozen design stays."), ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

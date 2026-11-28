#!/usr/bin/env python
"""Post hoc analyses requested in the seventh review, from stored results only (no new runs).

Not part of any analysis plan.

1. Robust summaries of the confirmatory comparisons (Study 1 family of 25, C1-C8, N1-N12,
   L1-L12): Hodges-Lehmann estimate of the paired difference with the 95% CI from inverting the
   Wilcoxon signed-rank test (Walsh averages, normal critical value), next to the t-based CI of the
   decision rule. Zero differences: the frozen reports drop them before the Wilcoxon test
   (|d| <= 1e-9, then scipy's default zero_method "wilcox"); the HL estimate and its CI use all
   differences. The p-value with zero_method "pratt" is given as a check.
2. Image-level signals for the eight untrained runs: Spearman correlation with -PSNR of the
   FE-softmax result of (a) its FE against the measurement, (b) the FE of the selected start
   (against -PSNR of the fused result and of the selected start), (c) the disagreement between the
   aligned starts, mean pairwise squared distance over mean squared norm, and (d) one minus the
   mean phase retrieval transfer function (PRTF) of the aligned starts over the detector grid;
   partial Spearman correlation of (a) given (c).
3. When does selection help: Spearman correlation across images between the selection gain
   (PSNR of the lowest-FE start minus the mean start PSNR) and (i) the SD of the start PSNRs and
   (ii) the within-image Spearman correlation of -FE and start PSNR, both needing the ground truth,
   and (iii) the relative FE spread (max - min) / median and (iv) the disagreement (c), both
   observable. Pooled OLS of the gain on SD, rank correlation and their product.
4. Extent of the digits (bounding box of the nonzero ground-truth pixels) and the sampling
   relative to the digit, N / extent.
5. Photon counts of Study 3: expected total counts and counts at high frequencies for
   N_p = 3e4 and 3e3 photons at the brightest pixel.

PSNR capped at 60 dB as in the reports.

    python scripts/posthoc_review7.py --out results/posthoc_review7
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from pr_uq.physics.forward import forward_field  # noqa: E402
import study3_report as s3  # noqa: E402

CAP = 60.0
RUNS8 = {  # name: (folder, complex object)
    "S1 real, no noise": ("results/stage2_mnist_heldout", False),
    "S2 complex, no noise": ("results/stage3_complex_heldout", True),
    "S3 ours real, moderate": ("results/study3/real_ours_moderate", False),
    "S3 ours real, strong": ("results/study3/real_ours_strong", False),
    "S3 ours complex, moderate": ("results/study3/complex_ours_moderate", True),
    "S3 ours complex, strong": ("results/study3/complex_ours_strong", True),
    "S3 Net-ADM real, moderate": ("results/study3/real_netadm_moderate", False),
    "S3 Net-ADM real, strong": ("results/study3/real_netadm_strong", False),
}


# ------------------------------------------------------------------------------------- helpers
def load_metrics(folder: str) -> dict:
    return s3.load_run(REPO / folder)


def psnr_of(run: dict, method: str) -> dict:
    return {i: min(float(m["methods"][method]["psnr"]), CAP) for i, m in run.items()}


def hodges_lehmann(d: np.ndarray) -> dict:
    d = np.asarray(d, float)
    n = len(d)
    i, j = np.triu_indices(n)
    w = np.sort((d[i] + d[j]) / 2.0)
    nw = len(w)
    z = stats.norm.ppf(0.975)
    c = int(math.floor(nw / 2.0 - z * math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)))
    c = max(c, 0)
    return {"hl": float(np.median(w)), "hl_ci": [float(w[c]), float(w[nw - c - 1])]}


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
    nz = d[np.abs(d) > 1e-9]
    p = float(stats.wilcoxon(nz).pvalue) if len(nz) else 1.0
    p_pratt = float(stats.wilcoxon(d, zero_method="pratt").pvalue) if len(nz) else 1.0
    return {"n": n, "mean": float(d.mean()), "t_ci": [float(d.mean() - h), float(d.mean() + h)],
            "median": float(np.median(d)), **hodges_lehmann(d),
            "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum()), "equal": int((np.abs(d) <= 1e-9).sum()),
            "p": p, "p_pratt": p_pratt}


def holm(p: list[float]) -> list[float]:
    return [float(x) for x in s3.holm(np.asarray(p, float))]


def family(rows: list[tuple[str, dict, dict]], direction_required: bool) -> list[dict]:
    out = []
    for tid, a, b in rows:
        ids = sorted(set(a) & set(b))
        r = paired(np.array([a[i] for i in ids]), np.array([b[i] for i in ids]))
        out.append({"id": tid, **r})
    for r, ph, pp in zip(out, holm([r["p"] for r in out]), holm([r["p_pratt"] for r in out])):
        r["p_holm"], r["p_holm_pratt"] = ph, pp

        def claim(ci, p):
            excl = ci[0] > 0 or ci[1] < 0
            if not (excl and p < 0.05):
                return "no claim"
            if direction_required and ci[1] < 0:
                return "no claim (other direction)"
            return "first better" if ci[0] > 0 else "second better"
        r["decision_t"] = claim(r["t_ci"], ph)
        r["decision_hl"] = claim(r["hl_ci"], ph)
        r["decision_hl_pratt"] = claim(r["hl_ci"], pp)
    return out


# --------------------------------------------------------------------- 1. robust summaries
def confirmatory() -> dict:
    res = {}
    # Study 1: the 25 comparisons of its report, in the order of Table J.2
    u = load_metrics("results/stage2_mnist_heldout")
    lo = load_metrics("results/stage2_mnist_heldout_k1long")
    bl = load_metrics("results/stage2_mnist_heldout_baselines")
    P = {k: psnr_of(u, k) for k in ("k1", "uniform", "median", "best_single_by_fe", "fe_softmax")}
    P["k1_long"] = psnr_of(lo, "k1_long")
    for k in ("hio_supp_s1", "hio_supp_best5", "hio_realpos_s1", "hio_realpos_best5",
              "raar_supp_s1", "raar_supp_best5", "raar_realpos_s1", "raar_realpos_best5"):
        P[k] = psnr_of(bl, k)
    sel, fs = "best_single_by_fe", "fe_softmax"
    s1 = [(sel, "k1"), (fs, "k1"), ("uniform", "k1"), ("median", "k1"), (fs, "uniform"), (fs, "median"), (sel, fs),
          (fs, "k1_long"), (sel, "k1_long")]
    for c in ("hio_supp", "hio_realpos", "raar_supp", "raar_realpos"):
        if c.startswith("raar_supp"):
            pass
        s1 += [(fs, f"{c}_s1"), (sel, f"{c}_s1"), (fs, f"{c}_best5"), (sel, f"{c}_best5")]
    # Table J.2 order: 10-13 HIO supp, 14-17 HIO r+n, 18-21 RAAR supp, 22-25 RAAR r+n
    rows = [(str(k + 1), P[a], P[b]) for k, (a, b) in enumerate(s1)]
    res["study1"] = family(rows, direction_required=True)
    for r, (a, b) in zip(res["study1"], s1):
        r["comparison"] = f"{a} - {b}"

    # Study 2: C1-C8
    u = load_metrics("results/stage3_complex_heldout")
    lo = load_metrics("results/stage3_complex_heldout_k1long")
    bl = load_metrics("results/stage3_complex_heldout_baselines")
    Q = {k: psnr_of(u, k) for k in ("k1", sel, fs)}
    Q["k1_long"] = psnr_of(lo, "k1_long")
    for k in ("hio_supp_best5", "raar_supp_best5", "hio_sw_best5", "raar_sw_best5"):
        Q[k] = psnr_of(bl, k)
    s2 = [(fs, "k1"), (sel, "k1"), (fs, "k1_long"), (sel, "k1_long"), (fs, "hio_supp_best5"), (fs, "raar_supp_best5"),
          (fs, "hio_sw_best5"), (fs, "raar_sw_best5")]
    res["study2"] = family([(f"C{k + 1}", Q[a], Q[b]) for k, (a, b) in enumerate(s2)], direction_required=True)
    for r, (a, b) in zip(res["study2"], s2):
        r["comparison"] = f"{a} - {b}"

    # Study 3: N1-N12, as in scripts/study3_report.py
    runs = {w: load_metrics(f"results/study3/{w}") for w in
            [f"{t}_{s}_{lv}" for t, s in (("real", "ours"), ("complex", "ours"), ("real", "netadm")) for lv in s3.LEVELS]
            + [f"real_hio81_{lv}" for lv in s3.LEVELS] + [f"complex_raar50_{lv}" for lv in s3.LEVELS]}

    def bof(run, key, k):
        ids = sorted(run)
        v = s3.best_of_first(run, ids, key, k)[0]
        return {i: float(x) for i, x in zip(ids, v)}
    rows, labels = [], []
    for t in ("real", "complex"):
        for lv in s3.LEVELS:
            r = runs[f"{t}_ours_{lv}"]
            rows.append((psnr_of(r, fs), psnr_of(r, "k1"))); labels.append(f"ours {t} {lv}: FE-softmax - K=1")
    for lv in s3.LEVELS:
        r = runs[f"real_netadm_{lv}"]
        rows.append((psnr_of(r, fs), psnr_of(r, "k1"))); labels.append(f"Net-ADM real {lv}: FE-softmax - K=1")
    for t in ("real", "complex"):
        for lv in s3.LEVELS:
            cr = runs[f"real_hio81_{lv}"] if t == "real" else runs[f"complex_raar50_{lv}"]
            rows.append((psnr_of(runs[f"{t}_ours_{lv}"], fs), bof(cr, s3.CLASSICAL_KEY[t], s3.K_EQ[f"{t}_ours"])))
            labels.append(f"ours {t} {lv}: FE-softmax - classical best of {s3.K_EQ[f'{t}_ours']}")
    for lv in s3.LEVELS:
        rows.append((psnr_of(runs[f"real_netadm_{lv}"], fs), bof(runs[f"real_hio81_{lv}"], "hio_realpos", 22)))
        labels.append(f"Net-ADM real {lv}: FE-softmax - HIO best of 22")
    res["study3"] = family([(f"N{k + 1}", a, b) for k, (a, b) in enumerate(rows)], direction_required=False)
    for r, lab in zip(res["study3"], labels):
        r["comparison"] = lab

    # Compute-matched control of Study 3: L1-L12
    rows, labels = [], []
    order = ["real_ours_moderate", "real_ours_strong", "complex_ours_moderate", "complex_ours_strong",
             "real_netadm_moderate", "real_netadm_strong"]
    longs = {w: psnr_of(load_metrics(f"results/study3_long/{w}"), "k1_long") for w in order}
    for rule in (fs, sel):
        for w in order:
            rows.append((psnr_of(runs[w], rule), longs[w])); labels.append(f"{w}: {rule} - k1_long")
    res["long"] = family([(f"L{k + 1}", a, b) for k, (a, b) in enumerate(rows)], direction_required=False)
    for r, lab in zip(res["long"], labels):
        r["comparison"] = lab
    return res


# ------------------------------------------------------------- 2./3. signals and gain predictors
def fe_against(x: torch.Tensor, y: torch.Tensor) -> float:
    a = forward_field(x, oversample=2).abs()
    s = y.clamp_min(0).sqrt()
    return float((a - s).norm() / s.norm())


def disagreement(al: torch.Tensor) -> float:
    k = al.shape[0]
    num = [float((al[i] - al[j]).abs().pow(2).sum()) for i in range(k) for j in range(i + 1, k)]
    den = float(al.abs().pow(2).sum(dim=(1, 2, 3)).mean())
    return float(np.mean(num) / den)


def prtf_gap(al: torch.Tensor) -> float:
    F = forward_field(al, oversample=2)                      # (K, 1, N, N)
    num = F.sum(dim=0).abs()
    den = F.abs().sum(dim=0).clamp_min(1e-12)
    return float(1.0 - (num / den).mean())


def partial_spearman(x, y, z) -> float:
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    def res(a, b):
        A = np.c_[np.ones_like(b), b]
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    return float(stats.pearsonr(res(rx, rz), res(ry, rz))[0])


def per_image_signals() -> tuple[dict, dict, list]:
    sig, gain, pooled = {}, {}, []
    for name, (folder, cplx) in RUNS8.items():
        rows = []
        for f in sorted((REPO / folder / "per_image").glob("image_*/members.npz")):
            m = json.loads((f.parent / "metrics.json").read_text())
            z = np.load(f)
            ag = np.load(f.parent / ("aggregates_v2.npz" if (f.parent / "aggregates_v2.npz").exists() else "aggregates.npz"))
            y = torch.from_numpy(z["measurement"]).float()
            al = torch.from_numpy(z["stack_aligned__real"] + 1j * z["stack_aligned__imag"]).to(torch.complex64)
            cx = lambda k: torch.from_numpy(ag[f"{k}__real"] + 1j * ag[f"{k}__imag"]).to(torch.complex64)
            fe = np.asarray(z["member_fe"], float)
            sp = np.minimum(np.asarray(z["member_psnr"], float), CAP)
            jsel = int(fe.argmin())
            rho = stats.spearmanr(-fe, sp)[0] if np.ptp(sp) > 1e-9 else np.nan
            rows.append({
                "psnr_fs": min(m["methods"]["fe_softmax"]["psnr"], CAP),
                "psnr_sel": min(m["methods"]["best_single_by_fe"]["psnr"], CAP),
                "fe_fs": fe_against(cx("recon_fe_softmax"), y),
                "fe_sel": float(fe[jsel]),
                "dis": disagreement(al), "prtf_gap": prtf_gap(al),
                "gain_sel": float(sp[jsel] - sp.mean()), "sd_psnr": float(sp.std(ddof=1)), "rho": float(rho),
                "fe_spread": float((fe.max() - fe.min()) / np.median(fe)),
            })
        g = lambda k: np.array([r[k] for r in rows])
        sc = lambda a, b: float(stats.spearmanr(a, b)[0])
        sig[name] = {
            "n": len(rows),
            "median_fe_fused": float(np.median(g("fe_fs"))), "median_fe_selected": float(np.median(g("fe_sel"))),
            "fe_fused": sc(g("fe_fs"), -g("psnr_fs")),
            "fe_selected_vs_fused_psnr": sc(g("fe_sel"), -g("psnr_fs")),
            "fe_selected_vs_selected_psnr": sc(g("fe_sel"), -g("psnr_sel")),
            "disagreement": sc(g("dis"), -g("psnr_fs")),
            "prtf_gap": sc(g("prtf_gap"), -g("psnr_fs")),
            "fe_fused_partial_given_disagreement": partial_spearman(g("fe_fs"), -g("psnr_fs"), g("dis")),
            "spearman_fe_fused_disagreement": sc(g("fe_fs"), g("dis")),
        }
        ok = ~np.isnan(g("rho"))
        gain[name] = {
            "mean_gain_sel": float(g("gain_sel").mean()),
            "sd_psnr": sc(g("gain_sel"), g("sd_psnr")),
            "rho": sc(g("gain_sel")[ok], g("rho")[ok]),
            "fe_spread": sc(g("gain_sel"), g("fe_spread")),
            "disagreement": sc(g("gain_sel"), g("dis")),
        }
        for r in rows:
            if not np.isnan(r["rho"]):
                pooled.append((name, r["gain_sel"], r["sd_psnr"], r["rho"]))
    return sig, gain, pooled


def ols(pooled: list) -> dict:
    gn = np.array([p[1] for p in pooled]); sd = np.array([p[2] for p in pooled]); rho = np.array([p[3] for p in pooled])
    X = np.c_[np.ones_like(sd), sd, rho, sd * rho]
    b, *_ = np.linalg.lstsq(X, gn, rcond=None)
    r2 = 1 - ((gn - X @ b) ** 2).sum() / ((gn - gn.mean()) ** 2).sum()
    X2 = np.c_[np.ones_like(sd), sd * rho]
    b2, *_ = np.linalg.lstsq(X2, gn, rcond=None)
    r2b = 1 - ((gn - X2 @ b2) ** 2).sum() / ((gn - gn.mean()) ** 2).sum()
    return {"n": len(gn), "coef_const_sd_rho_sdxrho": [float(v) for v in b], "r2": float(r2),
            "coef_const_sdxrho": [float(v) for v in b2], "r2_product_only": float(r2b)}


# -------------------------------------------------------------------- 4./5. digits and photons
def digits_and_photons() -> dict:
    ext, s3gt = [], []
    for folder in ("results/stage2_mnist_heldout", "results/stage3_complex_heldout",
                   "results/study3/real_ours_moderate", "results/study3/complex_ours_moderate"):
        for f in sorted((REPO / folder / "per_image").glob("image_*/members.npz")):
            z = np.load(f)
            g = z["gt"] if "gt" in z.files else z["gt__real"] + 1j * z["gt__imag"]
            a = np.abs(g.squeeze()) > 0
            rr, cc = np.where(a.any(1))[0], np.where(a.any(0))[0]
            ext.append((rr[-1] - rr[0] + 1, cc[-1] - cc[0] + 1))
            if "study3" in folder:
                s3gt.append(g)
    e = np.array(ext); mx = e.max(1)
    out = {"images": len(e), "height_median": float(np.median(e[:, 0])), "height_range": [int(e[:, 0].min()), int(e[:, 0].max())],
           "width_median": float(np.median(e[:, 1])), "width_range": [int(e[:, 1].min()), int(e[:, 1].max())],
           "larger_extent_median": float(np.median(mx)), "larger_extent_range": [int(mx.min()), int(mx.max())],
           "N_over_larger_extent_median": float(64 / np.median(mx)),
           "autocorrelation_points_needed_median": float(2 * np.median(mx) - 1)}
    N = 64
    ky, kx = np.meshgrid(np.arange(N) - N // 2, np.arange(N) - N // 2, indexing="ij")
    outer = np.maximum(np.abs(ky), np.abs(kx)) >= N // 4
    for Np in (3e4, 3e3):
        tot, out_mean, below1 = [], [], []
        for g in s3gt:
            yv = forward_field(torch.from_numpy(np.asarray(g)).to(torch.complex64), oversample=2).abs().pow(2).squeeze().numpy()
            c = Np * yv / yv.max()
            tot.append(c.sum()); out_mean.append(c[outer].mean()); below1.append((c < 1).mean())
        out[f"Np={Np:.0e}"] = {"total_median": float(np.median(tot)), "total_range": [float(min(tot)), float(max(tot))],
                               "outer_mean_count_median": float(np.median(out_mean)),
                               "fraction_pixels_below_one_count_median": float(np.median(below1))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    conf = confirmatory()
    (out / "robust_summaries.json").write_text(json.dumps(conf, indent=1))
    for fam, rows in conf.items():
        for r in rows:
            flag = "" if r["decision_t"] == r["decision_hl"] == r["decision_hl_pratt"] else "  <-- differs"
            print(f"{fam:7s} {r['id']:>3s} mean {r['mean']:+7.2f} [{r['t_ci'][0]:+7.2f},{r['t_ci'][1]:+7.2f}]  HL {r['hl']:+7.2f} "
                  f"[{r['hl_ci'][0]:+7.2f},{r['hl_ci'][1]:+7.2f}]  pH {r['p_holm']:.2g} pratt {r['p_holm_pratt']:.2g} "
                  f"{r['better']}/{r['worse']}/{r['equal']}  {r['decision_t']} | {r['decision_hl']}{flag}")
    sig, gain, pooled = per_image_signals()
    reg = ols(pooled)
    dp = digits_and_photons()
    (out / "signals_and_gain.json").write_text(json.dumps({"signals": sig, "gain": gain, "ols": reg}, indent=1))
    (out / "digits_photons.json").write_text(json.dumps(dp, indent=1))
    for k, v in sig.items():
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
    for k, v in gain.items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    print(reg)
    print(json.dumps(dp, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

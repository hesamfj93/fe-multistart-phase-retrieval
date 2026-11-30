#!/usr/bin/env python
"""Report of the fourth study (STUDY4_PLAN.md): held-out test of the amplitude-loss variant ampflat10.

Inputs are the run folders of configs/study4 under --root:
    {real,complex}_ampflat10        K = 5, amplitude loss x 0.73, no spectral weight
    {real,complex}_ampflat10_long   one start (seed 0) of ampflat10 with 15000 iterations
    {real,complex}_frozen           K = 5, frozen design of Studies 1 and 2
    real_hio81, complex_raar50      classical, all starts stored

PSNR is the metric stored by the runners (real objects: PSNR of the aligned real image; complex
objects: complex PSNR), capped at 60 dB. Below 15 dB is a failure. A start whose PSNR or FE is not
finite counts as PSNR 0 dB and FE +inf, so it is never selected; selection is therefore computed here
from the stored starts (it equals the runner's best_single_by_fe whenever all starts are finite). A
stored aggregate (K=1, FE-softmax, uniform, median, k1_long) that is not finite counts as 0 dB.
Classical: best of the first K starts by FE, as in Study 3.

Confirmatory family M1 to M12 (Holm over the twelve two-sided Wilcoxon p values; a difference is
claimed only if the Holm p is below 0.05 and the t-based 95% CI of the mean difference excludes zero).
M13 (outside the family): one-sided Spearman test that the FE of the selected start rises as its PSNR
falls, with a percentile bootstrap interval.

    python scripts/study4_report.py --root results/study4 --out results/study4/report

--n-images below 50 is only for checks of this script on a few development images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

CAP, FAIL = 60.0, 15.0
GOOD, POOR = 35.0, 20.0           # descriptive start classes (STUDY4_PLAN.md, descriptive analyses)
N_BOOT, BOOT_SEED = 10_000, 20261130
TYPES = ("real", "complex")
K_EQ = {"real": 81, "complex": 50}            # Study 3 values, results/study3_dev/timing.json
CLASSICAL_RUN = {"real": "real_hio81", "complex": "complex_raar50"}
CLASSICAL_KEY = {"real": "hio_realpos", "complex": "raar_sw"}
CLASSICAL_NAME = {"real": "HIO real/nonneg", "complex": "RAAR shrinkwrap"}
AGGS = ("k1", "fe_softmax", "uniform", "median")
AGG_NAME = {"k1": "K=1", "selection": "selection", "fe_softmax": "FE-softmax", "uniform": "uniform",
            "median": "median"}


# ---------------------------------------------------------------------------------------------
# loading and per-image values
# ---------------------------------------------------------------------------------------------

def load_run(d: Path) -> dict:
    """Completed images of a run folder, keyed by MNIST test index."""
    out = {}
    for mj in sorted((d / "per_image").glob("image_*/metrics.json")):
        m = json.loads(mj.read_text(encoding="utf-8"))
        if m.get("status") == "ok":
            out[int(m["mnist_test_index"])] = m
    return out


def _psnr(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.minimum(np.where(np.isfinite(x), x, 0.0), CAP)


def starts(m: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Start FE and capped PSNR of one image, non-finite starts as FE +inf and PSNR 0 dB."""
    fe, ps = np.asarray(m["member_fe"], dtype=float), np.asarray(m["member_psnr"], dtype=float)
    ok = np.isfinite(fe) & np.isfinite(ps)
    return np.where(ok, fe, np.inf), _psnr(np.where(ok, ps, 0.0)), int((~ok).sum())


def selection(fe: np.ndarray, ps: np.ndarray, k: int | None = None) -> tuple[float, float]:
    k = len(fe) if k is None else k
    j = int(np.argmin(fe[:k]))
    return float(ps[j]), float(fe[j])


def untrained(run: dict, ids: list[int]) -> dict:
    """Per-image arrays of a K = 5 run."""
    v = {a: np.array([_psnr([run[i]["methods"][a]["psnr"]])[0] for i in ids]) for a in AGGS}
    fe_l, ps_l, nonfinite, mism = [], [], 0, 0
    for i in ids:
        fe, ps, n_bad = starts(run[i])
        fe_l.append(fe); ps_l.append(ps); nonfinite += n_bad
        if n_bad == 0 and int(np.argmin(fe)) != int(run[i]["best_single_index"]):
            mism += 1
    fe, ps = np.array(fe_l), np.array(ps_l)
    sel = [selection(f, p) for f, p in zip(fe, ps)]
    v["selection"] = np.array([s[0] for s in sel])
    v["selection_fe"] = np.array([s[1] for s in sel])
    v["mean_start"], v["best_start"] = ps.mean(axis=1), ps.max(axis=1)
    v["start_fe"], v["start_psnr"] = fe, ps
    v["nonfinite_starts"], v["selection_mismatch"] = nonfinite, mism
    v["lowest_fe_is_best"] = int(sum(int(np.argmin(f)) == int(np.argmax(p)) for f, p in zip(fe, ps)))
    v["runtime_s"] = float(np.mean([run[i].get("runtime_total_s", np.nan) for i in ids]))
    return v


def long_values(run: dict, ids: list[int]) -> dict:
    ps = np.array([_psnr([run[i]["methods"]["k1_long"]["psnr"]])[0] for i in ids])
    return {"k1_long": ps, "runtime_s": float(np.mean([run[i].get("runtime_total_s", np.nan) for i in ids]))}


def best_of_first(run: dict, ids: list[int], key: str, k: int) -> np.ndarray:
    """PSNR of the lowest-FE start among the first k classical starts (seeds 0 .. k-1)."""
    out = []
    for i in ids:
        st = run[i]["starts"][key]
        fe = np.asarray(st["start_fe"][:k], dtype=float)
        ps = np.asarray(st["start_psnr"][:k], dtype=float)
        if len(fe) < k:
            raise SystemExit(f"image {i}: {key} has {len(fe)} starts, {k} needed")
        ok = np.isfinite(fe) & np.isfinite(ps)
        fe, ps = np.where(ok, fe, np.inf), _psnr(np.where(ok, ps, 0.0))
        out.append(ps[int(np.argmin(fe))])
    return np.array(out)


# ---------------------------------------------------------------------------------------------
# statistics (as in scripts/study3_report.py)
# ---------------------------------------------------------------------------------------------

def paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    nz = d[np.abs(d) > 1e-9]
    p = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {"n": n, "mean": float(d.mean()), "ci": [float(d.mean() - t * se), float(d.mean() + t * se)],
            "median": float(np.median(d)), "first_better": int((d > 1e-9).sum()),
            "second_better": int((d < -1e-9).sum()), "p_wilcoxon": p}


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p, kind="stable")
    adj, run = np.empty(len(p)), 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[idx]))
        adj[idx] = run
    return adj


def decide(r: dict, p_holm: float) -> str:
    if p_holm >= 0.05:
        return "no claim"
    if r["mean"] > 0 and r["ci"][0] > 0:
        return "first better"
    if r["mean"] < 0 and r["ci"][1] < 0:
        return "second better"
    return "no claim"


def spearman_fe(fe: np.ndarray, psnr: np.ndarray, rng) -> dict:
    ok = np.isfinite(fe)
    fe, psnr = fe[ok], psnr[ok]
    rho, p_two = stats.spearmanr(fe, -psnr)
    p_one = p_two / 2 if rho > 0 else 1 - p_two / 2
    idx = rng.integers(0, len(fe), size=(N_BOOT, len(fe)))
    boot = [stats.spearmanr(fe[j], -psnr[j])[0] for j in idx]
    return {"n": int(len(fe)), "rho": float(rho), "p_one_sided": float(p_one),
            "ci95": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))]}


def describe(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "median": float(np.median(x)), "failures": int((x < FAIL).sum())}


# ---------------------------------------------------------------------------------------------
# descriptive helpers
# ---------------------------------------------------------------------------------------------

def start_classes(v: dict) -> dict:
    fe, ps = v["start_fe"], v["start_psnr"]
    good, poor = ps >= GOOD, ps < POOR
    return {"starts": int(ps.size),
            "share_starts_good": float(good.mean()), "share_starts_poor": float(poor.mean()),
            "share_images_with_good_start": float(good.any(axis=1).mean()),
            "largest_fe_good": float(fe[good].max()) if good.any() else None,
            "smallest_fe_poor": float(fe[poor].min()) if poor.any() else None,
            "selection_first_k": {str(k): float(np.mean([selection(f, p, k)[0] for f, p in zip(fe, ps)]))
                                  for k in range(1, fe.shape[1] + 1)}}


def trajectory(run_dir: Path) -> dict | None:
    """Mean start FE (against the ground-truth magnitude, equal to the measurement here) per logged step."""
    files = sorted((run_dir / "per_image").glob("image_*/member_logs/member_*.json"))
    if not files:
        return None
    L = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    n = min(len(x["steps"]) for x in L)
    fe = np.array([x["fe_curve_vs_gt_magnitude"][:n] for x in L], float)
    fe = np.where(np.isfinite(fe), fe, np.nan)
    return {"n_starts": len(L), "steps": L[0]["steps"][:n], "mean_start_fe": np.nanmean(fe, 0).tolist(),
            "mean_clipped_fraction": float(np.mean([x["clipped_iterations"] / x["iterations"] for x in L]))}


def _at(tr: dict, step: int) -> float:
    j = int(np.argmin(np.abs(np.asarray(tr["steps"]) - step)))
    return tr["mean_start_fe"][j]


# ---------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-images", type=int, default=50, help="images per run; below 50 only for checks")
    a = ap.parse_args(argv)
    root, out, n_exp = Path(a.root), Path(a.out), a.n_images
    rng = np.random.default_rng(BOOT_SEED)

    names = [f"{t}_{v}" for t in TYPES for v in ("ampflat10", "ampflat10_long", "frozen")]
    names += [CLASSICAL_RUN[t] for t in TYPES]
    runs, missing = {}, []
    for w in names:
        r = load_run(root / w)
        if len(r) != n_exp:
            missing.append(f"{w}: {len(r)} of {n_exp} images")
        runs[w] = r
    if missing:
        print("Incomplete runs, no report:\n  " + "\n  ".join(missing))
        return 1
    ids = {}
    for t in TYPES:
        sets = [set(runs[f"{t}_{v}"]) for v in ("ampflat10", "ampflat10_long", "frozen")] + [set(runs[CLASSICAL_RUN[t]])]
        if any(s != sets[0] for s in sets):
            print(f"{t}: the runs do not cover the same images, no report")
            return 1
        ids[t] = sorted(sets[0])

    U = {t: {"ampflat10": untrained(runs[f"{t}_ampflat10"], ids[t]),
             "frozen": untrained(runs[f"{t}_frozen"], ids[t]),
             "long": long_values(runs[f"{t}_ampflat10_long"], ids[t]),
             "classical": best_of_first(runs[CLASSICAL_RUN[t]], ids[t], CLASSICAL_KEY[t], K_EQ[t])} for t in TYPES}

    # ---- confirmatory family M1 to M12 -------------------------------------------------------
    spec = []
    for t in TYPES:
        spec.append((t, "ampflat10 selection vs ampflat10 K=1", lambda u: (u["ampflat10"]["selection"], u["ampflat10"]["k1"])))
    for t in TYPES:
        spec.append((t, "ampflat10 selection vs ampflat10_long", lambda u: (u["ampflat10"]["selection"], u["long"]["k1_long"])))
    for t in TYPES:
        spec.append((t, "ampflat10 mean start vs frozen mean start", lambda u: (u["ampflat10"]["mean_start"], u["frozen"]["mean_start"])))
    for t in TYPES:
        spec.append((t, "ampflat10 selection vs frozen FE-softmax", lambda u: (u["ampflat10"]["selection"], u["frozen"]["fe_softmax"])))
    for t in TYPES:
        spec.append((t, "ampflat10 selection vs ampflat10 FE-softmax", lambda u: (u["ampflat10"]["selection"], u["ampflat10"]["fe_softmax"])))
    for t in TYPES:
        spec.append((t, f"ampflat10 selection vs {CLASSICAL_NAME[t]} best of {K_EQ[t]}",
                     lambda u: (u["ampflat10"]["selection"], u["classical"])))
    tests = []
    for i, (t, label, f) in enumerate(spec, start=1):
        x, y = f(U[t])
        tests.append({"id": f"M{i}", "objects": t, "comparison": label, **paired(x, y)})
    adj = holm(np.array([x["p_wilcoxon"] for x in tests]))
    for x, p in zip(tests, adj):
        x["p_holm"] = float(p)
        x["decision"] = decide(x, p)

    # ---- M13 ---------------------------------------------------------------------------------
    m13 = {t: spearman_fe(U[t]["ampflat10"]["selection_fe"], U[t]["ampflat10"]["selection"], rng) for t in TYPES}

    # ---- descriptive -------------------------------------------------------------------------
    desc = {}
    for t in TYPES:
        for v in ("ampflat10", "frozen"):
            u = U[t][v]
            desc[f"{t}_{v}"] = {
                **{AGG_NAME[k]: describe(u[k]) for k in ("k1", "selection", "fe_softmax", "uniform", "median")},
                "best start (oracle)": describe(u["best_start"]), "mean start": describe(u["mean_start"]),
                "lowest FE is best start": u["lowest_fe_is_best"], "median start FE": float(np.median(u["start_fe"])),
                "nonfinite starts": u["nonfinite_starts"], "selection differs from runner": u["selection_mismatch"],
                "runtime_s": u["runtime_s"], "start classes": start_classes(u)}
        desc[f"{t}_ampflat10_long"] = {"k1_long": describe(U[t]["long"]["k1_long"]), "runtime_s": U[t]["long"]["runtime_s"]}
        desc[f"{t}_frozen"]["FE-softmax - K=1 (no test)"] = paired(U[t]["frozen"]["fe_softmax"], U[t]["frozen"]["k1"])
    traj = {f"{t}_{v}": trajectory(root / f"{t}_{v}") for t in TYPES for v in ("ampflat10", "ampflat10_long")}
    classical = {}
    for t in TYPES:
        r = runs[CLASSICAL_RUN[t]]
        n_starts = min(len(r[i]["starts"][CLASSICAL_KEY[t]]["start_fe"]) for i in ids[t])
        ks = sorted({1, 5, 10, 20, K_EQ[t]})
        classical[CLASSICAL_RUN[t]] = {f"best of {k}": describe(best_of_first(r, ids[t], CLASSICAL_KEY[t], k))
                                       for k in ks if k <= n_starts}
        classical[CLASSICAL_RUN[t]]["runtime_s_per_image"] = float(np.mean([r[i].get("runtime_total_s", np.nan) for i in ids[t]]))

    out.mkdir(parents=True, exist_ok=True)
    summary = {"plan": "STUDY4_PLAN.md", "n_images": {t: len(ids[t]) for t in TYPES}, "k_equal_wall_time": K_EQ,
               "tests": tests, "fe_signal_M13": m13, "descriptive": desc, "trajectories": traj,
               "classical": classical}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    L = ["# Fourth study: held-out test of ampflat10", "",
         f"PSNR capped at {CAP:.0f} dB; failure below {FAIL:.0f} dB. Non-finite starts count as 0 dB and FE +inf. "
         "Classical: best of the first K starts by FE.", "",
         "## Confirmatory family (Holm over M1 to M12)", "",
         "| id | objects | comparison | n | mean diff (dB) | 95% CI | median | first / second better | Wilcoxon p | Holm p | decision |",
         "|---|---|---|--:|--:|---|--:|---|--:|--:|---|"]
    for x in tests:
        L.append(f"| {x['id']} | {x['objects']} | {x['comparison']} | {x['n']} | {x['mean']:+.2f} | "
                 f"[{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] | {x['median']:+.2f} | {x['first_better']} / "
                 f"{x['second_better']} | {x['p_wilcoxon']:.2g} | {x['p_holm']:.2g} | {x['decision']} |")
    L += ["", "## M13: FE of the selected start against its PSNR across images (one-sided, not in the Holm family)", "",
          "| objects | n | Spearman(FE, -PSNR) | bootstrap 95% CI | one-sided p |", "|---|--:|--:|---|--:|"]
    for t, x in m13.items():
        L.append(f"| {t} | {x['n']} | {x['rho']:.2f} | [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}] | {x['p_one_sided']:.2g} |")
    L += ["", "## Untrained runs (descriptive): mean PSNR in dB", "",
          "| run | K=1 | selection | FE-softmax | uniform | median | mean start | best start | failures K=1 / sel. / FE-sm. | lowest FE = best start | median start FE | non-finite starts | s per image |",
          "|---|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|"]
    for t in TYPES:
        for v in ("ampflat10", "frozen"):
            x = desc[f"{t}_{v}"]
            L.append(f"| {t}_{v} | {x['K=1']['mean']:.2f} | {x['selection']['mean']:.2f} | {x['FE-softmax']['mean']:.2f} | "
                     f"{x['uniform']['mean']:.2f} | {x['median']['mean']:.2f} | {x['mean start']['mean']:.2f} | "
                     f"{x['best start (oracle)']['mean']:.2f} | {x['K=1']['failures']} / {x['selection']['failures']} / "
                     f"{x['FE-softmax']['failures']} | {x['lowest FE is best start']} | {x['median start FE']:.3f} | "
                     f"{x['nonfinite starts']} | {x['runtime_s']:.0f} |")
    L += ["", "| run | k1_long mean | SD | median | failures | s per image |", "|---|--:|--:|--:|--:|--:|"]
    for t in TYPES:
        x = desc[f"{t}_ampflat10_long"]
        L.append(f"| {t}_ampflat10_long | {x['k1_long']['mean']:.2f} | {x['k1_long']['sd']:.2f} | "
                 f"{x['k1_long']['median']:.2f} | {x['k1_long']['failures']} | {x['runtime_s']:.0f} |")
    L += ["", "## Start classes (descriptive)", "",
          f"| run | starts | share >= {GOOD:.0f} dB | share < {POOR:.0f} dB | images with a start >= {GOOD:.0f} dB | "
          f"largest FE >= {GOOD:.0f} dB | smallest FE < {POOR:.0f} dB | selection among first k = 1..5 |",
          "|---|--:|--:|--:|--:|--:|--:|---|"]
    fmt = lambda z: "n/a" if z is None else f"{z:.3f}"  # noqa: E731
    for t in TYPES:
        for v in ("ampflat10", "frozen"):
            c = desc[f"{t}_{v}"]["start classes"]
            L.append(f"| {t}_{v} | {c['starts']} | {c['share_starts_good']:.2f} | {c['share_starts_poor']:.2f} | "
                     f"{c['share_images_with_good_start']:.2f} | {fmt(c['largest_fe_good'])} | {fmt(c['smallest_fe_poor'])} | "
                     + ", ".join(f"{s:.2f}" for s in c["selection_first_k"].values()) + " |")
    L += ["", "## Frozen design: FE-softmax - K=1 (descriptive, no test)", ""]
    for t in TYPES:
        x = desc[f"{t}_frozen"]["FE-softmax - K=1 (no test)"]
        L.append(f"- {t}: mean {x['mean']:+.2f} dB [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}], first / second better "
                 f"{x['first_better']} / {x['second_better']}")
    L += ["", "## Mean start FE during the optimization (descriptive)", ""]
    for k, tr in traj.items():
        if tr is None:
            L.append(f"- {k}: no member logs")
            continue
        last = tr["steps"][-1]
        marks = [s for s in (1500, 3000, 6000, 9000, 12000, 15000) if s <= last + 1] or [last]
        L.append(f"- {k} ({tr['n_starts']} starts): " + ", ".join(f"step {s} {_at(tr, s):.3f}" for s in marks)
                 + f"; clipped fraction {tr['mean_clipped_fraction']:.3f}")
    L += ["", "## Classical runs (descriptive): mean PSNR (failures)", ""]
    for k, x in classical.items():
        L.append(f"- {k}: " + "; ".join(f"{kk} {vv['mean']:.2f} ({vv['failures']})" for kk, vv in x.items()
                                        if kk.startswith("best")) + f"; {x['runtime_s_per_image']:.0f} s per image")
    L.append("")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

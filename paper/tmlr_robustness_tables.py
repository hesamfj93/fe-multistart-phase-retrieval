#!/usr/bin/env python
"""LaTeX rows for the post hoc robustness tables, from results/posthoc_robustness.

    python paper/tmlr_robustness_tables.py --out <dir>
writes tab_robust.tex, tab_signals.tex, tab_gainpred.tex, tab_thresholds.tex, tab_recog.tex and tab_holm.tex (Study 1 family at full precision;
the Holm-adjusted p equal those of the frozen report, results/stage2_mnist_heldout/report_n100/tables/heldout/
paired_comparison.csv; an earlier version of this table recomputed them from p-values rounded to six decimals).
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "results" / "posthoc_robustness"

NAMES = {"best_single_by_fe": "selection", "fe_softmax": "FE-softmax", "k1": "K=1", "uniform": "uniform",
         "median": "median", "k1_long": r"\texttt{k1\_long}"}
for c, lab in (("hio_supp", "HIO supp."), ("hio_realpos", "HIO r+n"), ("raar_supp", "RAAR supp."),
               ("raar_realpos", "RAAR r+n"), ("hio_sw", "HIO sw."), ("raar_sw", "RAAR sw.")):
    NAMES[f"{c}_s1"] = f"{lab} s1"
    NAMES[f"{c}_best5"] = f"{lab} best5"


def p_fmt(p: float) -> str:
    if p < 1e-6:
        return r"$<10^{-6}$"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    return f"{p:.3f}"


def label(fam: str, r: dict) -> str:
    c = r["comparison"]
    if fam in ("study1", "study2"):
        a, b = c.split(" - ")
        return f"{NAMES[a]} $-$ {NAMES[b]}"
    if fam == "study3":
        run, comp = c.split(": ")
        run = run.replace("moderate", "mod.").replace("complex", "cplx")
        comp = comp.replace("FE-softmax - ", "FE-sm. $-$ ").replace("classical best of", "classical best")
        comp = comp.replace("HIO best of", "HIO best")
        return f"{run}: {comp}"
    run, comp = c.split(": ")
    solver = "Net-ADM" if "netadm" in run else "ours"
    obj = "real" if run.startswith("real") else "cplx"
    lv = "mod." if run.endswith("moderate") else "strong"
    a = "FE-sm." if comp.startswith("fe_softmax") else "selection"
    return rf"{solver} {obj} {lv}: {a} $-$ \texttt{{k1\_long}}"


def decision(r: dict) -> str:
    d = r["decision_t"]
    return {"first better": "first", "second better": "second", "no claim": "none",
            "no claim (other direction)": "none (rev.)"}[d]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    rob = json.loads((SRC / "robust_summaries.json").read_text())
    lines = []
    heads = {"study1": "Study 1 (Table~\\ref{tab:holm1})", "study2": "Study 2, C1--C8",
             "study3": "Study 3, N1--N12", "long": "Compute-matched control of Study 3, L1--L12"}
    n_same = 0
    for fam in ("study1", "study2", "study3", "long"):
        lines.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{heads[fam]}}}}} \\")
        for r in rob[fam]:
            same = r["decision_t"] == r["decision_hl"] == r["decision_hl_pratt"]
            n_same += same
            lines.append(
                f"{r['id']} & {label(fam, r)} & ${r['mean']:+.2f}$ [{r['t_ci'][0]:.2f}, {r['t_ci'][1]:.2f}] & "
                f"${r['hl']:+.2f}$ [{r['hl_ci'][0]:.2f}, {r['hl_ci'][1]:.2f}] & {r['better']}/{r['worse']}/{r['equal']} & "
                f"{p_fmt(r['p_holm'])} / {p_fmt(r['p_holm_pratt'])} & {decision(r)}{'' if same else '*'} \\\\")
    (out / "tab_robust.tex").write_text("\n".join(lines) + "\n")
    print("same decision:", n_same, "of", sum(len(v) for v in rob.values()))

    hyp = {"8": "H1a", "9": "H1b", "12": "H2a", "20": "H2b"}
    tex = {"HIO supp. s1": r"HIO supp.\ \texttt{s1}", "HIO supp. best5": r"HIO supp.\ \texttt{best5}",
           "HIO r+n s1": r"HIO r+n\ \texttt{s1}", "HIO r+n best5": r"HIO r+n\ \texttt{best5}",
           "RAAR supp. s1": r"RAAR supp.\ \texttt{s1}", "RAAR supp. best5": r"RAAR supp.\ \texttt{best5}",
           "RAAR r+n s1": r"RAAR r+n\ \texttt{s1}", "RAAR r+n best5": r"RAAR r+n\ \texttt{best5}"}
    rows = []
    for r in rob["study1"]:
        a, b = (NAMES[x] for x in r["comparison"].split(" - "))
        a, b = tex.get(a, a), tex.get(b, b)
        rows.append(f"{r['id']} & {hyp.get(r['id'], '')} & {a} & {b} & ${r['mean']:+.2f}$ & [{r['t_ci'][0]:.2f}, {r['t_ci'][1]:.2f}] & "
                    f"{r['better']}/{r['worse']} & {p_fmt(r['p'])} & {p_fmt(r['p_holm'])} \\\\")
    (out / "tab_holm.tex").write_text("\n".join(rows) + "\n")

    sg = json.loads((SRC / "signals_and_gain.json").read_text())
    rows = []
    for name, v in sg["signals"].items():
        rows.append(f"{name} & {v['median_fe_fused']:.3f} / {v['median_fe_selected']:.3f} & {v['fe_fused']:.2f} & "
                    f"{v['fe_selected_vs_fused_psnr']:.2f} & {v['fe_selected_vs_selected_psnr']:.2f} & "
                    f"{v['disagreement']:.2f} & {v['prtf_gap']:.2f} & {v['fe_fused_partial_given_disagreement']:.2f} \\\\")
    (out / "tab_signals.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for name, v in sg["gain"].items():
        rows.append(f"{name} & ${v['mean_gain_sel']:+.2f}$ & {v['sd_psnr']:.2f} & {v['rho']:.2f} & "
                    f"{v['fe_spread']:.2f} & {v['disagreement']:.2f} \\\\")
    (out / "tab_gainpred.tex").write_text("\n".join(rows) + "\n")

    rc = json.loads((REPO / "results" / "posthoc_recognizability" / "recognizability.json").read_text())
    rows = []
    for name, v in rc["thresholds"].items():
        cells = [" / ".join(str(v[k][t]) for k in ("k1", "best_single_by_fe", "fe_softmax")) for t in ("12", "15", "18", "20")]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    (out / "tab_thresholds.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for name, v in rc["recognized"].items():
        cl = f"{100 * v['classical']:.0f}" if "classical" in v else "--"
        rows.append(f"{name} & {v['n']} & {100 * v['gt']:.0f} & {100 * v['k1']:.0f} & {100 * v['best_single_by_fe']:.0f} & "
                    f"{100 * v['fe_softmax']:.0f} & {cl} \\\\")
    (out / "tab_recog.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

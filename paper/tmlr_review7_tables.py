#!/usr/bin/env python
"""LaTeX rows for the post hoc tables of the seventh review, from results/posthoc_review7.

    python paper/tmlr_review7_tables.py --out <dir>
writes tab_robust.tex, tab_signals.tex and tab_gainpred.tex.
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "results" / "posthoc_review7"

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
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{heads[fam]}}}}} \\")
        for r in rob[fam]:
            same = r["decision_t"] == r["decision_hl"] == r["decision_hl_pratt"]
            n_same += same
            lines.append(
                f"{r['id']} & {label(fam, r)} & ${r['mean']:+.2f}$ [{r['t_ci'][0]:.2f}, {r['t_ci'][1]:.2f}] & "
                f"${r['hl']:+.2f}$ [{r['hl_ci'][0]:.2f}, {r['hl_ci'][1]:.2f}] & {r['better']}/{r['worse']}/{r['equal']} & "
                f"{p_fmt(r['p_holm'])} / {p_fmt(r['p_holm_pratt'])} & {decision(r)}{'' if same else '*'} \\\\")
    (out / "tab_robust.tex").write_text("\n".join(lines) + "\n")
    print("same decision:", n_same, "of", sum(len(v) for v in rob.values()))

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


if __name__ == "__main__":
    main()

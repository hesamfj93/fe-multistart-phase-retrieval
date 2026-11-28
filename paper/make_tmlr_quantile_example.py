#!/usr/bin/env python
"""Figure 1 of the TMLR manuscript (seventh review): held-out images at three PSNR quantiles.

Rule, fixed before the figure was drawn: among the 100 held-out images of Study 1, the images
whose FE-softmax PSNR is closest to the 10th, 50th and 90th percentile of the study (ties: lowest
rank). For each, the ground truth, the five raw starts of our solver with their FE and PSNR after
alignment, the FE-softmax result and the lowest-FE of five HIO starts with the real and
nonnegative constraint (Study 1 baselines), both aligned to the ground truth. Stored results only;
the printed PSNRs equal those in metrics.json.

    python paper/make_tmlr_quantile_example.py
"""
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
src = (HERE / "make_paper_figures.py").read_text(encoding="utf-8")
ns = {"__name__": "make_paper_figures_tmlr", "__file__": str(HERE / "make_paper_figures.py")}
exec(compile(src, "make_paper_figures.py", "exec"), ns)
REPO, plt = ns["REPO"], ns["plt"]
import sys  # noqa: E402
sys.path.insert(0, str(REPO))
from pr_uq.metrics.alignment import align_to_gt  # noqa: E402

OUT = HERE / "figures_tmlr"
RUN = REPO / "results" / "stage2_mnist_heldout" / "per_image"
BASE = REPO / "results" / "stage2_mnist_heldout_baselines" / "per_image"
QUANTILES = (10, 50, 90)


def pick():
    rows = []
    for f in sorted(RUN.glob("image_*/metrics.json")):
        m = json.loads(f.read_text())
        rows.append((m["split_rank"], min(m["methods"]["fe_softmax"]["psnr"], 60.0), f.parent))
    p = np.array([r[1] for r in rows])
    chosen = []
    for q in QUANTILES:
        v = float(np.percentile(p, q))
        rank, psnr, folder = min(rows, key=lambda r: (abs(r[1] - v), r[0]))
        print(f"P{q} = {v:.2f} dB: rank {rank}, {folder.name}, {psnr:.2f} dB")
        chosen.append((q, v, folder))
    return chosen


def cx(z, k):
    return torch.from_numpy(z[f"{k}__real"] + 1j * z[f"{k}__imag"]).to(torch.complex64)


def main() -> None:
    chosen = pick()
    fig, axes = plt.subplots(3, 8, figsize=(7.16, 2.85))
    for r, (q, v, folder) in enumerate(chosen):
        z = np.load(folder / "members.npz")
        ag = np.load(folder / "aggregates_v2.npz")
        m = json.loads((folder / "metrics.json").read_text())
        b = np.load(BASE / folder.name / "baselines.npz")
        bm = json.loads((BASE / folder.name / "metrics.json").read_text())
        assert bm["mnist_test_index"] == m["mnist_test_index"]
        gt = torch.from_numpy(z["gt"]).to(torch.complex64)
        stack = cx(z, "stack_raw")
        fe, sp = z["member_fe"], z["member_psnr"]
        sel = int(np.argmin(fe))
        fs = align_to_gt(cx(ag, "recon_fe_softmax"), gt).aligned_recon.real.squeeze().numpy()
        hio = align_to_gt(cx(b, "recon_hio_realpos_best5"), gt).aligned_recon.real.squeeze().numpy()
        p_fs = min(m["methods"]["fe_softmax"]["psnr"], 60.0)
        p_hio = min(bm["methods"]["hio_realpos_best5"]["psnr"], 60.0)
        panels = [(gt.real.squeeze().numpy(), f"P{q}: image {m['mnist_test_index']}\nground truth")]
        for k in range(5):
            star = "*" if k == sel else ""
            panels.append((np.abs(stack[k].squeeze().numpy()), f"start {k}{star}\nFE {fe[k]:.2f}, {min(sp[k], 60):.1f} dB"))
        panels.append((np.clip(fs, 0, 1), f"FE-softmax\n{p_fs:.1f} dB"))
        lab = "60 dB (exact)" if p_hio >= 60 else f"{p_hio:.1f} dB"
        panels.append((np.clip(hio, 0, 1), f"HIO r+n, best5\n{lab}"))
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_title(title, fontsize=6.3, pad=2)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
        print(q, m["mnist_test_index"], "FE", np.round(fe, 3), "PSNR", np.round(sp, 1), "sel", sel,
              "FE-softmax", round(p_fs, 2), "K=1", round(min(m["methods"]["k1"]["psnr"], 60), 2), "HIO", round(p_hio, 2))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.925, bottom=0.005, wspace=0.08, hspace=0.45)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fig_quantile_examples.pdf")
    fig.savefig(OUT / "fig_quantile_examples.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Same-machine regression check of the loss-form ablation (LOSS_ABLATION_PLAN.md, deviation 1).

Runs 20 CPU iterations of the frozen design (one thread, seed 0, the first development image of the
stored spectral-weight ablation) twice on this machine: with the code before the amplitude loss and
the diagnostics were added (a temporary git worktree at --before) and with the code of this checkout.
The two loss trajectories and the final reconstructions must be exactly equal. Exit code 0 if they are.

    python scripts/loss_ablation_regression_check.py --before e742e81
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CODE = r"""
import json, sys
from pathlib import Path
import numpy as np, torch, yaml
root = Path(sys.argv[1]); data = Path(sys.argv[2])
sys.path.insert(0, str(root))
from pr_uq.models.ensemble import EnsembleMember, MemberSpec
from pr_uq.optim.trainer import TrainerConfig, train_member
torch.set_num_threads(1)
cfg = yaml.safe_load((data / "configs/spectral_ablation/real_frozen.yaml").read_text(encoding="utf-8"))
t = dict(cfg["trainer"]); t["iterations"] = 20; t["log_every"] = 1
tc = TrainerConfig(**{k: v for k, v in t.items() if k in TrainerConfig.__dataclass_fields__})
d = sorted((data / "results/spectral_ablation/real_frozen/per_image").glob("image_*"))[0]
y = torch.from_numpy(np.load(d / "members.npz")["measurement"]).float()
rec, log = train_member(EnsembleMember(MemberSpec(out_h=32, out_w=32, seed=0), device="cpu"), y, tc, device="cpu")
import pr_uq
print(json.dumps({"image": d.name, "pr_uq": str(Path(pr_uq.__file__).resolve().parent),
                  "loss_total": [float(v) for v in log.loss_total],
                  "recon": [float(v) for v in torch.view_as_real(rec.detach().cpu()).flatten()]}))
"""


def trajectory(root: Path) -> dict:
    out = subprocess.run([sys.executable, "-c", CODE, str(root), str(REPO)], cwd=str(root),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before", required=True, help="commit before the amplitude loss and the diagnostics")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="lossabl_before_"))
    wt = tmp / "before"
    try:
        subprocess.run(["git", "worktree", "add", "--detach", str(wt), a.before], cwd=REPO, check=True,
                       capture_output=True, text=True)
        old, new = trajectory(wt), trajectory(REPO)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=REPO, capture_output=True, text=True)
        shutil.rmtree(tmp, ignore_errors=True)
    assert Path(old["pr_uq"]).parent.name == "before" and Path(new["pr_uq"]).parent == REPO, (old["pr_uq"], new["pr_uq"])
    same_loss = old["loss_total"] == new["loss_total"]
    same_rec = old["recon"] == new["recon"]
    rel = max(abs(x - y) / abs(x) for x, y in zip(old["loss_total"], new["loss_total"]))
    print(f"image {new['image']}: 20 iterations, before {a.before} vs this checkout")
    print(f"loss trajectories identical: {same_loss} (max relative difference {rel:.3g}); reconstructions identical: {same_rec}")
    return 0 if (same_loss and same_rec) else 1


if __name__ == "__main__":
    raise SystemExit(main())

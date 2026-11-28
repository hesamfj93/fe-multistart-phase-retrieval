"""Loss trajectory of the frozen design, 20 iterations on CPU, for the regression test of the loss-form ablation.

Run once with the code before the amplitude loss was added (HEAD of that time; its commit is stored in
the output) to write tests/data/loss_ablation_frozen_trajectory.json:

    python scripts/loss_ablation_fixture.py tests/data/loss_ablation_frozen_trajectory.json
"""
import json, sys, subprocess
from pathlib import Path
import numpy as np, torch, yaml
REPO = Path.cwd(); sys.path.insert(0, str(REPO))
from pr_uq.models.ensemble import EnsembleMember, MemberSpec
from pr_uq.optim.trainer import TrainerConfig, train_member
torch.set_num_threads(1)
cfg = yaml.safe_load((REPO / "configs/spectral_ablation/real_frozen.yaml").read_text())
t = dict(cfg["trainer"]); t["iterations"] = 20; t["log_every"] = 1
t["beta_schedule"] = t.get("beta_schedule")
fields = TrainerConfig.__dataclass_fields__.keys()
tc = TrainerConfig(**{k: v for k, v in t.items() if k in fields})
d = sorted((REPO / "results/spectral_ablation/real_frozen/per_image").glob("image_*"))[0]
y = torch.from_numpy(np.load(d / "members.npz")["measurement"]).float()
spec = MemberSpec(out_h=32, out_w=32, z_channels=128, z_hw=4, base_ch=128, seed=0)
rec, log = train_member(EnsembleMember(spec, device="cpu"), y, tc, device="cpu")
out = {"image": d.name, "iterations": 20, "loss_total": [float(v) for v in log.loss_total],
       "recon_abs_sum": float(rec.abs().sum()),
       "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
print(json.dumps(out)[:300])
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))

"""Loss-form ablation: amplitude loss, configurations and decision rule (LOSS_ABLATION_PLAN.md)."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from pr_uq.losses import amplitude_l2, build_data_loss, magnitude_l2
from pr_uq.physics.forward import forward_field
from pr_uq.models.ensemble import EnsembleMember, MemberSpec
from pr_uq.optim.trainer import TrainerConfig, train_member

REPO = Path(__file__).resolve().parent.parent
BASE = {"real": "stage2_mnist_dev8.yaml", "complex": "stage3_complex_dev.yaml"}
SCALE = json.loads((REPO / "results" / "loss_ablation" / "scale.json").read_text())
C, CW = SCALE["c"], SCALE["c_w"]
_r = lambda x: float(f"{x:.2g}")  # noqa: E731
MODS = {"frozen": {},
        "intflat": {"use_spectral_annealing": False},
        "amp": {"data_loss": "amplitude_l2", "data_loss_scale": CW},
        "ampflat01": {"data_loss": "amplitude_l2", "data_loss_scale": _r(0.1 * C), "use_spectral_annealing": False},
        "ampflat": {"data_loss": "amplitude_l2", "data_loss_scale": C, "use_spectral_annealing": False},
        "ampflat10": {"data_loss": "amplitude_l2", "data_loss_scale": _r(10 * C), "use_spectral_annealing": False}}


def _object():
    x = torch.zeros(1, 1, 32, 32, dtype=torch.complex64)
    x[0, 0, 9:21, 12:19] = 0.8
    return x


def test_default_trainer_keeps_the_intensity_loss():
    cfg = TrainerConfig()
    assert cfg.data_loss == "magnitude_l2" and cfg.data_loss_scale == 1.0
    assert build_data_loss("magnitude_l2") is magnitude_l2


def test_amplitude_loss_is_the_squared_fe_misfit():
    x = _object()
    y = forward_field(x).abs() ** 2
    assert float(amplitude_l2(x, y)) == 0.0
    z = 0.5 * x
    s = y.sqrt()
    fe2 = ((forward_field(z).abs() - s).norm() / s.norm()) ** 2
    expected = 0.5 * fe2 * s.pow(2).mean()
    assert torch.allclose(amplitude_l2(z, y), expected, rtol=1e-5)
    assert build_data_loss("amplitude_l2") is amplitude_l2


def test_amplitude_loss_gradient_is_finite_at_zero_field():
    y = forward_field(_object()).abs() ** 2
    z = torch.zeros(1, 1, 32, 32, dtype=torch.complex64, requires_grad=True)
    amplitude_l2(z, y).backward()
    assert torch.isfinite(z.grad.real).all() and torch.isfinite(z.grad.imag).all()


def test_frozen_design_reproduces_its_first_loss_from_before_the_change():
    """The first loss of the frozen design (initial network, before any update) matches the value recorded
    with the code before the amplitude loss was added (scripts/loss_ablation_fixture.py), to 1e-5.

    Deviation 1 of LOSS_ABLATION_PLAN.md: the later iterations are not compared with the stored values,
    because on another CPU and math library they drift apart by floating-point differences (relative
    1e-4 at iteration 2 and 2.6e-3 at iteration 4 on the laptop used for the runs). The full trajectory
    is compared between the old and the new code on the same machine by
    scripts/loss_ablation_regression_check.py, which requires exact equality."""
    ref = json.loads((REPO / "tests" / "data" / "loss_ablation_frozen_trajectory.json").read_text())
    torch.set_num_threads(1)
    cfg = yaml.safe_load((REPO / "configs" / "loss_ablation" / "real_frozen.yaml").read_text(encoding="utf-8"))
    t = dict(cfg["trainer"]); t["iterations"] = 20; t["log_every"] = 1
    tc = TrainerConfig(**{k: v for k, v in t.items() if k in TrainerConfig.__dataclass_fields__})
    y = torch.from_numpy(np.load(REPO / "results" / "spectral_ablation" / "real_frozen" / "per_image" / ref["image"] / "members.npz")["measurement"]).float()
    rec, log = train_member(EnsembleMember(MemberSpec(out_h=32, out_w=32, seed=0), device="cpu"), y, tc, device="cpu")
    assert log.loss_total[0] == pytest.approx(ref["loss_total"][0], rel=1e-5)
    # diagnostics of version 2 of the plan: recorded, without changing the trajectory above
    assert len(log.grad_norm) == len(log.steps) == 20 and all(g > 0 for g in log.grad_norm)
    assert 0 <= log.clipped_iterations <= 20


@pytest.mark.parametrize("otype", ["real", "complex"])
@pytest.mark.parametrize("variant", list(MODS))
def test_ablation_config_differs_from_base_only_where_declared(otype, variant):
    base = yaml.safe_load((REPO / "configs" / BASE[otype]).read_text(encoding="utf-8"))
    cfg = yaml.safe_load((REPO / "configs" / "loss_ablation" / f"{otype}_{variant}.yaml").read_text(encoding="utf-8"))
    assert cfg["dataset"]["protocol_split"] == "dev" and cfg["dataset"]["n_images"] == 8
    assert cfg["experiment"]["output_dir"] == f"results/loss_ablation/{otype}_{variant}"
    assert cfg["experiment"]["save_member_logs"] is True
    expected = copy.deepcopy(base)
    expected["trainer"].update(MODS[variant])
    for c in (cfg, expected):
        c.pop("experiment")
    assert cfg == expected


def _fake_run(root: Path, name: str, fe: float, psnr: float):
    for i in range(8):
        d = root / name / "per_image" / f"image_{i:05d}"
        d.mkdir(parents=True)
        ps = [psnr - 2, psnr - 1, psnr, psnr + 1, psnr + 2]
        m = {"status": "ok", "member_fe": [fe] * 5, "member_psnr": ps,
             "methods": {"k1": {"psnr": ps[0]}, "best_single_by_fe": {"psnr": ps[4]},
                         "fe_softmax": {"psnr": ps[3], "fe": fe}}}
        (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")


def _report():
    spec = importlib.util.spec_from_file_location("lar", REPO / "scripts" / "loss_ablation_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_decision_rule(tmp_path):
    R = _report()
    assert R.VARIANTS == ("frozen", "intflat", "amp", "ampflat01", "ampflat", "ampflat10")
    assert R.CANDIDATES == ("amp", "ampflat01", "ampflat", "ampflat10")
    base = {"frozen": (0.25, 16.0), "intflat": (0.10, 19.0), "amp": (0.24, 16.2), "ampflat10": (0.10, 17.5), "ampflat01": (0.10, 17.2)}
    for t in R.TYPES:
        for v, (fe, ps) in base.items():
            _fake_run(tmp_path, f"{t}_{v}", fe, ps)
    _fake_run(tmp_path, "real_ampflat", 0.05, 19.0)        # materially better on real
    _fake_run(tmp_path, "complex_ampflat", 0.20, 15.2)     # 0.8 dB worse on complex: fails tolerance
    s = {t: {v: R.summarize(R.load_run(tmp_path / f"{t}_{v}")) for v in R.VARIANTS} for t in R.TYPES}
    d = R.decide(s, {"real": 0.3, "complex": 0.3})
    assert d["variants"]["ampflat"]["materially_better"]["real"] is True
    assert d["variants"]["ampflat"]["qualifies"] is False
    assert d["variants"]["amp"]["qualifies"] is False
    assert d["variants"]["ampflat10"]["qualifies"] is True    # FE 0.10 <= 0.125 and +1.5 dB on both
    assert d["variants"]["ampflat01"]["qualifies"] is True    # +1.2 dB on both
    assert d["outcome"] == "B" and d["selected"] == "ampflat10"
    assert "intflat" not in d["variants"]                    # a reference, never a candidate
    d = R.decide(s, {"real": 1.3, "complex": 1.3})            # a larger noise reference raises the bar
    assert d["variants"]["ampflat01"]["qualifies"] is False and d["variants"]["ampflat10"]["qualifies"] is True
    assert s["real"]["frozen"]["mean_gain_selection_vs_mean_start_db"] == pytest.approx(2.0)


def test_nonfinite_starts_and_incomplete_variants(tmp_path):
    R = _report()
    _fake_run(tmp_path, "x", 0.25, 16.0)
    m = json.loads((tmp_path / "x/per_image/image_00000/metrics.json").read_text())
    m["member_psnr"][2] = float("nan"); m["member_fe"][2] = float("nan")
    (tmp_path / "x/per_image/image_00000/metrics.json").write_text(json.dumps(m))
    x = R.summarize(R.load_run(tmp_path / "x"))
    assert x["nonfinite_starts"] == 1 and np.isfinite(x["mean_start_psnr"]) and x["start_failures"] >= 1
    y = R.summarize(R.load_run(tmp_path / "x"), drop_nonfinite=True)
    assert y["n_starts"] == 39 and y["mean_start_psnr"] > x["mean_start_psnr"]
    s = {t: {v: x for v in R.VARIANTS} for t in R.TYPES}
    s["complex"]["amp"] = None
    d = R.decide(s, {"real": 0.0, "complex": 0.0})
    assert d["variants"]["amp"] == {"incomplete": True, "qualifies": False}


def test_trajectory_summary(tmp_path):
    R = _report()
    d = tmp_path / "run" / "per_image" / "image_00000" / "member_logs"
    d.mkdir(parents=True)
    for k in range(2):
        (d / f"member_{k:02d}.json").write_text(json.dumps({
            "seed": k, "steps": [0, 150, 299], "loss_data": [1, 0.5, 0.2], "loss_total": [1, 0.5, 0.2],
            "psnr_curve": [10, 15, 20], "fe_curve_vs_gt_magnitude": [0.9, 0.5, 0.3 + 0.1 * k],
            "grad_norm": [2.0, 1.5, 0.5], "clipped_iterations": 100 * (k + 1), "iterations": 300}))
    t = R.trajectories(tmp_path / "run")
    assert t["n_starts"] == 2 and t["mean_start_fe"][-1] == pytest.approx(0.35)
    assert t["mean_clipped_fraction"] == pytest.approx(0.5) and t["median_last_grad_norm"] == pytest.approx(0.5)

"""Fourth study (STUDY4_PLAN.md): configurations, images and report script."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
CFG = REPO / "configs" / "study4"
NAMES = ["real_ampflat10", "complex_ampflat10", "real_frozen", "complex_frozen", "real_ampflat10_long",
         "complex_ampflat10_long", "real_hio81", "complex_raar50"]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _diff(a: dict, b: dict) -> set[str]:
    fa, fb = _flat(a), _flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k, "<missing>") != fb.get(k, "<missing>")}


RANGE = {"experiment.name", "experiment.output_dir", "dataset.protocol_split", "dataset.n_images", "dataset.rank_start"}
ALLOWED = {"ampflat10": RANGE, "frozen": RANGE,
           "ampflat10_long": RANGE | {"experiment.single_method_name", "ensemble.K", "trainer.iterations"},
           "hio81": RANGE | {"measurement.noise_model", "measurement.noise_level"},
           "raar50": RANGE | {"measurement.noise_model", "measurement.noise_level"}}


def test_files_are_the_generated_configurations():
    built = _module("make_study4_configs").build()
    assert sorted(built) == sorted(NAMES)
    assert sorted(p.stem for p in CFG.glob("*.yaml")) == sorted(NAMES)
    for name, (_, _, cfg) in built.items():
        assert _yaml(CFG / f"{name}.yaml") == cfg, name


@pytest.mark.parametrize("name", NAMES)
def test_each_configuration_differs_from_its_base_only_in_declared_keys(name):
    base, _, _ = _module("make_study4_configs").build()[name]
    kind = name.split("_", 1)[1]
    d = _diff(_yaml(REPO / base), _yaml(CFG / f"{name}.yaml"))
    assert d <= ALLOWED[kind], sorted(d - ALLOWED[kind])
    assert {"experiment.name", "experiment.output_dir"} <= d


@pytest.mark.parametrize("otype", ["real", "complex"])
def test_designs(otype):
    amp = _yaml(CFG / f"{otype}_ampflat10.yaml")
    frozen = _yaml(CFG / f"{otype}_frozen.yaml")
    long = _yaml(CFG / f"{otype}_ampflat10_long.yaml")
    abl = _yaml(REPO / "configs" / "loss_ablation" / f"{otype}_ampflat10.yaml")
    s3 = _yaml(REPO / "configs" / "study3" / f"{otype}_ours_moderate.yaml")
    for sec in ("model", "ensemble", "trainer", "uncertainty", "evaluation"):
        assert amp[sec] == abl[sec]
        assert frozen[sec] == s3[sec]           # frozen design of the held-out studies
    assert amp["trainer"]["data_loss"] == "amplitude_l2" and amp["trainer"]["data_loss_scale"] == 0.73
    assert amp["trainer"]["use_spectral_annealing"] is False
    assert frozen["trainer"].get("data_loss", "magnitude_l2") == "magnitude_l2"
    assert amp["ensemble"] == {"K": 5, "base_seed": 0} and amp["trainer"]["iterations"] == 3000
    assert long["ensemble"] == {"K": 1, "base_seed": 0} and long["trainer"]["iterations"] == 15000
    assert long["experiment"]["single_method_name"] == "k1_long"
    for c in (amp, frozen, long):
        assert c["measurement"]["noise_model"] == "none" and c["experiment"]["save_member_logs"] is True
    if otype == "complex":
        assert amp["dataset"]["object"] == s3["dataset"]["object"] == frozen["dataset"]["object"]


def test_classical_runs_use_the_study3_methods_and_k():
    timing = json.loads((REPO / "results" / "study3_dev" / "timing.json").read_text())["k_equal_wall_time"]
    hio, raar = _yaml(CFG / "real_hio81.yaml"), _yaml(CFG / "complex_raar50.yaml")
    assert hio["baselines"]["algorithms"] == ["hio"] and hio["baselines"]["constraints"] == ["real_nonneg"]
    assert raar["baselines"]["algorithms"] == ["raar"] and raar["baselines"]["constraints"] == ["shrinkwrap"]
    assert hio["baselines"]["starts"] == timing["real_ours_vs_hio_realpos"] == 81
    assert raar["baselines"]["starts"] == timing["complex_ours_vs_raar_sw"] == 50
    for c in (hio, raar):
        b = c["baselines"]
        assert (b["iterations"], b["er_iterations"], b["base_seed"]) == (5000, 200, 0)
        assert (b["hio_beta"], b["raar_beta"]) == (0.9, 0.87)
        assert c["measurement"]["noise_model"] == "none"
    assert _module("study4_report").K_EQ == {"real": 81, "complex": 50}


def _split(name: str) -> list[int]:
    with open(REPO / "splits" / name, encoding="utf-8") as f:
        rows = [r for r in csv.reader(line for line in f if not line.startswith("#"))]
    return [int(r[1]) for r in rows[1:]]


def test_images_are_the_reserved_positions_and_unused():
    h3, h12, dev = _split("mnist_test_heldout3_indices.csv"), _split("mnist_test_heldout_indices.csv"), _split("mnist_test_dev_indices.csv")
    sel = {}
    for otype, r0, pos in (("real", 50, 250), ("complex", 150, 350)):
        for kind in ("ampflat10", "frozen", "ampflat10_long", "hio81" if otype == "real" else "raar50"):
            ds = _yaml(CFG / f"{otype}_{kind}.yaml")["dataset"]
            assert (ds["protocol_split"], ds["rank_start"], ds["n_images"]) == ("heldout3", r0, 50)
        assert 200 + r0 == pos
        sel[otype] = set(h3[r0:r0 + 50])
    used_study3 = set(h3[0:50]) | set(h3[100:150])
    assert len(sel["real"]) == len(sel["complex"]) == 50 and not sel["real"] & sel["complex"]
    for s in sel.values():
        assert not s & set(dev) and not s & used_study3 and not s & set(h12)


# ---------------------------------------------------------------------------------------------
# report script on synthetic runs
# ---------------------------------------------------------------------------------------------

def _write(root: Path, run: str, i: int, m: dict):
    d = root / run / "per_image" / f"image_{i:05d}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps({"status": "ok", "mnist_test_index": i, "runtime_total_s": 1.0, **m}))


def _untrained(fe, ps, aggs):
    fe = [float(x) for x in fe]
    j = int(np.nanargmin(np.where(np.isfinite(fe), fe, np.inf)))
    return {"member_fe": fe, "member_psnr": [float(x) for x in ps], "best_single_index": j,
            "methods": {k: {"psnr": float(v)} for k, v in aggs.items()}}


def _fake_root(root: Path, n: int = 12, nan_image: bool = False, drop: str | None = None):
    for t, k in (("real", 81), ("complex", 50)):
        for i in range(n):
            iid = (0 if t == "real" else 1000) + i
            # five starts: start 0 poor, start 2 good with the lowest FE
            fe = [0.20, 0.15, 0.03, 0.12, 0.18]
            ps = [18.0 + 0.1 * i, 19.0, 40.0, 20.0, 18.5]
            if nan_image and i == 0:
                fe[4], ps[4] = float("nan"), float("nan")
            agg = {"k1": ps[0], "fe_softmax": 30.0, "uniform": 25.0, "median": 26.0}
            for run in ("ampflat10", "frozen"):
                if drop == f"{t}_{run}" and i == n - 1:
                    continue
                _write(root, f"{t}_{run}", iid, _untrained(fe, ps, agg))
            _write(root, f"{t}_ampflat10_long", iid, {"methods": {"k1_long": {"psnr": 40.0}}})
            key = "hio_realpos" if t == "real" else "raar_sw"
            run = "real_hio81" if t == "real" else "complex_raar50"
            sfe, sps = [0.5] * k, [10.0] * k
            sfe[k - 1], sps[k - 1] = 0.01, 60.0      # only the last of the K starts is good
            _write(root, run, iid, {"starts": {key: {"start_fe": sfe, "start_psnr": sps}}})


def test_report_decisions_and_values(tmp_path):
    rep = _module("study4_report")
    _fake_root(tmp_path / "runs", nan_image=True)
    assert rep.main(["--root", str(tmp_path / "runs"), "--out", str(tmp_path / "rep"), "--n-images", "12"]) == 0
    s = json.loads((tmp_path / "rep" / "summary.json").read_text())
    T = {x["id"]: x for x in s["tests"]}
    assert [x["id"] for x in s["tests"]] == [f"M{i}" for i in range(1, 13)]
    assert T["M1"]["decision"] == "first better" and T["M1"]["first_better"] == 12   # selection 40 vs K=1 ~18
    assert T["M3"]["decision"] == "no claim" and T["M3"]["second_better"] == 0         # 40 vs 40, zeros dropped
    assert T["M5"]["mean"] == pytest.approx(0.0)                                       # same starts in both runs
    assert T["M9"]["decision"] == "first better"                                       # 40 vs FE-softmax 30
    assert T["M11"]["decision"] == "second better" and T["M11"]["mean"] == pytest.approx(-20.0)  # best of 81 = 60
    d = s["descriptive"]["real_ampflat10"]
    assert d["nonfinite starts"] == 1 and d["selection differs from runner"] == 0
    assert d["selection"]["mean"] == pytest.approx(40.0)
    # the non-finite start counts as 0 dB in the mean start of image 0
    expected = np.mean([np.mean([18.0, 19.0, 40.0, 20.0, 0.0])] +
                       [np.mean([18.0 + 0.1 * i, 19.0, 40.0, 20.0, 18.5]) for i in range(1, 12)])
    assert d["mean start"]["mean"] == pytest.approx(expected)
    c = d["start classes"]
    assert c["share_images_with_good_start"] == 1.0 and c["largest_fe_good"] == pytest.approx(0.03)
    assert c["selection_first_k"]["1"] == pytest.approx(np.mean([18.0 + 0.1 * i for i in range(12)]))
    assert c["selection_first_k"]["3"] == pytest.approx(40.0)
    assert s["classical"]["real_hio81"]["best of 5"]["mean"] == pytest.approx(10.0)
    assert s["classical"]["real_hio81"]["best of 81"]["mean"] == pytest.approx(60.0)
    assert (tmp_path / "rep" / "report.md").exists()


def test_report_stops_on_incomplete_runs(tmp_path):
    rep = _module("study4_report")
    _fake_root(tmp_path / "runs", drop="complex_frozen")
    assert rep.main(["--root", str(tmp_path / "runs"), "--out", str(tmp_path / "rep"), "--n-images", "12"]) == 1
    assert not (tmp_path / "rep" / "summary.json").exists()


def test_nonfinite_start_is_never_selected():
    rep = _module("study4_report")
    fe, ps, n = rep.starts({"member_fe": [float("nan"), 0.2, 0.1], "member_psnr": [70.0, 20.0, float("inf")]})
    assert n == 2 and list(fe) == [np.inf, 0.2, np.inf] and list(ps) == [0.0, 20.0, 0.0]
    assert rep.selection(fe, ps) == (20.0, 0.2)

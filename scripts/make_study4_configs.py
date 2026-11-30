"""Write the eight configurations of the fourth study (STUDY4_PLAN.md) from their bases.

Untrained runs start from the loss-ablation configurations (`ampflat10`, `frozen`) on the
development images and change only the experiment name, the output folder and the image range
(held-out ranks 50-99 real, 150-199 complex of splits/mnist_test_heldout3_indices.csv). The long
run also sets K = 1, 15000 iterations and the method name k1_long. The classical runs start from
the Study 3 configurations and change the name, the output folder, the image range and the
measurement (no noise). tests/test_study4.py checks every file against its base.

    python scripts/make_study4_configs.py
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "study4"
RANK_START = {"real": 50, "complex": 150}
POSITIONS = {"real": "250-299", "complex": "350-399"}


def _load(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def _heldout(cfg: dict, otype: str, name: str) -> dict:
    c = copy.deepcopy(cfg)
    c["experiment"]["name"] = f"study4_{name}"
    c["experiment"]["output_dir"] = f"results/study4/{name}"
    ds = c["dataset"]
    ds["protocol_split"] = "heldout3"
    ds["n_images"] = 50
    ds["rank_start"] = RANK_START[otype]
    return c


def build() -> dict[str, tuple[str, str, dict]]:
    """name -> (base file, header, config)."""
    out = {}
    for otype in ("real", "complex"):
        r0 = RANK_START[otype]
        rng = f"held-out ranks {r0}-{r0 + 49} (positions {POSITIONS[otype]}) of splits/mnist_test_heldout3_indices.csv"
        for variant in ("ampflat10", "frozen"):
            base = f"configs/loss_ablation/{otype}_{variant}.yaml"
            name = f"{otype}_{variant}"
            what = ("amplitude loss x 0.73, no spectral weight" if variant == "ampflat10"
                    else "frozen design of Studies 1 and 2")
            hdr = (f"STUDY4_PLAN.md: {name}, {what}, K = 5, {rng}.\n"
                   f"Equal to {base} except experiment.name, experiment.output_dir and the image range "
                   f"(dataset.protocol_split, n_images, rank_start).")
            out[name] = (base, hdr, _heldout(_load(base), otype, name))
        base = f"configs/loss_ablation/{otype}_ampflat10.yaml"
        name = f"{otype}_ampflat10_long"
        c = _heldout(_load(base), otype, name)
        c["experiment"]["single_method_name"] = "k1_long"
        c["ensemble"]["K"] = 1
        c["trainer"]["iterations"] = 15000
        hdr = (f"STUDY4_PLAN.md: {name}, one start (seed 0) of ampflat10 with 15000 iterations (5 x 3000), {rng}.\n"
               f"Equal to {base} except experiment.name, experiment.output_dir, experiment.single_method_name, "
               f"the image range, ensemble.K = 1 and trainer.iterations = 15000.\n"
               f"The beta schedule is a fraction of the run and stretches over the 15000 iterations; the support "
               f"refinement interval (200 iterations) is absolute, as in the k1_long runs of the earlier studies.")
        out[name] = (base, hdr, c)
    for otype, study3, name, what in (
            ("real", "configs/study3/real_hio81_moderate.yaml", "real_hio81",
             "HIO with the real and nonnegative constraint, 81 starts"),
            ("complex", "configs/study3/complex_raar50_moderate.yaml", "complex_raar50",
             "RAAR with shrinkwrap, 50 starts")):
        r0 = RANK_START[otype]
        rng = f"held-out ranks {r0}-{r0 + 49} (positions {POSITIONS[otype]}) of splits/mnist_test_heldout3_indices.csv"
        c = _heldout(_load(study3), otype, name)
        c["measurement"]["noise_model"] = "none"
        c["measurement"]["noise_level"] = 0.0
        hdr = (f"STUDY4_PLAN.md: {name}, {what} (K of Study 3, equal wall time), noiseless, {rng}.\n"
               f"Equal to {study3} except experiment.name, experiment.output_dir, the image range and "
               f"the measurement (measurement.noise_model = none, noise_level = 0).")
        out[name] = (study3, hdr, c)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (_, hdr, cfg) in build().items():
        text = "".join(f"# {line}\n" for line in hdr.splitlines())
        text += yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
        (OUT / f"{name}.yaml").write_text(text, encoding="utf-8", newline="\n")
        print("wrote", OUT / f"{name}.yaml")


if __name__ == "__main__":
    main()

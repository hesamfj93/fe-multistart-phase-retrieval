#!/usr/bin/env python
"""Corrected repeat check of STUDY3_REALNN_PLAN.md (deviation 1).

The frozen report script compared the rerun of real_ours_moderate with the five smallest MNIST
indices of the stored run instead of ranks 0 to 4, the images the rerun used, so it found no
common image. This script calls the same repeat_check function of the frozen script on the images
of the rerun. Nothing else of the report changes.

    python scripts/study3_realnn_repeat.py --study3 results/study3 --realnn results/study3_realnn --out results/study3_realnn/report
"""
import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("realnn", HERE / "study3_realnn_report.py")
rn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rn)

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--study3", required=True)
ap.add_argument("--realnn", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
stored = rn.s3.load_run(Path(a.study3) / "real_ours_moderate")
rerun = rn.s3.load_run(Path(a.realnn) / "repeat_real_ours_moderate")
ranks = {i: stored[i].get("split_rank") for i in rerun}
res = rn.repeat_check({i: stored[i] for i in rerun}, rerun)
res["images_used"] = {str(i): ranks[i] for i in sorted(rerun)}
per = {str(i): {"member_psnr_stored": stored[i]["member_psnr"], "member_psnr_rerun": rerun[i]["member_psnr"],
                "member_fe_stored": stored[i]["member_fe"], "member_fe_rerun": rerun[i]["member_fe"],
                "selected_stored": stored[i]["best_single_index"], "selected_rerun": rerun[i]["best_single_index"],
                "fe_softmax_psnr_stored": stored[i]["methods"]["fe_softmax"]["psnr"],
                "fe_softmax_psnr_rerun": rerun[i]["methods"]["fe_softmax"]["psnr"]} for i in sorted(rerun)}
out = Path(a.out)
(out / "repeat_corrected.json").write_text(json.dumps({"summary": res, "per_image": per}, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
for i, v in per.items():
    print(i, "selected", v["selected_stored"], v["selected_rerun"], "FE-softmax",
          round(v["fe_softmax_psnr_stored"], 3), round(v["fe_softmax_psnr_rerun"], 3))

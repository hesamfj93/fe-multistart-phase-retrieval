# Loss-form ablation: run notes

- **Plan:** `LOSS_ABLATION_PLAN.md`, version 2 with deviation 1, commit `4c4c3de`. The plan file is not edited after the runs; these notes record the registration, the session and the outcome.
- **Registration:** Zenodo record https://doi.org/10.5281/zenodo.24650683 (plan and `ZENODO_loss_ablation_record.md`), published on 2026-11-29. The run script recorded the DOI at 12:48:20 local time (`zenodo_registration.txt`); the first run log starts at 12:48:24.
- **Session:** laptop RTX 4060, PyTorch 2.5.1+cu121, 2026-11-29 12:48 to 16:30, one session. Before the runs: 163 tests passed and `scripts/loss_ablation_regression_check.py --before e742e81` found identical loss trajectories and reconstructions. All twelve runs completed (8 of 8 images each); no non-finite start.
- **Report:** `report/` was written on the laptop by `scripts/loss_ablation_report.py`, unchanged. Rerunning the script on these files in the cloud workspace gave the same `summary.json` and the same `report.md` apart from Windows line endings.
- **Outcome B:** `ampflat10` (amplitude loss times 10c = 0.73, no spectral weight) qualifies on both object types; no other candidate qualifies. Noise reference 0.22 dB (real) and 0.34 dB (complex).

Observations on the stored files, not part of the decision rule:
- The qualifying variant changes three things relative to `frozen`: the form of the loss, the weight and the scale of the data term. At the value-matched scale c, the unweighted amplitude loss (`ampflat`) was 5.2 and 5.0 dB below `intflat`; at 0.1c (`ampflat01`) every start converged to a zero output (FE 1.000). The gain of `ampflat10` therefore comes with a ten times larger data term and cannot be attributed to the form of the loss alone; an intensity loss with a larger data term was not run.
- Gradient clipping was never active in any run (clipped fraction 0.000), so the balance with the clipping threshold played no role.
- With `ampflat10` the starts are bimodal: 12 of 40 starts reached 35 dB or more on each object type, with FE at most 0.035 (real) and 0.046 (complex), while every start below 20 dB had FE of at least 0.075 and 0.059. The lowest-FE start was the best start on 15 of 16 images. Selection gained 9.50 and 11.75 dB over the mean start PSNR, against 1.76 and 4.35 dB for `frozen`; FE-softmax was 6.7 and 6.8 dB below selection.
- These are 8 development images, and the variant was chosen among four candidates on the same images, so the size of the gain is optimistic until it is tested on held-out images.

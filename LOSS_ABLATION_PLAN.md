# Loss-form ablation on the development images

**Status: frozen on 2026-11-28 by the author**, committed with the code, configurations and report script and tagged `loss-ablation-plan-v1` before any of the ten runs; to be pushed and registered with an external timestamp before the first run. Any later change is listed under "Deviations" with its date and reason.

## Why

Our solver never fits the measurement closely: the median Fourier error (FE) of a start is 0.25 to 0.34 on the held-out images, against 0.03 and 0.10 for the ground truth under noise and 0 without it. The capacity test shows that the generator can represent the objects (about 44 dB), so the misfit comes from the optimization.

The frozen data loss (Equation 2 of the manuscript, `magnitude_l2` in the code) is a squared misfit of intensities, 0.5 mean((|F x|^2 - y)^2), weighted by a Gaussian in the Fourier domain whose standard deviation narrows to 0.05N = 3.2 frequency pixels. FE is a misfit of amplitudes with uniform weight, ||(|F x| - sqrt(y))|| / ||sqrt(y)||. The spectral-weight ablation removed the weight but kept the intensity form, and the component ablation kept both. In the phase retrieval literature amplitude losses are often better behaved than intensity losses (Yeh et al. 2015; Zhang and Liang 2016).

The questions: does an amplitude loss, the misfit that FE measures, make the starts fit the measurement much better, and does the multi-start gain remain when they do?

## Design

- **Images.** The 8 development images (MNIST test indices 429, 1729, 1917, 2890, 4919, 6044, 7532, 9399), once as real objects and once as complex objects with the Study 2 object model, without noise. No held-out image is used.
- **Unchanged.** Everything except the data loss, its scale and, where stated, the spectral weight is the frozen design: network, 3000 iterations, K = 5 with seeds 0 to 4, T = 0.05, alignment, aggregation rules, regularization, beta-mixing projection, gradient clipping and adaptive support.
- **New loss.** `amplitude_l2` = 0.5 mean((|F x| - sqrt(y))^2), with the same optional spectral weight as the frozen loss. |F x| is the modulus of the complex field; its gradient at a zero entry is zero, so no smoothing constant is used. With uniform weight the loss equals 0.5 FE^2 mean(y). The trainer evaluates it on the mixture of the network output with its magnitude projection (eta from 0.7 to 0.1) and adds the regularization terms, so only without the mixture and the regularization would minimizing it minimize the FE of the start.
- **Scale.** The amplitude loss is multiplied by a constant so that it keeps the balance of the intensity loss with the regularization terms and the gradient clipping. Both constants come from the 80 stored starts of the frozen design on these images (spectral-weight ablation, runs `real_frozen` and `complex_frozen`), as the median ratio of the intensity loss to the amplitude loss against the measurement, rounded to two significant digits (`scripts/loss_ablation_scale.py`, `results/loss_ablation/scale.json`):
  - c = 0.073 for the unweighted losses (ratios 0.011 to 0.27), used by the variants without spectral weight;
  - c_w = 0.29 with both losses weighted by the final spectral weight (ratios 0.053 to 1.6), used by the variant that keeps the weight, whose late iterations are dominated by the low frequencies, where y is large.
  Because the balance is approximate, the unweighted amplitude loss is also run at 0.1c and 10c.
- **Variants.** They differ only in trainer settings:

| variant | data loss | scale | spectral weight |
|---|---|---|---|
| `frozen` | intensity | 1 | narrowing, as in the held-out studies (rerun in the same session) |
| `amp` | amplitude | c_w = 0.29 | narrowing, as in the held-out studies |
| `ampflat01` | amplitude | 0.1c = 0.0073 | none |
| `ampflat` | amplitude | c = 0.073 | none |
| `ampflat10` | amplitude | 10c = 0.73 | none |

`amp` separates the form of the loss from the weighting; `ampflat` is the loss that matches FE.

The ten runs are `configs/loss_ablation/{real,complex}_{frozen,amp,ampflat01,ampflat,ampflat10}.yaml`. `tests/test_loss_ablation.py` checks:
- that each file equals its base configuration (`stage2_mnist_dev8.yaml` or `stage3_complex_dev.yaml`) except for the declared trainer keys and the output folder;
- that the amplitude loss equals 0.5 FE^2 mean(y), is zero at the truth and has a finite gradient at a zero field;
- that 20 CPU iterations of the frozen design reproduce the loss trajectory recorded with the code before the amplitude loss was added (`tests/data/loss_ablation_frozen_trajectory.json`, `scripts/loss_ablation_fixture.py`), to a relative tolerance of 1e-4 that allows for other CPUs and math libraries;
- the decision rule, the treatment of non-finite values and of incomplete runs in the report script.

Before freezing, `amp` and `ampflat` with the first constant were run for 30 iterations on one development image on CPU, only to check that they complete; no result of that check was looked at.

## Measures

As in the spectral-weight ablation. Each run has 8 images x 5 starts. PSNR is capped at 60 dB; it is the PSNR of the real part for real objects and of the complex field for complex objects. A value below 15 dB is a failure.

- **Base solver:** median FE of the 40 starts; mean PSNR of the 40 starts; start failures.
- **Spread:** mean within-image standard deviation of the start PSNR.
- **Aggregates:** mean PSNR of K = 1, selection, FE-softmax and the best start; FE-softmax failures.
- **Multi-start gain, descriptive:** mean gain of selection and of FE-softmax over the mean PSNR of the five starts of each image (the expected PSNR of one random start), and of FE-softmax over K = 1.
- **Noise reference:** for each object type, the absolute difference in mean start PSNR between the `frozen` rerun and the stored `frozen` run of the spectral-weight ablation, which used the same configuration on the same GPU. GPU reruns of the same seeds do not reproduce individual starts, so this difference measures how much two runs of one design can differ.

## Decision rule (fixed before the runs)

The rule of the spectral-weight ablation, with the noise reference added. A variant V is **materially better** on an object type if both hold:
- its median start FE is at most half that of `frozen` in this session;
- its mean start PSNR exceeds that of `frozen` by at least 1.0 dB and by at least the noise reference of that object type.

V **qualifies** if it is materially better on at least one object type and, on the other object type, its mean start PSNR is not more than 0.5 dB below that of `frozen`.

- **Outcome A (no variant qualifies).** The frozen design stays. The paper reports that an amplitude loss, with or without the spectral weight and at three scales, did not make the starts fit the measurement much better on the development images.
- **Outcome B (one or more qualify).** The paper reports that the form of the loss explains part of the misfit, names the qualifying variant with the highest mean start PSNR averaged over the two object types, and reports its multi-start gain on the development images. The completed held-out studies stay as conducted. A held-out test of that variant would use positions 250 to 299 (real objects) and 350 to 399 (complex objects) of the held-out permutation, which no method has used and which are reserved for it here, under its own plan, frozen, tagged and registered before its runs.

In either outcome the multi-start gains of all variants are reported. With 8 images they are descriptive; no test is planned.

**Non-finite values and incomplete runs.** A start whose PSNR or FE is not finite counts as PSNR 0 dB and FE 1, the FE of a zero field, and the number of such starts is reported. An image that does not complete is restarted once with the same command; if it still does not complete, the variant does not qualify. An incomplete `frozen` run stops the report without a decision.

`scripts/loss_ablation_report.py` applies the rule and writes `results/loss_ablation/report/`.

## Order

1. The author freezes this plan. It is committed with the code, configurations, scale file, fixture, tests and report script; tagged `loss-ablation-plan-v1`; pushed.
2. The author registers the plan with an external timestamp before the first run: a Zenodo record (or OSF registration) with this file, the commit hash and the SHA-256 of the configuration files, the scale file and the report script. The registration time must precede the first run log.
3. Run the ten configurations on the laptop GPU of the earlier studies, in one session. About 3 hours at the speed of the spectral-weight ablation, up to twice that in a slower session.
4. Run `scripts/loss_ablation_report.py` unchanged.
5. Report the outcome, including outcome A, in the manuscript (Appendix on ablations) and here.

## Commands

Windows CMD, with the Study 3 Python environment active, in a clone at the tag:

```
python -m pytest tests -q
for %c in (real_frozen real_amp real_ampflat01 real_ampflat real_ampflat10 complex_frozen complex_amp complex_ampflat01 complex_ampflat complex_ampflat10) do python scripts\run_phase_retrieval.py --config configs\loss_ablation\%c.yaml
python scripts\loss_ablation_report.py --root results\loss_ablation --stored results\spectral_ablation --out results\loss_ablation\report
```

## Deviations

None so far.

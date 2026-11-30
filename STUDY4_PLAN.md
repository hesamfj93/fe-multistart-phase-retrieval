# Fourth study: analysis plan (held-out test of the amplitude-loss variant `ampflat10`)

**Status: version 1, frozen on 2026-11-30 by the author**, committed with the configurations, tests and report script and tagged `study4-plan-v1` before any run on the images of this study; to be pushed and registered with an external timestamp (Zenodo) before the first run. Any later change is listed under "Deviations" with its date and reason.

## Background

The loss-form ablation (`LOSS_ABLATION_PLAN.md`, version 2 with deviation 1, registered as https://doi.org/10.5281/zenodo.24650683 before its first run) ended in outcome B. One variant, `ampflat10`, qualified on both object types. It replaces the frozen intensity loss by the amplitude loss 0.5 mean((|F x| - sqrt(y))^2), multiplied by 0.73, without the spectral weight; everything else is the frozen design. That plan reserved positions 250 to 299 (real objects) and 350 to 399 (complex objects) of the held-out permutation for a held-out test of the selected variant under its own plan. This is that plan.

`ampflat10` is used exactly as in `configs/loss_ablation/{real,complex}_ampflat10.yaml`. No setting is tuned further, and nothing is tuned on the images of this study.

## Questions

1. With `ampflat10`, do five starts with selection by FE beat one start, and one start with the same total number of iterations?
2. Does `ampflat10` give better starts, and a better final result, than the frozen design on the same images?
3. Is selection better than FE-softmax for `ampflat10`?
4. How does `ampflat10` with selection compare with the strongest classical configuration of Study 3 for each object type, at equal wall time?
5. Is the FE of the selected start an image-level quality signal?

## Images

`splits/mnist_test_heldout3_indices.csv`, in which rank r is position 200 + r of the held-out permutation.

| object type | ranks | positions | n |
|---|---|---|--:|
| real (MNIST digit, values in [0, 1]) | 50 to 99 | 250 to 299 | 50 |
| complex (Study 2 object model, phase seed 1,000,003 + MNIST index) | 150 to 199 | 350 to 399 | 50 |

No method has used these images: Study 3 used ranks 0 to 49 and 100 to 149, and the recognizability classifier was trained on positions 500 and above. The runner checks that none of them is a development image.

## Measurement

Noiseless intensity |FPx|^2 with the forward model of the first two studies (32 x 32 object, oversampling 2), the condition under which `ampflat10` was selected. Every method on an image uses the same measurement.

## Methods

All untrained runs use K = 5 with seeds 0 to 4 unless stated, 3000 iterations per start, T = 0.05, and the alignment and aggregation rules of the earlier studies (K = 1 is the start with seed 0; uniform is aligned to start 0; median and FE-softmax to the lowest-FE start; selection keeps the lowest-FE start).

| run | solver | starts | iterations per start |
|---|---|--:|--:|
| `ampflat10` | amplitude loss x 0.73, no spectral weight | 5 | 3000 |
| `ampflat10_long` | as `ampflat10` | 1 (seed 0) | 15000 |
| `frozen` | frozen design of Studies 1 and 2 | 5 | 3000 |

In `ampflat10_long` the beta schedule is a fraction of the run and stretches over the 15000 iterations, and the support refinement interval (200 iterations) is absolute, as in the k1_long runs of the earlier studies. Every untrained run sets `experiment.save_member_logs: true`.

**Classical, at equal wall time.** The method of Study 3 for each object type, with its settings.
- real objects: HIO (beta = 0.9) with the real and nonnegative constraint, best of 81 starts;
- complex objects: RAAR (beta = 0.87) with shrinkwrap, best of 50 starts.

Each start has 5000 iterations plus a 200-iteration error-reduction tail, seeds 0 to K - 1, and the returned reconstruction is the start with the lowest FE. K is the Study 3 value (`results/study3_dev/timing.json`, frozen design with five starts against one classical start, one laptop-GPU session). In the ablation session `ampflat10` took 0.96 (real) and 0.93 (complex) of the time per image of the frozen design, so these K give the classical methods at least the wall time of `ampflat10`.

**Devices.** Untrained runs on the laptop GPU of the earlier studies. Classical runs on the CPU of the cloud workspace, as in Study 3; K is fixed above, so the device changes only rounding.

**Code.** The eight configurations `configs/study4/{real,complex}_{ampflat10,ampflat10_long,frozen}.yaml`, `real_hio81.yaml` and `complex_raar50.yaml` are written from their bases by `scripts/make_study4_configs.py`. `tests/test_study4.py` checks:
- that each file differs from its base (the loss-ablation configuration of the variant, or the Study 3 classical configuration) only in the name, the output folder, the image range and, where stated above, K, the iterations and the measurement;
- that `frozen` equals the solver of the held-out studies and `ampflat10` the ablation variant;
- that the images are the reserved positions and overlap no development image and no image of Studies 1 to 3;
- the report script on synthetic runs, including non-finite starts and incomplete runs.

The solver code is unchanged since the loss-form ablation. Before freezing, the eight configurations were run on 3 development images on CPU, with 20 iterations per start (100 for the long runs) and 30 classical iterations plus a 5-iteration tail, only to check that they complete and that the report script reads their files; the held-out images were listed by a dry run of the runner, which reconstructs nothing.

## Metrics

As in the earlier studies. Real objects, PSNR of the aligned real image; complex objects, complex PSNR after the four-variant alignment with global phase. Capped at 60 dB in summaries; below 15 dB is a failure. A start whose PSNR or FE is not finite counts as PSNR 0 dB and FE +inf, as in the ablation; the number of such starts is reported.

## Hypotheses

**Decision rule** (as in Study 3). For each comparison, first minus second, paired over the 50 images of the object type. A difference is claimed only if:
- the Holm-adjusted two-sided Wilcoxon signed-rank p is below 0.05, and
- the t-based 95% CI of the mean difference excludes zero.

Zero differences are dropped (|d| <= 1e-9, zero method "wilcox"), as in the earlier studies. The direction of the claim is the sign of the mean. The Holm family is M1 to M12 and nothing else.

| id | object | first | second | question |
|---|---|---|---|---|
| M1 | real | `ampflat10`, selection | `ampflat10`, K=1 | 1 |
| M2 | complex | `ampflat10`, selection | `ampflat10`, K=1 | |
| M3 | real | `ampflat10`, selection | `ampflat10_long` | 1, same total iterations |
| M4 | complex | `ampflat10`, selection | `ampflat10_long` | |
| M5 | real | `ampflat10`, mean PSNR of the five starts | `frozen`, mean PSNR of the five starts | 2, base solver |
| M6 | complex | `ampflat10`, mean PSNR of the five starts | `frozen`, mean PSNR of the five starts | |
| M7 | real | `ampflat10`, selection | `frozen`, FE-softmax | 2, full protocol |
| M8 | complex | `ampflat10`, selection | `frozen`, FE-softmax | |
| M9 | real | `ampflat10`, selection | `ampflat10`, FE-softmax | 3 |
| M10 | complex | `ampflat10`, selection | `ampflat10`, FE-softmax | |
| M11 | real | `ampflat10`, selection | HIO real/nonneg, best of 81 | 4, equal wall time |
| M12 | complex | `ampflat10`, selection | RAAR shrinkwrap, best of 50 | |

In M5 and M6 the per-image value is the mean of the five capped start PSNRs, failed starts included.

**M13**, outside the Holm family, for each object type: the Spearman correlation between the FE of the selected start and -PSNR of the selected start across the 50 images is positive. One-sided test at alpha = 0.05, without correction, with a percentile bootstrap interval of 10,000 resamples.

**What the development images showed** (8 images, no claim). With `ampflat10`, selection was 35.8 dB (real) and 36.9 dB (complex), against 28.7 and 20.7 dB for K = 1 and 29.0 and 30.1 dB for FE-softmax. The mean PSNR of the starts was 26.3 and 25.2 dB, against 19.8 and 16.4 dB for the frozen design, whose FE-softmax was 22.1 and 20.8 dB. The starts were bimodal, 12 of 40 per object type at 35 dB or more, and the lowest-FE start was the best start in 15 of 16 images. The mean start FE fell from 0.086 (real) and 0.098 (complex) at iteration 2100 to 0.073 and 0.078 at the last iteration, so a single longer start may fit better; M3 and M4 test this. `ampflat10` was chosen among four candidates on these images, so these numbers are likely optimistic. `ampflat10_long` and the classical methods were not run on them. The study is run and reported whatever the outcome.

All numbers are computed by `scripts/study4_report.py` as committed at the tag.

## Descriptive analyses (no tests)

- For every untrained run:
  - mean, SD, median and failures of K = 1, selection, FE-softmax, uniform, median and the best start;
  - how often the lowest-FE start is the best start;
  - median start FE and runtime.
- For `ampflat10` and `frozen`:
  - the share of starts at 35 dB or more and below 20 dB, and the share of images with at least one start at 35 dB or more;
  - the largest start FE among starts at 35 dB or more and the smallest among starts below 20 dB;
  - selection among the first k starts, k = 1 to 5.
- `frozen`: FE-softmax minus K = 1, as a repeat of the comparison of Studies 1 and 2 on new images.
- `ampflat10` and `ampflat10_long`: the FE of every start every 150 iterations, from the member logs.
- Classical runs: best of the first 1, 5, 10, 20 and K starts.

## Order

1. The author freezes this plan. It is committed with the configurations, tests and report script and tagged `study4-plan-v1`.
2. The commit and the tag are pushed. The author registers the plan on Zenodo with this file, the commit hash and the SHA-256 of the configuration files and the report script. The registration time must precede the first run log.
3. Run the six untrained configurations on the laptop GPU and the two classical configurations on CPU, in any order. An interrupted run resumes with the same command.
4. Run `scripts/study4_report.py` unchanged.
5. Report every result, including unfavourable ones, in the manuscript and here, and list any deviation.

## Commands

From a clone at the tag. Untrained runs on the laptop (Windows CMD, the Python environment of the earlier studies), about 11.5 hours at the speed of the ablation session (3.7 h `ampflat10`, 3.9 h `frozen`, about 3.7 h `ampflat10_long`), up to twice that in a slower session:

```
python -m pytest tests -q
for %c in (real_ampflat10 complex_ampflat10 real_frozen complex_frozen real_ampflat10_long complex_ampflat10_long) do python scripts\run_phase_retrieval.py --config configs\study4\%c.yaml
```

Classical runs on CPU, about 3 hours in the cloud workspace (about 1.5 s per start):

```
for c in real_hio81 complex_raar50; do
  python scripts/run_baselines.py --config configs/study4/$c.yaml --device cpu
done
```

Report:

```
python scripts/study4_report.py --root results/study4 --out results/study4/report
```

## Not addressed by this study

- noisy measurements;
- the source of the gain: `ampflat10` changes the form of the loss, the spectral weight and the scale of the data term at once, and an intensity loss with a stronger data term was not tested;
- Net-ADM with an amplitude loss;
- objects other than MNIST digits, and other sampling rates;
- classical methods other than the two above at equal wall time.

## Deviations

None so far.

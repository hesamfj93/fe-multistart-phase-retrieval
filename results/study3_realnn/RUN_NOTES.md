# Real-nonnegative test of Study 3: run notes

Plan: `STUDY3_REALNN_PLAN.md`, frozen at tag `study3-realnn-plan-v1` (commit 0b162ce). The plan
commit was pushed to GitHub main on 27 November 2026 between 11:22 and 11:41 CET; the run script
then pushed the tag, unchanged, ran the tests and started the first run at 11:41 CET.

- Machine: the laptop of Study 3 (NVIDIA GeForce RTX 4060 Laptop GPU), Python 3.11.9 in the
  virtual environment of Study 3 (torch 2.5.1+cu121, numpy 2.1.2), clone checked out at the tag
  (`environment.json` of every run records commit 0b162ce).
- A first attempt stopped before any run, because the plan commit was not yet on GitHub main and
  the tag bundle could not be applied; it ran after the push. No run was repeated or discarded.
- Order: repeat_real_ours_moderate (5 images), real_oursnn_moderate, real_oursnn_strong; all
  images completed, no failure, no restart. Finished on 27 November 2026 at 14:28 CET.
- `report/report.md` and `report/summary.json` were produced in the cloud workspace by
  `scripts/study3_realnn_report.py` as committed at the tag, unchanged.

## Deviation 1: repeat check of the report script

The frozen report script compared the rerun of `real_ours_moderate` with the five smallest MNIST
indices of the stored run instead of ranks 0 to 4, the images the rerun used, so its repeat
section reports 0 common images. `scripts/study3_realnn_repeat.py`, written after the report,
calls the same comparison function on the five images of the rerun
(`report/repeat_corrected.json`). The repeat is descriptive; R1 to R6 are not affected.

Result: the rerun did not reproduce the stored starts. Per-start PSNR differed by up to 9.4 dB
and FE by up to 0.34; the selected start was the same on 2 of 5 images; FE-softmax PSNR differed
by up to 2.6 dB. Reruns of the same seeds on this GPU are therefore not bit-reproducible, and a
start is a random draw rather than a fixed function of its seed. The comparisons of the studies
rest on paired statistics over 50 to 100 images.

## Wall time

Real-nonnegative model: 86 to 108 s per image (about 18 s per start). The rerun of the complex
model in the same session took 143 to 167 s per image (about 31 s per start), against 189 to
281 s for the same images in Study 3. HIO with 81 starts therefore had more wall time than the
real-nonnegative model, as the plan states.

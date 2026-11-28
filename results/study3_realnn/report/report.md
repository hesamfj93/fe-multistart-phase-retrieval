# Study 3, real and nonnegative object for our solver: report

PSNR in dB of the aligned real image, capped at 60 dB, 50 images per level. Holm adjustment over R1 to R6.

| id | level | comparison | mean | 95% CI | median | first/second better | p | p (Holm) | decision |
|---|---|---|--:|---|--:|--:|--:|--:|---|
| R1 | moderate | real-nonnegative FE-softmax - complex-model FE-softmax | -0.39 | [-0.89, 0.11] | -0.49 | 20/30 | 0.057 | 0.058 | no claim |
| R2 | strong | real-nonnegative FE-softmax - complex-model FE-softmax | -0.40 | [-0.90, 0.10] | -0.49 | 15/35 | 0.029 | 0.058 | no claim |
| R3 | moderate | real-nonnegative FE-softmax - HIO real+nonneg best of 81 | -24.39 | [-25.89, -22.90] | -25.58 | 0/50 | 1.8e-15 | 1.1e-14 | second better |
| R4 | strong | real-nonnegative FE-softmax - HIO real+nonneg best of 81 | -12.09 | [-13.56, -10.63] | -13.09 | 0/50 | 1.8e-15 | 1.1e-14 | second better |
| R5 | moderate | real-nonnegative FE-softmax - real-nonnegative K=1 | +1.76 | [1.13, 2.39] | +1.27 | 42/8 | 1.9e-08 | 5.7e-08 | first better |
| R6 | strong | real-nonnegative FE-softmax - real-nonnegative K=1 | +2.09 | [1.35, 2.84] | +1.32 | 45/5 | 1.8e-09 | 7e-09 | first better |

## Descriptive

| level | method | mean | SD | median | failures |
|---|---|--:|--:|--:|--:|
| moderate | real-nonnegative K=1 | 18.52 | 3.51 | 17.97 | 9 |
| moderate | real-nonnegative selection | 19.99 | 3.18 | 19.58 | 5 |
| moderate | real-nonnegative FE-softmax | 20.28 | 3.27 | 19.87 | 2 |
| moderate | complex-model FE-softmax | 20.67 | 3.03 | 19.72 | 1 |
| moderate | HIO best of 81 | 44.68 | 5.28 | 45.24 | 0 |
| moderate | Net-ADM FE-softmax | 26.65 | 4.19 | 26.53 | 1 |
| strong | real-nonnegative K=1 | 18.19 | 3.70 | 18.09 | 13 |
| strong | real-nonnegative selection | 20.25 | 3.21 | 19.63 | 3 |
| strong | real-nonnegative FE-softmax | 20.29 | 3.17 | 19.52 | 2 |
| strong | complex-model FE-softmax | 20.69 | 3.47 | 20.26 | 2 |
| strong | HIO best of 81 | 32.38 | 5.57 | 32.86 | 0 |
| strong | Net-ADM FE-softmax | 22.80 | 2.60 | 22.49 | 0 |

| level | real-nonneg FE-softmax - Net-ADM FE-softmax [95% CI] | median start FE real-nonneg / complex | s per image real-nonneg / complex (Study 3) | identical measurements | max abs imag / min real of the stored starts |
|---|---|---|---|---|---|
| moderate | -6.37 [-7.51, -5.22] | 0.234 / 0.259 | 89 / 276 | 50 | 0.0 / 0.0 |
| strong | -2.51 [-3.18, -1.84] | 0.290 / 0.273 | 96 / 270 | 50 | 0.0 / 0.0 |

## Repeat of the frozen run on ranks 0 to 4

```
{
  "images": 0
}
```

Independent PyTorch implementation, 75,000 steps x 512 rays, seed 42 (fixed), one T4 per run.

| Scene | Arm | Train views | Test views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Train PSNR |
|---|---|---|---|---|---|---|---|
| Lego | dense vanilla | - | - | not in this repository | | | |
| Lego | 8-view vanilla | 8 | 25 | 25.62 | 0.894 | 0.079 | 32.53 |
| Lego | 8-view FreeNeRF | 8 | 25 | 25.35 | 0.883 | 0.081 | 30.29 |
| Chair | dense vanilla | 100 | 25 | 31.71 | 0.964 | 0.036 | - |
| Chair | 8-view vanilla | 8 | 25 | 24.93 | 0.896 | 0.108 | 32.88 |
| Chair | 8-view FreeNeRF | - | - | not in this repository | | | |
| Cubes (own) | dense vanilla | 64 | 12 | 20.05 | 0.660 | 0.368 | - |
| Cubes (own) | 8-view vanilla | 8 | 12 | 16.43 | 0.525 | 0.473 | 34.43 |
| Cubes (own) | 8-view FreeNeRF | 8 | 12 | 16.52 | 0.512 | 0.518 | 31.12 |

Paired bootstrap on Cubes (own) (10000 resamples, seed 42): FreeNeRF gain +0.09 dB [-0.20, +0.42], gap recovery 2.4% [-6.2, 13.1].

Lego's all-view reference run of this implementation is not among the committed logs, so no Lego gap is reported here.
Chair's 8-view FreeNeRF run of this implementation was not completed.

Implementation B (plain PyTorch `crosscheck_pytorch/recovery`): 75,000 updates x 512 rays, softplus density, seed 42, one T4 per run.

| Scene | Arm | Train views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Train PSNR |
|---|---|---|---|---|---|---|
| Lego | all views, vanilla | 100 | 29.65 | 0.940 | 0.041 | - |
| Lego | 8 views, vanilla | 8 | 25.62 | 0.894 | 0.079 | 32.53 |
| Lego | 8 views, FreeNeRF | 8 | 25.35 | 0.883 | 0.081 | 30.29 |
| Chair | all views, vanilla | 100 | 31.71 | 0.964 | 0.036 | - |
| Chair | 8 views, vanilla | 8 | 24.93 | 0.896 | 0.108 | 32.88 |
| Chair | 8 views, FreeNeRF | 8 | stopped early (not scored) | | | |
| Cubes (own) | all views, vanilla | 64 | 20.05 | 0.660 | 0.368 | - |
| Cubes (own) | 8 views, vanilla | 8 | 16.43 | 0.525 | 0.473 | 34.43 |
| Cubes (own) | 8 views, FreeNeRF | 8 | 16.52 | 0.512 | 0.518 | 31.12 |

Paired bootstrap over held-out views (10,000 resamples, seed 42), conditional on one trained model per arm:

- Lego: dense advantage 4.03 dB [3.19, 4.89]; FreeNeRF gain -0.26 dB [-0.511, -0.002]; gap recovery -6.6% [-15.65, -0.04].
- Chair: dense advantage 6.78 dB; FreeNeRF arm stopped early, so no recovery is reported.
- Cubes (own): dense advantage 3.61 dB [2.22, 4.98]; FreeNeRF gain +0.09 dB [-0.200, +0.419]; gap recovery +2.4% [-6.16, +13.14].

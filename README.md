# Sparse-View NeRF with a Regularisation Prior (UCS532, Topic 16)

**Problem.** NeRF trained on 8 input views instead of 100 collapses: it reproduces its training images but novel views fill
with floaters. We implement one published regulariser, **FreeNeRF** (frequency annealing + occlusion penalty, Yang et al.,
CVPR 2023), inside **nerfstudio**, and measure how much of the 100-to-8-view gap it recovers on two NeRF-synthetic scenes
(Lego, Chair) and one self-captured scene, against vanilla NeRF. Headline number, the gap-recovery ratio:

```
rho = (PSNR_reg@8 - PSNR_vanilla@8) / (PSNR_vanilla@dense - PSNR_vanilla@8)        (0 = no recovery, 1 = gap closed)
```

Author: **Waris (1024170155)**, Thapar Institute of Engineering and Technology. Supervisor: Dr. Shailendra Tiwari.

## Reproduce the main table (one command)
```bash
pip install -r requirements.txt && pip install -e .
bash run_all.sh                    # NVIDIA GPU: data -> all runs of the submission plan -> results/tables/main_table.md
bash run_all.sh --tables-only      # any machine, no GPU: rebuild every table/figure/verdict from the committed run results
```
`run_all.sh` skips runs whose results already exist, so it can be resumed after an interrupted session.
Seeds are fixed per run (`--machine.seed`), printed as `SEED=` in the console and written into every log in `results/logs/`.

## Dataset (not in this repository)
- **NeRF-synthetic** (Mildenhall et al., ECCV 2020): download `nerf_synthetic.zip` from the NeRF project page
  (link in the README of https://github.com/bmild/nerf), or `ns-download-data blender`. `scripts/get_data.sh` does it and also
  finds the dataset when it is attached as a Kaggle input.
- **Subset used:** scenes Lego and Chair (reported), Drums (Gate-2 development check); images downscaled to 400x400 (area filter);
  **8 training views** `[26, 86, 2, 55, 75, 93, 16, 73]` and **25 test views** (every 8th of 200), the DietNeRF protocol used by
  FreeNeRF. The 8 indices are DietNeRF's `np.random.seed(0); np.random.choice(100, 8, replace=False)`, verified against
  `ajayjain/DietNeRF/dietnerf/run_nerf.py`. Dense reference: all 100 training views. Splits are deterministic functions of the dataset: `run_all.sh` writes the per-split manifests to
  `manifests/` on first use (`scripts/make_manifests.py`) and hashes them (`manifests/HASHES.txt`); `manifests/index.json` (view
  counts per scene, all that `--tables-only` needs) is committed. The trainer's folder physically contains only training images.
- **Self-captured scene:** about 70 phone photos of one object, poses by COLMAP via `ns-process-data`, converted with
  `scripts/real_scene.py`. The photos are not pushed here (the brief keeps data out of the repository); the processed scene is available from
  the authors on request (it contains no people or personal data). Its COLMAP statistics are in `results/real_colmap_report.json`.

## Requirements
`requirements.txt` (nerfstudio, PyTorch with CUDA, lpips, scikit-image, scipy, numpy, pandas, matplotlib). Exact versions used are
recorded in `requirements.cuda.lock`, written by the Kaggle session that produced the results.

## Hardware and runtime
| Item | Value |
|---|---|
| GPU | Kaggle 2× Tesla T4 (one run per GPU in parallel), torch 2.11 + CUDA 13, mixed precision |
| Iterations per run | 7,000 × 4,096 rays (budget rule, 0.401 s/iteration measured on the T4) |
| Time per run | ≈ 52 min training + ≈ 5 min evaluation (`TRAIN_SECONDS` in `results/logs/*.log`) |
| Runs / total GPU time | 22 runs (19 in `results/runs/` + 3 desk runs in `results/real_v1_laptop/`), ≈ 20 GPU-hours of training |

## Results
The main table is generated, never typed: `results/tables/main_table.md` (8 input views, mean ± sd over seeds, ρ with 95%
two-level bootstrap interval). Other outputs: `results/tables/{summary,gap_recovery,view_equivalence,stratified}.csv`,
figures `results/figures/R1..R7`, hypotheses H1-H6 and the reproduction verdict in `results/hypotheses.json`, controls in
`results/controls.json`, novel-view videos in `results/videos/`.

<!-- MAIN_TABLE -->
| Scene | Arm | Seeds | PSNR ↑ | SSIM ↑ | LPIPS (Alex) ↓ | ρ_PSNR [95% CI] | N_eq |
|---|---|---|---|---|---|---|---|
| chair | A | 1 | 14.13 | 0.815 | 0.396 | - | - |
| chair | D | 1 | 14.13 | 0.815 | 0.396 | nan [nan, nan] (no gap) | - |
| drums | A | 1 | 11.03 | 0.739 | 0.561 | - | - |
| drums | D | 1 | 11.03 | 0.739 | 0.561 | - | - |
| lego | A | 3 | 22.53 ± 0.39 | 0.828 ± 0.004 | 0.129 ± 0.008 | - | - |
| lego | B | 1 | 23.16 | 0.821 | 0.146 | 0.23 [0.11, 0.34] (no gap) | 14.1 |
| lego | C | 1 | 22.72 | 0.829 | 0.126 | 0.07 [-0.04, 0.19] (no gap) | 9.5 |
| lego | D | 3 | 23.02 ± 0.08 | 0.819 ± 0.000 | 0.152 ± 0.005 | 0.18 [0.04, 0.30] (no gap) | 12.5 |
| lego | E | 1 | 20.56 | 0.786 | 0.196 | -0.71 [-1.04, -0.46] (no gap) | 7.2 |
| real | A | 1 | 11.97 | 0.626 | 0.905 | - | - |
| real | D | 1 | 12.06 | 0.427 | 0.867 | - | - |
| chair | A, all 100 views (dense) | 1 | 14.13 | 0.815 | 0.396 | - | - |
| lego | A, all 100 views (dense) | 1 | 25.31 | 0.857 | 0.102 | - | - |
| lego | A, 4 views | 1 | 9.69 | 0.657 | 0.566 | - | - |
| lego | D, 4 views | 1 | 18.90 | 0.761 | 0.209 | - | - |

"real" is our cubes capture (77 photos, 54 posed by COLMAP); its all-view reference did not fit the GPU budget. Our first capture (laptop on a desk, `results/real_v1_laptop/`): vanilla 11.17 dB, FreeNeRF 12.65 dB, all 48 views 18.10 dB, ρ = 0.21. "(no gap)" marks scenes where the 100-view reference is less than the pre-declared gap above the 8-view model, so ρ is reported but not used as evidence. Chair and Drums collapsed to an empty field in every arm (report, Section 5). E is RegNeRF's depth-smoothness prior, run as a comparator.
<!-- /MAIN_TABLE -->

### Cross-check: independent PyTorch implementation

`results/crosscheck_pytorch/lego_s42/` holds Lego renders from our separate plain-PyTorch NeRF, written by Waris and Tanishq (frequency mask only, own 8-view subset, 75k steps, seed 42): three orbit videos, `side_by_side.mp4` (8-view vanilla | 8-view annealed | 100-view) and `comparison.png`. It uses a different split and budget, so its scores are not mixed into the tables above; it checks that the qualitative effect (fewer floaters) appears in a second code base.

## What was implemented and what was reused
| Implemented here | Reused |
|---|---|
| FreeNeRF frequency mask on nerfstudio's encoding (`freenerf_ns/mask.py`, `encoding.py`), occlusion term, RegNeRF depth-smoothness term (`losses.py`), the model subclass and arms (`model.py`, `arms.py`) | nerfstudio's vanilla NeRF model, field, samplers, renderer, trainer (Apache-2.0) |
| Isolated sparse datasets, hashed manifests, real-scene converter (`datasets.py`) | COLMAP via `ns-process-data` |
| Evaluation: metrics, failure diagnostics (G, Ω_M, B, R_hi), bootstrap, ρ, N_eq, hypotheses, verdict (`evalkit/`) | LPIPS reference implementation (`lpips` package), scikit-image SSIM |
| Experiment orchestration, controls C1-C9, videos (`scripts/`) | FreeNeRF equations from the paper; DietNeRF 8-view protocol |

## Credits
- B. Mildenhall et al., *NeRF*, ECCV 2020; NeRF-synthetic dataset. https://github.com/bmild/nerf
- J. Yang, M. Pavone, Y. Wang, *FreeNeRF*, CVPR 2023. https://github.com/Jiawei-Yang/FreeNeRF
- M. Niemeyer et al., *RegNeRF*, CVPR 2022 (depth-smoothness term). https://github.com/google-research/google-research/tree/master/regnerf
- A. Jain, M. Tancik, P. Abbeel, *DietNeRF*, ICCV 2021 (8-view protocol). https://github.com/ajayjain/DietNeRF
- M. Tancik et al., *Nerfstudio*, SIGGRAPH 2023. https://github.com/nerfstudio-project/nerfstudio
- R. Zhang et al., *LPIPS*, CVPR 2018. https://github.com/richzhang/PerceptualSimilarity
- J. L. Schönberger, J.-M. Frahm, *COLMAP*, CVPR 2016. https://colmap.github.io

## Contributions and AI declaration
Waris (1024170155) and Tanishq (1024170156) contributed equally: problem framing and proposal, the module-by-module
mapping and explanation flowcharts, choice of regulariser and protocol, capture of both real scenes, the independent
plain-PyTorch implementation in `crosscheck_pytorch/` (written on Tanishq's machine, with its CLI and demo), debugging,
analysis, and drafting of the report and slides.

We used an AI assistant (Claude, Anthropic) to write the nerfstudio method and evaluation code from our design, to run
and monitor the Kaggle training jobs on our account, and to help draft and typeset the report and slides. The
`crosscheck_pytorch/` implementation was written by us with help from an AI coding assistant (Codex). We reviewed all
code and results; every number is generated from the committed run logs.

## Repository map
```
run_all.sh          one command: reproduce the main table        scripts/kaggle_job.sh  non-interactive GPU session entry point
freenerf_ns/        method (mask, losses, model, encoding, config, export) + datasets, arms, experiment plans
evalkit/            metrics, diagnostics, statistics, controls, per-run evaluation, aggregation
scripts/            data, runs, tuning, controls, videos, smoke test      tests/   74 tests (7 need torch + nerfstudio)
manifests/          hashed splits      configs/frozen.json   hyper-parameters      results/  committed tables, figures, logs
docs/INTEGRATION_CHECKLIST.md   every nerfstudio API assumption and how it is checked
```

# Sparse-View NeRF with a Regularisation Prior (UCS532, Topic 16)

**Problem.** NeRF trained on 8 input views instead of 100 collapses: it reproduces its training images but novel views fill
with floaters. We implement one published regulariser, **FreeNeRF** (frequency annealing + occlusion penalty, Yang et al.,
CVPR 2023), inside **nerfstudio**, and measure how much of the 100-to-8-view gap it recovers on two NeRF-synthetic scenes
(Lego, Chair) and one self-captured scene, against vanilla NeRF. Headline number, the gap-recovery ratio:

```
rho = (PSNR_reg@8 - PSNR_vanilla@8) / (PSNR_vanilla@dense - PSNR_vanilla@8)        (0 = no recovery, 1 = gap closed)
```

Authors: **Waris (1024170155)** and **Tanishq (1024170156)**, Thapar Institute of Engineering and Technology. Supervisor: Dr. Shailendra Tiwari.

## Reproduce the results (one command)
```bash
# any machine, no GPU (~1 min): rebuild every reported table, figure and verdict from the committed run logs
bash run_all.sh --setup-light && bash run_all.sh --tables-only

# full reproduction on Linux + NVIDIA GPU (Python >= 3.10, CUDA PyTorch)
bash run_all.sh --setup        # PyTorch, nerfstudio, evaluation deps, this package, Implementation-B extras
bash run_all.sh --check        # environment, GPU, data and result paths
bash run_all.sh                # data -> manifests -> 22 runs (7,000 it x 4,096 rays, AMP) -> tables / figures / verdict
bash run_all.sh --test         # unit + integration tests of both implementations
```
`bash run_all.sh --help` lists every mode, path and knob (`DATA_ROOT`, `MANIFESTS`, `RESULTS`, `ITERS`, `RAYS`, `AMP`,
`DEVICE`, `PLAN`, `ONLY`); the defaults reproduce the report. Finished runs are skipped, so an interrupted session can be
resumed. Seeds are fixed per run (`_s0`, `_s1`, `_s2` in the run id -> `--machine.seed`), printed as `SEED=` in the console
and written into every log in `results/logs/`. Implementation B (plain PyTorch, seed 42) is trained stage by stage with the
notebooks in `crosscheck_pytorch/recovery/` (`OPERATIONS.md` gives every command); `run_all.sh` rebuilds its table from
the committed run files.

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

### Implementation B: independent plain-PyTorch NeRF (Tanishq)
`crosscheck_pytorch/` is a separate hierarchical NeRF written in plain PyTorch (no nerfstudio). `recovery/` holds the trainer
that produced every number below (softplus density, finite ray integration, frequency annealing fully open at 50% of
training + the near-camera density penalty λ = 0.01, M = 20) and the Kaggle stage notebooks that ran it; `sparse_nerf/` is
its first CLI version. It uses the same DietNeRF 8-view split and 25 test views as Implementation A, 512 rays per update and
75,000 updates (50k exponential decay + 25k hold). Run logs, configs, hardware and per-view metrics:
`results/crosscheck_pytorch/runs/`; Lego comparison, per-view CSVs and videos: `crosscheck_pytorch/results/recovery/`.
Rebuilt by `python scripts/crosscheck_table.py` (also run by `run_all.sh`):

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

- Lego: dense advantage 4.03 dB [3.19, 4.89]; FreeNeRF gain -0.26 dB [-0.51, -0.00]; gap recovery -6.6% [-15.6, -0.0].
- Chair: dense advantage 6.78 dB; FreeNeRF arm stopped early, so no recovery is reported.
- Cubes (own): dense advantage 3.61 dB [2.22, 4.98]; FreeNeRF gain +0.09 dB [-0.20, +0.42]; gap recovery +2.4% [-6.2, +13.1].

Two findings come from Implementation B: it trains Chair (24.93 dB at 8 views, 31.71 dB dense), so the nerfstudio Chair
collapse is a configuration failure, not a property of the scene; and with 75,000 updates FreeNeRF does not improve 8-view
PSNR (Lego −0.26 dB with an interval just below zero, cubes +0.09 dB with an interval containing zero). Its COLMAP
registration of the cubes photos (76 of 77 images, 0.736 px) is also better than Implementation A's (54 of 77).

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
Both of us contributed equally and take joint responsibility for every claim in the report.

- **Waris (1024170155)** framed the problem, wrote the proposal and drew the module-by-module design that the nerfstudio
  implementation follows (the five arms, the split protocol, the hypotheses and controls); set up and ran the nerfstudio
  experiments on Kaggle; registered the two self-captured scenes with COLMAP; and carried out the analysis behind the
  tables and figures.
- **Tanishq (1024170156)** wrote the independent plain-PyTorch NeRF in `crosscheck_pytorch/` (data preparation, model,
  training loop, evaluation, video rendering and tests); diagnosed its early blank-render failure; ran its 75k-step Lego,
  Chair and cubes experiments; and produced the cross-check figure and videos.
- **Together** we chose FreeNeRF and the evaluation protocol, photographed both real scenes, reviewed each other's code,
  and prepared the report and slides.

**AI declaration.** We used Claude (Anthropic) as a coding and writing assistant. Working from our design documents, it
wrote most of the nerfstudio method, evaluation and plotting code in this repository and launched and monitored the
Kaggle jobs on our account; we specified each module, reviewed the code and decided which runs to make next. Tanishq used
Codex (OpenAI) while writing the PyTorch implementation. Claude also helped draft and typeset the report and slides from
our analysis. The research question, hypotheses, protocol, captured data and conclusions are our own. Every number is
generated from the committed run logs; none was typed by hand.

## Repository map
```
run_all.sh          one command: reproduce the main table        scripts/kaggle_job.sh  non-interactive GPU session entry point
freenerf_ns/        method (mask, losses, model, encoding, config, export) + datasets, arms, experiment plans
evalkit/            metrics, diagnostics, statistics, controls, per-run evaluation, aggregation
scripts/            data, runs, tuning, controls, videos, smoke test      tests/   74 tests (7 need torch + nerfstudio)
manifests/          hashed splits      configs/frozen.json   hyper-parameters      results/  committed tables, figures, logs
docs/INTEGRATION_CHECKLIST.md   every nerfstudio API assumption and how it is checked
```

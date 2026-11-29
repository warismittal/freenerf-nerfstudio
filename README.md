# Sparse-View NeRF with FreeNeRF

**How much of the 100-to-8-view quality gap does a frequency prior recover?**

UCS532 Computer Vision · Open Challenge, Topic 16 · Thapar Institute of Engineering and Technology (Deemed to be University), Patiala

## Authors

| Author | Roll number | Main responsibility |
|---|---|---|
| **Waris** | 1024170155 | problem framing and proposal, design of the nerfstudio implementation (Implementation A), Kaggle experiments, COLMAP registration, analysis |
| **Tanishq** | 1024170156 | independent plain-PyTorch NeRF (Implementation B): trainer, Kaggle stage notebooks, evaluation, videos, tests |

Supervisor: **Dr. Shailendra Tiwari**. Both authors contributed equally (details and AI declaration at the end).

![One held-out Lego view: ground truth, vanilla NeRF and FreeNeRF at 4 and 8 input views](report/figures/teaser.png)

A Neural Radiance Field (NeRF) trained on 100 photos of an object renders sharp images from new viewpoints. Trained on
only 8 photos it fits those 8 images and fails in between. We implement **FreeNeRF** (Yang et al., CVPR 2023), which adds
two small changes to vanilla NeRF, measure how much of the 100-to-8-view gap it recovers, and check the answer with two
independent implementations, an ablation, a view sweep and two scenes we photographed ourselves.

| Report | Slides | One command |
|---|---|---|
| [`docs/UCS532_P16_report.pdf`](docs/UCS532_P16_report.pdf) (CVPR two-column) | [`docs/UCS532_P16_slides.pptx`](docs/UCS532_P16_slides.pptx) (10 slides) | `bash run_all.sh --tables-only` |

**Contents:** [Key results](#key-results) · [What is new](#what-is-new-in-this-project) · [Pipeline](#pipeline) · [Quick start](#quick-start) · [Problem](#problem) · [Method](#method) · [Dataset](#dataset-not-stored-in-this-repository) · [Results](#results) · [Hardware, versions and seeds](#hardware-versions-and-seeds) · [Repository layout](#repository-layout) · [Credits](#credits) · [Contributions and AI declaration](#contributions-and-ai-declaration)

## Key results

| Setting | Vanilla NeRF | FreeNeRF | All views | What it shows |
|---|---|---|---|---|
| Lego, **4 views** (A) | 9.69 dB | **18.90 dB** | 25.31 dB | FreeNeRF prevents the collapse: +9.20 dB, 59% of the gap recovered |
| Lego, 8 views (A, 3 seeds) | 22.53 dB | 23.02 dB | 25.31 dB | small gain: ρ = 0.18, 95% interval [0.04, 0.30] |
| Lego, 8 views (B, 75k updates) | 25.62 dB | 25.35 dB | 29.65 dB | with long training no gain: −6.6% of the gap |
| Chair, 8 views (B) | 24.93 dB | stopped early | 31.71 dB | Chair trains in B (it collapsed in A) |
| Desk (own photos, A) | 11.17 dB | 12.65 dB | 18.10 dB | FreeNeRF removes the "wall" in front of the camera |

PSNR on held-out test views (higher is better). **A** = nerfstudio implementation, **B** = plain-PyTorch implementation.
The pre-declared primary hypothesis (H2: ρ ≥ 0.30 with better LPIPS on Lego and Chair) is **refuted** in both
implementations; the frequency mask, not the occlusion penalty, carries the gain. Full discussion: report, Sections 4–7.

## What is new in this project

FreeNeRF itself is published work (Yang et al., CVPR 2023). What this project adds is the way it is tested:

1. **Gap recovery as the target.** Instead of reporting PSNR alone, we measure the share of the 100-to-8-view gap that
   FreeNeRF closes (ρ), with paired-bootstrap 95% intervals over test views and seeds.
2. **Two independent implementations.** FreeNeRF as a nerfstudio method (A) and a plain-PyTorch NeRF written separately
   (B), evaluated on the same 8 training views and 25 test views, so a result has to hold in two code bases.
3. **Controlled ablation under one budget.** Both FreeNeRF terms alone and together, plus RegNeRF's depth smoothness as an
   outside comparator, all with the paper's hyper-parameters and no tuning for any arm.
4. **Failure diagnostics.** The share of rendering weight in the first 20 samples (Ω_M) measures the "wall in front of
   the camera" directly, which is how we show what the occlusion term does on real photos.
5. **Our own real scenes.** A desk and reflective mirror cubes photographed with a phone and posed with COLMAP, outside
   the clean synthetic benchmark.
6. **Pre-declared hypotheses, honest outcome.** The hypotheses were fixed in the 18 Oct proposal. FreeNeRF helps strongly
   at 4 views (+9.20 dB) but recovers less than the pre-declared 0.30 of the gap at 8 views in both implementations;
   this negative result is reported as measured.

## Pipeline

```mermaid
flowchart LR
    subgraph DATA["1 · Data"]
        D1["NeRF-synthetic<br/>Lego, Chair, Drums"]
        D2["Our phone photos<br/>desk, cubes"] --> D3["COLMAP<br/>camera poses"]
    end
    subgraph SPLIT["2 · Splits"]
        S1["8 training views<br/>(DietNeRF indices)"]
        S2["25 held-out test views"]
    end
    subgraph TRAIN["3 · Training, same budget for every arm"]
        T1["Vanilla NeRF"]
        T2["FreeNeRF<br/>frequency mask + occlusion penalty"]
        T3["Ablation: mask only, occlusion only,<br/>RegNeRF smoothness"]
    end
    subgraph EVAL["4 · Evaluation"]
        E1["Render test views<br/>+ depth"]
        E2["PSNR, SSIM, LPIPS"]
        E3["Gap recovered ρ<br/>paired bootstrap 95% CI"]
    end
    D1 --> SPLIT
    D3 --> SPLIT
    SPLIT --> TRAIN --> E1 --> E2 --> E3
    E3 --> R["results/tables · report · slides"]
```

**Inside one training step** (both implementations):

```mermaid
flowchart LR
    A["Batch of rays<br/>from 8 photos"] --> B["Positional encoding<br/>γ(x), 10 bands"]
    B --> C["Frequency mask α_k(t)<br/>low bands first"]
    C --> M["MLP 8×256<br/>→ density σ, colour c"]
    M --> V["Volume rendering<br/>64 coarse + 128 fine samples"]
    V --> L["Loss = photometric error<br/>+ 0.01 × occlusion (first 20 samples)"]
    L -->|"Adam update"| B
    style C fill:#FFF4EC,stroke:#C8642D
    style L fill:#FFF4EC,stroke:#C8642D
```

Orange = the two FreeNeRF additions; everything else is vanilla NeRF.

**Step by step**

| Step | What happens | Code | Output |
|---|---|---|---|
| 1. Get data | download NeRF-synthetic, downscale to 400 × 400 | `scripts/get_data.sh`, `scripts/downscale_blender.py` | `data/blender400/` (not committed) |
| 2. Pose our photos | COLMAP structure-from-motion, convert to Blender format | `scripts/colmap_scene.py`, `scripts/real_scene.py` | `data/blender400/real/` |
| 3. Fix the splits | 8 training views, 4-view subset, 25 test views, hashed | `scripts/make_manifests.py` | `manifests/` |
| 4. Fix the budget | measure seconds per iteration on the GPU → 7,000 iterations | `scripts/choose_iters.py` | `results/iters.json` |
| 5. Train | five arms (A–E), seeds 0–2, finished runs skipped | `scripts/run_all.py` → `scripts/run_arm.py` | `outputs/` (checkpoints, not committed) |
| 6. Evaluate | render test views, PSNR/SSIM/LPIPS, failure diagnostics | `evalkit/run_eval.py` | `results/runs/*.json`, `results/logs/` |
| 7. Aggregate | main table, ρ with bootstrap intervals, hypotheses | `evalkit/aggregate.py` | `results/tables/`, `results/hypotheses.json` |
| 8. Report | numbers, tables and figures for the paper and slides | `scripts/make_report_assets.py`, `scripts/make_*` | `report/generated/`, `report/figures/` |

`bash run_all.sh` runs steps 1–8; `bash run_all.sh --tables-only` runs steps 7–8 from the committed results.

## Quick start

```bash
git clone https://github.com/warismittal/freenerf-nerfstudio.git && cd freenerf-nerfstudio

# Any machine, no GPU (about 1 minute): rebuild every table, figure and report number from the committed logs
bash run_all.sh --setup-light
bash run_all.sh --tables-only

# Full reproduction on Linux with an NVIDIA GPU (Python >= 3.10, CUDA PyTorch)
bash run_all.sh --setup        # PyTorch, nerfstudio, LPIPS, this package, Implementation-B packages
bash run_all.sh --check        # Python, packages, GPU, data and result paths
bash run_all.sh                # data -> splits -> 22 runs (7,000 it x 4,096 rays, AMP) -> all tables
```

**Requirements.** Python ≥ 3.10. Implementation A: [`requirements.txt`](requirements.txt) (nerfstudio, PyTorch with CUDA,
lpips, scikit-image, SciPy, NumPy, pandas, Matplotlib); exact versions of the Kaggle runs are printed at the top of every
log in `results/logs/`. Implementation B: [`pytorch_nerf/requirements.txt`](pytorch_nerf/requirements.txt).

Other modes: `--test` (unit and integration tests of both implementations), `--report` (rebuild and compile the PDF),
`--slides` (rebuild the deck), `--help` (every mode, path and setting). Finished runs are skipped, so an interrupted
session resumes where it stopped.

## Problem

Topic 16 asks for one published sparse-view regulariser, implemented and evaluated against vanilla NeRF at 8 input views
on NeRF-synthetic Lego and Chair plus a self-captured scene, reporting PSNR and LPIPS, novel-view videos, and **the share
of the 100-to-8-view gap that the regulariser recovers**:

```
rho = (PSNR_FreeNeRF@8 - PSNR_vanilla@8) / (PSNR_vanilla@all - PSNR_vanilla@8)      0 = no recovery, 1 = gap closed
```

## Method

![One training step and the two implementations](report/figures/method_overview.png)

FreeNeRF changes vanilla NeRF in two places (orange above):

1. **Frequency mask.** The positional encoding has 10 frequency bands. Band *k* is multiplied by
   `alpha_k(t) = clip(t·L/T − k, 0, 1)`, so training starts with only low frequencies and every band is open by
   `T` = 70% (A) or 50% (B) of training. The network must explain the views with smooth geometry before it can
   memorise pixels.
2. **Occlusion penalty.** With few views, the cheapest fit is a blob of density right in front of each camera. FreeNeRF
   adds `0.01 x` the mean density of the first 20 samples on every ray.

| | Implemented by us | Reused |
|---|---|---|
| **A** `freenerf_ns/`, `evalkit/` | frequency mask on nerfstudio's encoding (`mask.py`, `encoding.py`), occlusion and RegNeRF depth-smoothness losses (`losses.py`), the model subclass and the five arms (`model.py`, `arms.py`), sparse datasets and hashed splits (`datasets.py`), evaluation: PSNR/SSIM/LPIPS, failure diagnostics, paired bootstrap, ρ, hypotheses (`evalkit/`) | nerfstudio `vanilla-nerf` model, field, samplers, renderer, trainer (Apache-2.0); LPIPS package; scikit-image SSIM |
| **B** `pytorch_nerf/` | complete hierarchical NeRF in plain PyTorch: data preparation, model with softplus density and finite ray integration, frequency annealing and occlusion term, training loop with staged Kaggle notebooks, evaluation, videos, tests | PyTorch; LPIPS package |

**Arms (A):** A vanilla · B mask only · C occlusion only · D FreeNeRF (mask + occlusion) · E RegNeRF depth smoothness.

## Dataset (not stored in this repository)

| Data | Source | Subset used |
|---|---|---|
| NeRF-synthetic (Mildenhall et al., ECCV 2020) | `nerf_synthetic.zip` via the [NeRF project page](https://www.matthewtancik.com/nerf) / [bmild/nerf](https://github.com/bmild/nerf); `scripts/get_data.sh` downloads it or finds it as a Kaggle input | Lego, Chair, Drums at 400 x 400; **8 training views** `[26, 86, 2, 55, 75, 93, 16, 73]` (DietNeRF protocol); 4-view subset by farthest-point sampling inside the 8; **25 test views** (every 8th of 200); all 100 views for the dense reference |
| Desk scene (ours) | 76 phone photos, posed with COLMAP (62 registered, 0.63 px) | 8 training views by farthest-point sampling, 14 held-out test views, 48-view dense reference |
| Cubes scene (ours) | 77 phone photos; A: COLMAP 54 registered (0.56 px); B: 76 registered (0.736 px) | 8 training views, held-out test views (14 in A, 12 in B), 64-view dense reference in B |

Splits are deterministic functions of the dataset: `run_all.sh` writes them to `manifests/` on first use and verifies their
hashes; `manifests/index.json` (view counts per scene) is committed. The photos contain no people or personal data; the
processed scenes are available from the authors on request. COLMAP statistics: `results/desk_scene/desk_colmap_report.json`,
`results/cubes_colmap_report.json`, `pytorch_nerf/results/recovery/personal/seed-42/registration.json`.

## Results

![(a) Lego PSNR against training views; (b) share of the gap recovered with 95% intervals, both implementations](report/figures/results_chart.png)

### Implementation A (nerfstudio): main table

Generated by `python -m evalkit.aggregate` into `results/tables/main_table.md` (report Table 1). Arms: A vanilla,
B mask only, C occlusion only, D FreeNeRF, E RegNeRF smoothness. "real" is the cubes scene.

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

`N_eq` is the number of training views vanilla NeRF would need to match the arm (log-linear interpolation of the view
sweep). "(no gap)" marks scenes where the 100-view model is less than the pre-declared 8 dB above the 8-view model, so ρ
is reported but not used as evidence for H1/H2. Chair and Drums converged to an empty white field in every arm of
Implementation A, including the 100-view reference: a training failure of that configuration, analysed in the report.

**Desk scene (A, seed 0)** (`results/desk_scene/`):

| Arm | Train views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Weight in first 20 samples |
|---|---|---|---|---|---|
| Vanilla | 8 | 11.17 | 0.391 | 0.968 | 0.327 |
| FreeNeRF | 8 | 12.65 | 0.304 | 0.788 | 0.002 |
| Vanilla, all views | 48 | 18.10 | 0.558 | 0.531 | – |

ρ = 0.21 of the PSNR gap and 41% of the LPIPS gap. On the cubes scene FreeNeRF cuts the near-camera weight from 0.295 to
0.035 with a PSNR change of +0.09 dB.

**View sweep (Lego, A):**

| Training views | Vanilla PSNR | FreeNeRF PSNR |
|---|---|---|
| 4 | 9.69 | 18.90 |
| 8 | 22.53 | 23.02 |
| 100 | 25.31 | – |

### Implementation B (plain PyTorch)

Generated by `python scripts/make_pytorch_nerf_table.py` into `results/tables/pytorch_nerf_table.md` (report Table 3).
75,000 updates x 512 rays, seed 42, same 8 training views and 25 test views as A for the synthetic scenes.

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

![Implementation B, first held-out view: ground truth, 100 views, 8 views vanilla, 8 views FreeNeRF, with expected depth](report/figures/pytorch_nerf_heldout.png)

### Hypotheses (pre-declared on 18 Oct 2026)

| Id | Statement | Status |
|---|---|---|
| H1 | vanilla collapses at 8 views: gap ≥ 8 dB and PSNR ≤ 20 dB on a synthetic scene | refuted |
| H2 (primary) | FreeNeRF recovers ρ ≥ 0.30 (interval above 0) and lowers LPIPS by ≥ 0.05 on Lego and Chair | refuted (both implementations) |
| H3 | the mask gives ≥ 60% of FreeNeRF's gain; the occlusion term cuts near-camera weight by ≥ 50% | unresolved |
| H4 | annealing order matters (control X1) | unresolved (control X1 not run) |
| H5 | RegNeRF smoothness blurs and costs ≥ 1.3x time | supported |
| H6 | FreeNeRF at 8 views matches vanilla at ≥ 16 views | unresolved (16-view point not run) |

Source: `results/hypotheses.json`. The pre-registered reproduction verdict stays **pending** because the untuned baseline
A′, the 16-view point and the reproduction check E1 were not completed within the GPU budget (report, Section 6).

## Hardware, versions and seeds

| Item | Implementation A (nerfstudio) | Implementation B (PyTorch) |
|---|---|---|
| GPU | Kaggle, NVIDIA Tesla T4 16 GB (two runs in parallel on T4 x2) | Kaggle, NVIDIA Tesla T4 16 GB |
| Software | PyTorch 2.11 + CUDA 13, nerfstudio, mixed precision (fp16 autocast) | PyTorch, fp32 |
| Budget per run | 7,000 iterations x 4,096 rays (0.401 s/iteration measured before the runs) | 75,000 updates x 512 rays (50k decayed + 25k held) |
| Time per run | ≈ 52 min training + ≈ 5 min evaluation | ≈ 3.5 h (about 6 updates/s) |
| Runs | 22 (19 in `results/runs/` + 3 desk runs) | 8 scored runs |
| Total GPU time | ≈ 20 GPU-hours | ≈ 30 GPU-hours |
| Seeds | 0, 1, 2 for Lego vanilla and FreeNeRF; 0 elsewhere | 42 |
| Where the seed is recorded | first line of every log in `results/logs/` (`"seed": 0`), and `SEED=` on the console while training | `run.json` and `training.log` in `results/pytorch_nerf/runs/` |

**Software and model versions** (as recorded in the run logs; `requirements.txt` pins the ones that were recorded)

| Component | Implementation A (nerfstudio) | Implementation B (PyTorch) |
|---|---|---|
| Python | 3.13.16 (Kaggle image) | Kaggle image |
| PyTorch / CUDA | 2.11.0+cu130 / CUDA 13.0 | 2.11.0+cu130 / CUDA 13.0 |
| Base model | nerfstudio `vanilla-nerf` (NeRF, Mildenhall et al. 2020): 8 x 256 MLP, 10 position / 4 direction bands, 64 + 128 samples | own hierarchical NeRF with the same sizes, softplus density |
| Regulariser | FreeNeRF (Yang et al. 2023): mask fully open at 70% of training, occlusion λ = 0.01, M = 20 | FreeNeRF: mask fully open at 50%, occlusion λ = 0.01, M = 20 |
| Comparator | RegNeRF depth smoothness (Niemeyer et al. 2022): λ = 0.1, 8 x 8 patches | – |
| LPIPS | `lpips` 0.1.4, AlexNet backbone, weights v0.1 | `lpips` 0.1.4, AlexNet v0.1 (`alexnet-owt-7be5be79`) |
| SSIM | scikit-image `structural_similarity` | own implementation in `pytorch_nerf/recovery/media.py` |
| nerfstudio | latest PyPI version, installed on Kaggle on 24 Nov 2026 (the exact version was not written to the logs) | not used |
| COLMAP | `pycolmap` (desk, cubes; version not logged) | `pycolmap` 4.2.1 (cubes, `pytorch_nerf/recovery/register_capture.py`) |

## Repository layout

```
freenerf-nerfstudio/
├── run_all.sh                 one entry point: setup, check, tests, full training, tables, report, slides
├── requirements.txt           Implementation A dependencies (pyproject.toml installs the package)
├── freenerf_ns/               Implementation A: FreeNeRF as a nerfstudio method (mask, losses, model, arms, datasets)
├── evalkit/                   evaluation: metrics, diagnostics, bootstrap, gap recovery, hypotheses, verdict
├── pytorch_nerf/              Implementation B: plain-PyTorch NeRF (sparse_nerf/ CLI, recovery/ trainer + notebooks, tests)
├── scripts/                   data download, splits, training orchestration, report tables and figures
├── configs/frozen.json        hyper-parameters shared by every arm (paper values, no tuning)
├── manifests/index.json       view counts per scene (per-split manifests are written on first use)
├── notebooks/                 Kaggle notebook that ran Implementation A
├── tests/                     unit and integration tests for Implementation A
├── results/
│   ├── tables/                main_table.md, pytorch_nerf_table.md, CSVs (gap recovery, view equivalence, ...)
│   ├── runs/  logs/           per-run metrics (one JSON per run, per test view) and full training logs
│   ├── figures/ previews/ videos/   result figures, per-run held-out previews, novel-view videos
│   ├── desk_scene/            first self-captured scene (runs, previews, COLMAP report)
│   ├── pytorch_nerf/          Implementation B run logs, configs, per-view metrics, comparisons, videos
│   └── hypotheses.json  controls.json  iters.json  PROGRESS.md
├── report/                    LaTeX source (main.tex, sections/, generated/ numbers and tables, figures/)
├── slides/                    deck builder (python-pptx)
├── docs/                      final report PDF and slides
└── app/results_dashboard.py   offline results dashboard:  streamlit run app/results_dashboard.py
```

No datasets, checkpoints or files above 100 MB are committed (`.gitignore`).

## Credits

**Papers**
- B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, R. Ng. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis.* ECCV 2020. [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)
- J. Yang, M. Pavone, Y. Wang. *FreeNeRF: Improving Few-shot Neural Rendering with Free Frequency Regularization.* CVPR 2023. [arXiv:2303.07418](https://arxiv.org/abs/2303.07418)
- M. Niemeyer, J. T. Barron, B. Mildenhall, M. S. M. Sajjadi, A. Geiger, N. Radwan. *RegNeRF: Regularizing Neural Radiance Fields for View Synthesis from Sparse Inputs.* CVPR 2022. [arXiv:2112.00724](https://arxiv.org/abs/2112.00724)
- A. Jain, M. Tancik, P. Abbeel. *Putting NeRF on a Diet: Semantically Consistent Few-Shot View Synthesis.* ICCV 2021. [arXiv:2104.00677](https://arxiv.org/abs/2104.00677)
- M. Tancik et al. *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* NeurIPS 2020. [arXiv:2006.10739](https://arxiv.org/abs/2006.10739)
- M. Tancik et al. *Nerfstudio: A Modular Framework for Neural Radiance Field Development.* SIGGRAPH 2023. [arXiv:2302.04264](https://arxiv.org/abs/2302.04264)
- J. L. Schönberger, J.-M. Frahm. *Structure-from-Motion Revisited.* CVPR 2016. [paper](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html)
- R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018. [arXiv:1801.03924](https://arxiv.org/abs/1801.03924)
- Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM).* IEEE TIP 13(4), 2004. [doi:10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861)
- Related work discussed in the report: pixelNeRF ([arXiv:2012.02190](https://arxiv.org/abs/2012.02190)), DS-NeRF ([arXiv:2107.02791](https://arxiv.org/abs/2107.02791)), DiffusioNeRF ([arXiv:2302.12231](https://arxiv.org/abs/2302.12231)), BARF ([arXiv:2104.06405](https://arxiv.org/abs/2104.06405)), FSGS ([arXiv:2312.00451](https://arxiv.org/abs/2312.00451)).

**Books**
- B. Efron, R. J. Tibshirani. *An Introduction to the Bootstrap.* Chapman & Hall/CRC, 1993 (paired bootstrap intervals in `evalkit/stats.py`).
- R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press, 2004 (pinhole camera model and ray generation).
- R. Szeliski. *Computer Vision: Algorithms and Applications*, 2nd ed. Springer, 2022 (course background on structure from motion and image-based rendering).

**Code, models and data**
- [nerfstudio-project/nerfstudio](https://github.com/nerfstudio-project/nerfstudio): base `vanilla-nerf`, trainer, Blender data parser (Apache-2.0).
- [Jiawei-Yang/FreeNeRF](https://github.com/Jiawei-Yang/FreeNeRF): reference equations and Blender hyper-parameters (no code copied).
- [google-research/google-research/regnerf](https://github.com/google-research/google-research/tree/master/regnerf): depth-smoothness term used as comparator E.
- [ajayjain/DietNeRF](https://github.com/ajayjain/DietNeRF): 8-view training indices (re-derived from its seeded sampler).
- [bmild/nerf](https://github.com/bmild/nerf): NeRF-synthetic dataset.
- [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity): LPIPS metric and AlexNet weights (`lpips` package).
- [colmap/colmap](https://github.com/colmap/colmap) and [pycolmap](https://github.com/colmap/pycolmap): camera poses for our photos.
- Libraries: PyTorch, NumPy, SciPy, pandas, scikit-image, Matplotlib, Pillow, imageio-ffmpeg, python-pptx, pytest, ruff.
- Compute: free GPU sessions on [Kaggle](https://www.kaggle.com).

## Contributions and AI declaration

Both of us contributed equally and take joint responsibility for every claim in the report.

- **Waris (1024170155)** framed the problem, wrote the proposal and drew the module-by-module design that the nerfstudio
  implementation follows (the five arms, the split protocol, the hypotheses and controls); set up and ran the nerfstudio
  experiments on Kaggle; registered the two self-captured scenes with COLMAP; and carried out the analysis behind the
  tables and figures.
- **Tanishq (1024170156)** wrote the independent plain-PyTorch NeRF in `pytorch_nerf/` (data preparation, model, the
  `recovery` trainer and its Kaggle stage notebooks, evaluation, video rendering and tests); diagnosed its early
  blank-render failure; ran its 75k-update Lego, Chair and cubes experiments; and produced its figures and videos.
- **Together** we chose FreeNeRF and the evaluation protocol, photographed both real scenes, reviewed each other's code,
  and prepared the report and slides.

**AI declaration.** We used Claude (Anthropic) as a coding and writing assistant. Working from our design documents, it
wrote most of the nerfstudio method, evaluation and plotting code in this repository and launched and monitored the
Kaggle jobs on our account; we specified each module, reviewed the code and decided which runs to make next. Tanishq used
Codex (OpenAI) while writing the PyTorch implementation. Claude also helped draft and typeset the report and slides from
our analysis. The research question, hypotheses, protocol, captured data and conclusions are our own. Every number is
generated from the committed run logs.

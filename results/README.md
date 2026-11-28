# results/

Everything the report and slides quote, committed so that `bash run_all.sh --tables-only` can rebuild every number
without a GPU. Run ids follow `<scene>_<arm>_n<views>_s<seed>` (for example `lego_D_n8_s1` = Lego, FreeNeRF, 8 views,
seed 1; `ndense` = all views). Scene id `real` is a self-captured scene.

| Path | Contents | Written by |
|---|---|---|
| `tables/main_table.md` | Implementation A main table (report Table 1) | `python -m evalkit.aggregate` |
| `tables/pytorch_nerf_table.md` | Implementation B table (report Table 3) | `scripts/make_pytorch_nerf_table.py` |
| `tables/*.csv` | per-cell summary, gap recovery with bootstrap intervals, view equivalence, stratified scores | `evalkit.aggregate` |
| `hypotheses.json` | status of the pre-declared hypotheses H1-H6 and the reproduction verdict | `evalkit.aggregate` |
| `controls.json` | control checks C1-C9 | `scripts/run_controls.py` |
| `iters.json` | the training budget measured on the GPU before any reported run (0.401 s/iteration -> 7,000 iterations) | `scripts/choose_iters.py` |
| `runs/<run_id>.json` | per-run metrics for every test view (PSNR, SSIM, LPIPS) and failure diagnostics | `evalkit.run_eval` |
| `logs/<run_id>.log` | full training and evaluation log; the header records seed, GPU, PyTorch and git commit | Kaggle job |
| `previews/<run_id>.png` | three held-out views per run: ground truth, render, expected depth | `scripts/stage_outputs.py` |
| `figures/` | R1-R7 result figures | `evalkit.aggregate`, `scripts/qualitative_grid.py` |
| `videos/` | novel-view orbit and test-path videos | `scripts/make_videos.py` |
| `PROGRESS.md` | run-by-run progress table written while the Kaggle jobs ran | `scripts/stage_outputs.py` |
| `cubes_colmap_report.json` | COLMAP registration of the cubes photos (Implementation A) | `scripts/colmap_scene.py` |
| `desk_scene/` | first self-captured scene (laptop on a desk): runs `real_*` kept under their original run ids, previews, test-path video, COLMAP report | Kaggle job |
| `pytorch_nerf/runs/<scene>/<arm>/seed-42/` | Implementation B: `run.json` (config, hardware, seed), `training.log`, `training.jsonl`, `eval/metrics.json` (per view), held-out renders | `pytorch_nerf/recovery` notebooks |
| `pytorch_nerf/comparison.json` | Implementation B paired bootstrap on the cubes scene (`personal`) | `pytorch_nerf/recovery/kaggle_stage17_personal_finish.ipynb` |
| `pytorch_nerf/manifests/`, `stage*-review.json`, `videos/`, `lego_orbit_videos/` | Implementation B splits, stage records and novel-view videos | `pytorch_nerf/recovery` notebooks |

The Implementation B Lego comparison (including the 100-view reference), per-view CSVs and held-out examples are in
`pytorch_nerf/results/recovery/` next to its code.

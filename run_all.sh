#!/usr/bin/env bash
# =====================================================================================================================
#  UCS532 Topic 16 - Sparse-view NeRF with FreeNeRF.  ONE entry point for setup, tests, training and every table.
# =====================================================================================================================
#
#  QUICK START (any machine, no GPU, ~1 min): rebuild every reported table and figure from the committed run logs
#      bash run_all.sh --setup-light      # numpy/pandas/scipy/matplotlib/pyyaml only
#      bash run_all.sh --tables-only
#
#  FULL REPRODUCTION (Linux + NVIDIA GPU, CUDA PyTorch; ~52 min per run on a Tesla T4, 22 runs):
#      bash run_all.sh --setup            # Python >= 3.10; installs nerfstudio + evaluation deps + this package
#      bash run_all.sh                    # data -> manifests -> all runs -> tables / figures / verdict
#
#  OTHER MODES
#      bash run_all.sh --test             # unit + integration tests of both implementations (CPU)
#      bash run_all.sh --check            # print the environment, paths and what is present / missing
#      bash run_all.sh --help
#
#  PATHS (all relative to the repository root; override with environment variables)
#      DATA_ROOT  = data/blender400       NeRF-synthetic downscaled to 400x400 (written by scripts/get_data.sh)
#                   data/blender400/real  self-captured cubes scene (converted by scripts/real_scene.py; not in git)
#      MANIFESTS  = manifests/            split manifests; index.json is committed, per-split files are written on first use
#      OUTPUTS    = outputs/              nerfstudio run folders and checkpoints (not in git)
#      RESULTS    = results/              committed outputs:
#                     runs/*.json           per-run metrics (per test view), one file per run, seed in the name (_s0, _s1 ...)
#                     logs/*.log            full console logs; every log prints SEED=, the GPU and TRAIN_SECONDS
#                     tables/main_table.md  Table 1 of the report (Implementation A, nerfstudio)
#                     tables/crosscheck_table.md  Implementation B (plain PyTorch) table
#                     hypotheses.json, controls.json, figures/, previews/, videos/
#      crosscheck_pytorch/                Implementation B source (sparse_nerf/ CLI, recovery/ trainer + Kaggle stage notebooks)
#      results/crosscheck_pytorch/runs/   Implementation B run logs, configs, per-view metrics and renders
#
#  TRAINING KNOBS (Implementation A): ITERS=7000  RAYS=4096  AMP=1 (mixed precision)  DEVICE=cuda  PLAN=submission|core
#                                     ONLY=E1,E2a (experiment ids; list them with python scripts/run_all.py --list) - defaults match the report.
#  Implementation B is trained stage by stage with the notebooks in crosscheck_pytorch/recovery/ (75,000 updates x 512 rays,
#  seed 42); see crosscheck_pytorch/recovery/OPERATIONS.md. Its scores are rebuilt here from the committed run files.
# =====================================================================================================================
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
DATA_ROOT=${DATA_ROOT:-data/blender400}
MANIFESTS=${MANIFESTS:-manifests}
RESULTS=${RESULTS:-results}
ITERS=${ITERS:-7000}
RAYS=${RAYS:-4096}
AMP=${AMP:-1}
DEVICE=${DEVICE:-cuda}
PLAN=${PLAN:-submission}
MODE=${1:-full}

say() { printf '\n>> %s\n' "$*"; }

need_python() {
  command -v "$PY" >/dev/null || { echo "!! '$PY' not found. Install Python >= 3.10 or set PYTHON=/path/to/python"; exit 1; }
  "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || { echo "!! Python >= 3.10 required (found $("$PY" -V 2>&1))"; exit 1; }
}

tables() {
  say "Implementation A (nerfstudio): aggregate ${RESULTS}/runs -> tables, figures, hypotheses, verdict"
  "$PY" -m evalkit.aggregate --results "$RESULTS" --manifests "$MANIFESTS"
  say "Implementation B (plain PyTorch): rebuild its table from committed run files"
  "$PY" scripts/crosscheck_table.py > /dev/null
  "$PY" scripts/make_implb_figure.py > /dev/null 2>&1 || echo "   (report figure skipped: needs matplotlib + pillow)"
  say "Controls C1-C9"
  "$PY" scripts/run_controls.py --results "$RESULTS" --manifests "$MANIFESTS" || true
  echo
  echo "Report Table 1 (Implementation A): ${RESULTS}/tables/main_table.md"
  cat "${RESULTS}/tables/main_table.md"
  echo
  echo "Implementation B: ${RESULTS}/tables/crosscheck_table.md"
  cat "${RESULTS}/tables/crosscheck_table.md"
}

case "$MODE" in
  -h|--help)
    sed -n '2,40p' "$0"; exit 0 ;;

  --setup-light)
    need_python
    say "Installing the table/figure dependencies"
    "$PY" -m pip install numpy pandas scipy matplotlib pyyaml pillow
    exit 0 ;;

  --setup)
    need_python
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || echo "!! no NVIDIA GPU visible: training needs one; --tables-only does not"
    say "Installing PyTorch first (pick the CUDA build for your driver: https://pytorch.org/get-started/locally/)"
    "$PY" -c 'import torch' 2>/dev/null || "$PY" -m pip install torch torchvision
    say "Installing Implementation A (nerfstudio + evaluation) and this package"
    "$PY" -m pip install -r requirements.txt
    "$PY" -m pip install -e .
    say "Installing Implementation B extras"
    "$PY" -m pip install -r crosscheck_pytorch/requirements.txt
    say "Setup done. Next: bash run_all.sh --check"
    exit 0 ;;

  --check)
    need_python
    "$PY" -V
    "$PY" - <<'PYCHK'
import importlib
for m in ["numpy", "pandas", "scipy", "matplotlib", "torch", "nerfstudio", "lpips", "skimage", "pytest"]:
    try:
        mod = importlib.import_module(m); print(f"  ok       {m:12s} {getattr(mod, '__version__', '')}")
    except Exception:
        print(f"  missing  {m}")
try:
    import torch; print("  cuda    ", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
except Exception:
    pass
PYCHK
    for p in "$DATA_ROOT/lego/transforms_train.json" "$MANIFESTS/index.json" "$RESULTS/runs" "$RESULTS/logs" "crosscheck_pytorch/recovery"; do
      [ -e "$p" ] && echo "  present  $p" || echo "  missing  $p"
    done
    exit 0 ;;

  --test)
    need_python
    say "Implementation A tests"
    "$PY" -m pytest -q tests
    say "Implementation B tests (need torch)"
    (cd crosscheck_pytorch && "$PY" -m pytest -q tests)
    exit 0 ;;

  --tables-only)
    need_python
    tables
    exit 0 ;;

  full)
    need_python
    say "Seeds are fixed per run (_s0/_s1/_s2 -> --machine.seed) and printed as SEED= in results/logs/*.log"
    [ -f "$DATA_ROOT/lego/transforms_train.json" ] || bash scripts/get_data.sh
    # split manifests are deterministic functions of the dataset: write them on first use, then verify them
    [ -f "$MANIFESTS/lego_n8.json" ] || "$PY" scripts/make_manifests.py --data-root "$DATA_ROOT" --manifests "$MANIFESTS"
    "$PY" scripts/make_manifests.py --check --manifests "$MANIFESTS"
    AMPFLAG=""; [ "$AMP" = "1" ] && AMPFLAG="--amp"
    say "Training plan '$PLAN': $ITERS iterations x $RAYS rays per run on $DEVICE (finished runs are skipped)"
    "$PY" scripts/run_all.py --plan "$PLAN" --iters "$ITERS" --device "$DEVICE" --rays "$RAYS" $AMPFLAG ${ONLY:+--only "$ONLY"}
    tables
    exit 0 ;;

  *)
    echo "unknown option '$MODE' (use --help)"; exit 2 ;;
esac

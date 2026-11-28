#!/usr/bin/env bash
# ======================================================================================================================
#  run_all.sh - single entry point for the UCS532 Topic 16 project (sparse-view NeRF with FreeNeRF)
#
#  Usage:  bash run_all.sh [MODE]                (run from anywhere; the script moves to the repository root)
#
#  MODE              WHAT IT DOES                                                              NEEDS
#  --tables-only     rebuild every table, figure and report number from the committed logs     CPU, ~1 min
#  (no argument)     full reproduction: data -> splits -> 22 training runs -> tables            NVIDIA GPU, ~20 GPU-h
#  --setup-light     install the small set of packages that --tables-only needs                 pip
#  --setup           install everything for training (PyTorch, nerfstudio, LPIPS, this package) pip, CUDA
#  --check           show Python, packages, GPU and which data / result paths exist             -
#  --test            run the unit and integration tests of both implementations                 CPU
#  --report          --tables-only, then compile report/main.pdf (needs latexmk + pdflatex)     TeX Live
#  --slides          rebuild docs/UCS532_P16_slides.pptx from the committed results             python-pptx
#  --help            print this header
#
#  Typical first run on a laptop:   bash run_all.sh --setup-light && bash run_all.sh --tables-only
#  Typical run on a GPU machine:    bash run_all.sh --setup && bash run_all.sh --check && bash run_all.sh
#
#  PATHS (relative to the repository root; each can be overridden with an environment variable of the same name)
#    DATA_ROOT=data/blender400   NeRF-synthetic at 400x400, written by scripts/get_data.sh (never committed)
#    MANIFESTS=manifests         train/test split files; index.json is committed, per-split files are written on first use
#    RESULTS=results             committed outputs (see README "Repository layout")
#    PYTHON=python               interpreter to use
#
#  TRAINING SETTINGS (Implementation A, nerfstudio) - the defaults are the ones used for the report
#    ITERS=7000  RAYS=4096  AMP=1 (mixed precision)  DEVICE=cuda  PLAN=submission
#    ONLY=E1,E2a   run only some experiments (list them with: python scripts/run_all.py --list)
#  Seeds are part of every run id (lego_A_n8_s0 -> seed 0), passed to nerfstudio, printed as SEED= on the console and
#  recorded in the first line of every log in results/logs/ ("seed": 0).
#
#  Implementation B (plain PyTorch, pytorch_nerf/) was trained stage by stage on Kaggle with the notebooks in
#  pytorch_nerf/recovery/ (seed 42, 75,000 updates x 512 rays; commands in pytorch_nerf/recovery/OPERATIONS.md).
#  This script rebuilds its table and figure from the committed run files in results/pytorch_nerf/.
# ======================================================================================================================
set -euo pipefail
cd "$(dirname "$0")"                      # always work from the repository root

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

# ---------------------------------------------------------------------------------------------------------- helpers
step() { printf '\n==> %s\n' "$*"; }
die()  { printf '\n!! %s\n' "$*" >&2; exit 1; }

require_python() {                        # Python >= 3.10 is needed by both implementations
  command -v "$PY" >/dev/null 2>&1 || die "'$PY' not found. Install Python >= 3.10 or set PYTHON=/path/to/python"
  "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || die "Python >= 3.10 required, found $("$PY" -V 2>&1)"
}

rebuild_tables() {                        # everything below reads only committed files: no GPU, no dataset
  step "Implementation A (nerfstudio): per-run results -> main table, ablation, view sweep, hypotheses, figures"
  "$PY" -m evalkit.aggregate --results "$RESULTS" --manifests "$MANIFESTS"
  step "Control checks C1-C9 (reported, never used to change a result)"
  "$PY" scripts/run_controls.py --results "$RESULTS" --manifests "$MANIFESTS" || true
  step "Implementation B (plain PyTorch): run files -> table"
  "$PY" scripts/make_pytorch_nerf_table.py > /dev/null
  step "Report numbers and figures (report/generated/, report/figures/)"
  "$PY" scripts/make_report_assets.py --results "$RESULTS" --out report/generated > /dev/null
  "$PY" scripts/make_pytorch_nerf_figure.py > /dev/null
  "$PY" scripts/make_method_figure.py > /dev/null
  "$PY" scripts/make_results_chart.py > /dev/null
  echo
  echo "Main table (report Table 1):   $RESULTS/tables/main_table.md"
  cat "$RESULTS/tables/main_table.md"
  echo
  echo "Implementation B (report Table 3):   $RESULTS/tables/pytorch_nerf_table.md"
  cat "$RESULTS/tables/pytorch_nerf_table.md"
}

# ------------------------------------------------------------------------------------------------------------ modes
case "$MODE" in
  -h|--help)
    awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0" ;;   # print the comment header above

  --setup-light)
    require_python
    step "Installing the packages needed to rebuild tables and figures"
    "$PY" -m pip install numpy pandas scipy matplotlib pyyaml pillow ;;

  --setup)
    require_python
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv \
      || echo "   (no NVIDIA GPU visible: training needs one, --tables-only does not)"
    step "PyTorch (for a specific CUDA version pick the command from https://pytorch.org/get-started/locally/)"
    "$PY" -c 'import torch' 2>/dev/null || "$PY" -m pip install torch torchvision
    step "Implementation A: nerfstudio, evaluation packages, and this repository as a package"
    "$PY" -m pip install -r requirements.txt
    "$PY" -m pip install -e .
    step "Implementation B: its extra packages"
    "$PY" -m pip install -r pytorch_nerf/requirements.txt
    step "Done. Next: bash run_all.sh --check" ;;

  --check)
    require_python
    "$PY" -V
    "$PY" - <<'PYCHECK'
import importlib
for name in ["numpy", "pandas", "scipy", "matplotlib", "torch", "nerfstudio", "lpips", "skimage", "pytest", "pptx"]:
    try:
        module = importlib.import_module(name)
        print(f"  ok       {name:11s} {getattr(module, '__version__', '')}")
    except Exception:
        print(f"  missing  {name}")
try:
    import torch
    print("  cuda    ", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
except Exception:
    pass
PYCHECK
    for path in "$DATA_ROOT/lego/transforms_train.json" "$MANIFESTS/index.json" "$RESULTS/runs" "$RESULTS/logs" \
                "$RESULTS/pytorch_nerf/runs" "pytorch_nerf/recovery"; do
      [ -e "$path" ] && echo "  present  $path" || echo "  missing  $path"
    done ;;

  --test)
    require_python
    step "Implementation A tests (maths, data, statistics; nerfstudio tests are skipped if it is not installed)"
    "$PY" -m pytest -q tests
    step "Implementation B tests (need PyTorch)"
    (cd pytorch_nerf && "$PY" -m pytest -q tests) ;;

  --tables-only)
    require_python
    rebuild_tables ;;

  --report)
    require_python
    rebuild_tables
    command -v latexmk >/dev/null 2>&1 || die "latexmk not found (install TeX Live), or open report/main.tex in Overleaf"
    step "Compiling report/main.pdf"
    (cd report && latexmk -pdf -interaction=nonstopmode -quiet main.tex)
    cp report/main.pdf docs/UCS532_P16_report.pdf
    echo "   wrote docs/UCS532_P16_report.pdf" ;;

  --slides)
    require_python
    step "Rebuilding the 10-slide deck from committed results"
    (cd slides && "$PY" make_slide_images.py && "$PY" build_deck.py) ;;

  full)
    require_python
    step "Data: NeRF-synthetic -> $DATA_ROOT (skipped if present)"
    [ -f "$DATA_ROOT/lego/transforms_train.json" ] || bash scripts/get_data.sh
    step "Splits: write the manifests on first use, then verify their hashes"
    [ -f "$MANIFESTS/lego_n8.json" ] || "$PY" scripts/make_manifests.py --data-root "$DATA_ROOT" --manifests "$MANIFESTS"
    "$PY" scripts/make_manifests.py --check --manifests "$MANIFESTS"
    AMP_FLAG=""; [ "$AMP" = "1" ] && AMP_FLAG="--amp"
    step "Training plan '$PLAN': $ITERS iterations x $RAYS rays per run on $DEVICE (finished runs are skipped)"
    "$PY" scripts/run_all.py --plan "$PLAN" --iters "$ITERS" --device "$DEVICE" --rays "$RAYS" $AMP_FLAG ${ONLY:+--only "$ONLY"}
    rebuild_tables ;;

  *)
    die "unknown mode '$MODE' (bash run_all.sh --help lists the modes)" ;;
esac
# changes made as per requirement 

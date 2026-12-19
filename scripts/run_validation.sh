#!/usr/bin/env bash
# =============================================================================
# Validation run for a fresh checkout of main.
#
# Runs every check in order, keeps going if one fails, and writes everything to
#   logs/validation_<host>_<YYYYmmdd-HHMMSS>.log
# so the log can be committed and reviewed by the other author.
#
# Usage:
#   bash scripts/run_validation.sh                 # env, lint, tests, slow test, quickstart, paper
#   bash scripts/run_validation.sh --full          # + re-evaluate the flagship checkpoint on the
#                                                  #   full dataset and diff results/ (needs data/)
#   bash scripts/run_validation.sh --full --data_dir data/elsevier_v3
#   bash scripts/run_validation.sh --quick         # skip the slow test and quickstart (minutes)
#
# Tracked files are never left modified: regenerated results are copied into logs/
# and the committed versions are restored, so only the log needs to be committed.
#
# Environment:
#   PYTHON   interpreter to use (default: .venv/bin/python if present, else python3)
#   THREADS  OMP/MKL threads for CPU stages (default: 4)
# =============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

FULL=0
QUICK=0
DATA_DIR="data/mdvrp_v3"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) FULL=1; shift ;;
    --quick) QUICK=1; shift ;;
    --data_dir) DATA_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1"; exit 2 ;;
  esac
done

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi
export OMP_NUM_THREADS="${THREADS:-4}" MKL_NUM_THREADS="${THREADS:-4}"

mkdir -p logs
LOG="logs/validation_$(hostname -s)_$(date +%Y%m%d-%H%M%S).log"
declare -a SUMMARY=()

log() { echo -e "$*" | tee -a "$LOG"; }

# run_stage <name> <command...>: runs a stage, records PASS/FAIL and its duration.
run_stage() {
  local name="$1"; shift
  log "\n================================================================"
  log "STAGE: $name"
  log "CMD:   $*"
  log "START: $(date -Is)"
  log "================================================================"
  local t0=$SECONDS
  "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  local dt=$((SECONDS - t0))
  if [[ $rc -eq 0 ]]; then SUMMARY+=("PASS  ${dt}s  $name"); else SUMMARY+=("FAIL  ${dt}s  $name (exit $rc)"); fi
  log "END:   $(date -Is)  exit=$rc  (${dt}s)"
}

# ---------------------------------------------------------------------------
log "ARGUS-MDVRP validation run"
log "Date:      $(date -Is)"
log "Host:      $(hostname -s)  |  $(uname -sr)"
log "Commit:    $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
log "Branch:    $(git rev-parse --abbrev-ref HEAD)"
log "Dirty:     $(git status --porcelain | grep -v '^?? logs/' | wc -l) changed file(s)"
log "Python:    $PYTHON  ($($PYTHON --version 2>&1))"
log "Threads:   $OMP_NUM_THREADS   Full: $FULL   Quick: $QUICK   Data dir: $DATA_DIR"

run_stage "environment" "$PYTHON" -c '
import platform, torch, numpy, scipy, sklearn, matplotlib
print("python", platform.python_version())
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu", p.name, f"{p.total_memory/2**30:.1f} GiB")
print("numpy", numpy.__version__, "| scipy", scipy.__version__, "| sklearn", sklearn.__version__, "| matplotlib", matplotlib.__version__)
'
command -v nvidia-smi >/dev/null && run_stage "nvidia-smi" nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
log "\nRAM: $(free -h | awk '/Mem:/{print $2" total, "$7" available"}')   CPUs: $(nproc)"

if "$PYTHON" -m ruff --version >/dev/null 2>&1; then
  run_stage "lint (ruff)" "$PYTHON" -m ruff check .
else
  SUMMARY+=("SKIP  lint (ruff not installed: pip install ruff)")
fi

run_stage "fast tests" "$PYTHON" -m pytest -v -p no:cacheprovider -m "not slow"

run_stage "notebook in sync with generator" bash -c \
  "$PYTHON scripts/build_colab_dataset_notebook.py && git diff --exit-code --stat notebooks/colab_dataset_generator.ipynb"

if [[ $QUICK -eq 0 ]]; then
  run_stage "slow end-to-end test (generate -> train -> evaluate)" \
    "$PYTHON" -m pytest -v -p no:cacheprovider -m slow --durations=5

  run_stage "pretrained quickstart (N=12,20,32,50)" \
    "$PYTHON" scripts/evaluate_quickstart.py --scales 12,20,32,50 --num_graphs 3 --alns_iters 100
else
  SUMMARY+=("SKIP  slow test and quickstart (--quick)")
fi

if [[ $FULL -eq 1 ]]; then
  # Re-evaluating rewrites results/argus_global_summary.json; the diff shows whether the
  # renamed code and checkpoint reproduce the numbers reported in the paper.
  run_stage "re-evaluate flagship checkpoint on full test sets" \
    "$PYTHON" scripts/train_multiscale.py --data_dir "$DATA_DIR" --eval_only
  run_stage "diff of results/ against committed paper numbers" \
    bash -c "git diff --stat -- results/ && git diff -U0 -- results/argus_global_summary.json | head -200"
  STAMP="$(basename "$LOG" .log)"
  cp results/argus_global_summary.json "logs/${STAMP}_argus_global_summary.json" 2>/dev/null
  git checkout -- results/
  log "Regenerated summary saved to logs/${STAMP}_argus_global_summary.json; results/ restored."
fi

if command -v latexmk >/dev/null; then
  run_stage "paper build (IEEEtran)" bash -c \
    "cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null && \
     ! grep -E 'undefined|multiply defined' main.log && pdfinfo main.pdf | grep Pages"
  git checkout -- paper/main.pdf   # the build was only a check; keep the committed PDF
else
  SUMMARY+=("SKIP  paper build (latexmk not installed)")
fi

# ---------------------------------------------------------------------------
log "\n================================================================"
log "SUMMARY  ($(date -Is))"
log "================================================================"
for line in "${SUMMARY[@]}"; do log "$line"; done
log "\nLog file: $LOG"
log "Commit it with:  git add logs/ && git commit -m \"logs: validation run on $(hostname -s)\" && git push"

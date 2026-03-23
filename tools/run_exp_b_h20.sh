#!/usr/bin/env bash
# run_exp_b_h20.sh
# Runs Experiment B only (cross-task persistent KG benchmark) in parallel.
#
# Experiment B — multi_task_scene.py main benchmark:
#   KG-ADAPT vs New-KG
#
# Benchmark:
#   - cross breakfast -> movie      (shared scenes 69,134)
#
# Usage:
#   bash tools/run_exp_b_h20.sh --real-llm
#   bash tools/run_exp_b_h20.sh --real-llm --max-parallel 4
#   bash tools/run_exp_b_h20.sh --real-llm --seeds 1,2,3
#
# Notes:
#   - multi_task_scene.py already uses the same RNG seed for KG-ADAPT and New-KG.
#   - Default parallelism is 1 job; the effective upper bound is 1 job total.
#   - When parallelism > 1, Xvfb is used to isolate Unity / AI2-THOR displays.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

usage() {
    cat <<'EOF'
Usage:
  bash tools/run_exp_b_h20.sh [--real-llm] [--seeds 1,2,3] [--max-parallel N]

Options:
  --real-llm          Use real LLM API
  --seeds S           Comma-separated seeds passed to multi_task_scene.py (default: 1,2,3)
  --max-parallel N    Maximum concurrent benchmark jobs (default: 1)
  -h, --help          Show this help

Environment:
  MAX_PARALLEL_JOBS     Fallback for --max-parallel
  MAX_CONTROLLER_STEPS  Per-run controller budget (default: 4000)
EOF
}

REAL_LLM_ARGS=()
USE_REAL_LLM=false
MAX_PARALLEL_JOBS="${MAX_PARALLEL_JOBS:-1}"
SEEDS="1,2,3"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --real-llm)
            REAL_LLM_ARGS=(--real-llm)
            USE_REAL_LLM=true
            shift
            ;;
        --seeds)
            [[ $# -ge 2 ]] || { echo "[ERROR] --seeds requires a value" >&2; exit 1; }
            SEEDS="$2"
            shift 2
            ;;
        --seeds=*)
            SEEDS="${1#*=}"
            shift
            ;;
        --max-parallel)
            [[ $# -ge 2 ]] || { echo "[ERROR] --max-parallel requires a value" >&2; exit 1; }
            MAX_PARALLEL_JOBS="$2"
            shift 2
            ;;
        --max-parallel=*)
            MAX_PARALLEL_JOBS="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! [[ "$MAX_PARALLEL_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --max-parallel must be a positive integer" >&2
    exit 1
fi

if ! [[ "$SEEDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "[ERROR] --seeds must be a comma-separated list like 1,2,3" >&2
    exit 1
fi

export DISPLAY="${DISPLAY:-:0}"
export PYTHONPATH=src:epog-main
export PYTHONUNBUFFERED=1
export MAX_CONTROLLER_STEPS="${MAX_CONTROLLER_STEPS:-4000}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://toapis.com/v1}"
unset ALL_PROXY all_proxy HTTP_PROXY HTTPS_PROXY http_proxy https_proxy 2>/dev/null || true

if $USE_REAL_LLM; then
    if [[ -z "${DEEPSEEK_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
        echo "[ERROR] --real-llm requires DEEPSEEK_API_KEY or OPENAI_API_KEY in the current shell" >&2
        echo "[ERROR] If you added them to ~/.bashrc, run: source ~/.bashrc" >&2
        exit 1
    fi
fi

PY=".venv/bin/python"
SCRIPT_B="experiments/multi_task_scene.py"

RUN_TS="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="temp/run_exp_b_h20_${RUN_TS}"
LOG_DIR="$RUN_ROOT/logs"
ARTIFACT_DIR="$RUN_ROOT/artifacts"
mkdir -p "$LOG_DIR" "$ARTIFACT_DIR"

declare -a JOB_NAMES=()
declare -a JOB_TASKS=()
declare -a JOB_SCENES=()
declare -a JOB_OUTPUT_DIRS=()
declare -a JOB_LOGS=()

add_job() {
    local label="$1"
    local tasks="$2"
    local scenes="$3"
    local output_dir="$ARTIFACT_DIR/$label"
    mkdir -p "$output_dir"
    JOB_NAMES+=("$label")
    JOB_TASKS+=("$tasks")
    JOB_SCENES+=("$scenes")
    JOB_OUTPUT_DIRS+=("$output_dir")
    JOB_LOGS+=("$LOG_DIR/${label}.log")
}

add_job "expB_cross_breakfast_movie" "prepare_breakfast,movie_and_snack_night" "69,134"

TOTAL_JOBS="${#JOB_NAMES[@]}"
EFFECTIVE_PARALLEL="$MAX_PARALLEL_JOBS"
if [[ "$EFFECTIVE_PARALLEL" -gt "$TOTAL_JOBS" ]]; then
    EFFECTIVE_PARALLEL="$TOTAL_JOBS"
fi

USE_PARALLEL=false
if command -v Xvfb &>/dev/null && [[ "$EFFECTIVE_PARALLEL" -gt 1 ]]; then
    USE_PARALLEL=true
fi

declare -a BG_PIDS=()
declare -a BG_NAMES=()
declare -a BG_LOGS=()
declare -a XVFB_PIDS=()
FAILED_JOBS=0
COMPLETED_JOBS=0

cleanup() {
    local pid
    for pid in "${BG_PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${XVFB_PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT

run_job() {
    local idx="$1"
    local display="$2"
    local tasks="${JOB_TASKS[$idx]}"
    local scenes="${JOB_SCENES[$idx]}"
    local output_dir="${JOB_OUTPUT_DIRS[$idx]}"
    local log_file="${JOB_LOGS[$idx]}"

    DISPLAY="$display" \
    "$PY" "$SCRIPT_B" \
        --exp main \
        --tasks "$tasks" \
        --scenes "$scenes" \
        --seeds "$SEEDS" \
        --output-dir "$output_dir" \
        --use-detic \
        "${REAL_LLM_ARGS[@]}" \
        >"$log_file" 2>&1
}

wait_for_one_job() {
    local finished_pid=""
    local status=0
    local new_pids=()
    local new_names=()
    local new_logs=()
    local pid name log
    local i

    if wait -n -p finished_pid "${BG_PIDS[@]}"; then
        status=0
    else
        status=$?
    fi

    for i in "${!BG_PIDS[@]}"; do
        pid="${BG_PIDS[$i]}"
        name="${BG_NAMES[$i]}"
        log="${BG_LOGS[$i]}"
        if [[ "$pid" == "$finished_pid" ]]; then
            if [[ "$status" -eq 0 ]]; then
                COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                echo "[$(date '+%H:%M:%S')] [DONE] $name"
            else
                FAILED_JOBS=$((FAILED_JOBS + 1))
                echo "[$(date '+%H:%M:%S')] [FAIL] $name  log=$log" >&2
            fi
            continue
        fi
        new_pids+=("$pid")
        new_names+=("$name")
        new_logs+=("$log")
    done

    BG_PIDS=("${new_pids[@]}")
    BG_NAMES=("${new_names[@]}")
    BG_LOGS=("${new_logs[@]}")
}

echo "======================================================================"
echo "  Experiment B: Cross-task persistent KG benchmark"
echo "  Budget: MAX_CONTROLLER_STEPS=${MAX_CONTROLLER_STEPS}"
echo "  LLM: ${REAL_LLM_ARGS[*]:-mock semantic}"
echo "  Seeds: ${SEEDS}"
echo "  Jobs: ${TOTAL_JOBS}"
echo "  Parallel: $(if $USE_PARALLEL; then echo "${EFFECTIVE_PARALLEL} (Xvfb isolated)"; else echo "1 (serial)"; fi)"
echo "  Run root: ${RUN_ROOT}"
echo "======================================================================"

if ! $USE_PARALLEL && [[ "$EFFECTIVE_PARALLEL" -gt 1 ]]; then
    echo "[INFO] Xvfb not found; falling back to serial mode on DISPLAY=${DISPLAY}"
fi

if $USE_PARALLEL; then
    DISPLAY_OFFSET=10
    for idx in "${!JOB_NAMES[@]}"; do
        while [[ "${#BG_PIDS[@]}" -ge "$EFFECTIVE_PARALLEL" ]]; do
            wait_for_one_job
        done

        disp=":$((DISPLAY_OFFSET + idx))"
        if ! pgrep -f "Xvfb $disp " &>/dev/null; then
            Xvfb "$disp" -screen 0 1024x768x24 -ac >/dev/null 2>&1 &
            XVFB_PIDS+=("$!")
            sleep 1
        fi

        echo "[$(date '+%H:%M:%S')] [START] ${JOB_NAMES[$idx]}  display=$disp  log=${JOB_LOGS[$idx]}"
        run_job "$idx" "$disp" &
        BG_PIDS+=("$!")
        BG_NAMES+=("${JOB_NAMES[$idx]}")
        BG_LOGS+=("${JOB_LOGS[$idx]}")
    done

    while [[ "${#BG_PIDS[@]}" -gt 0 ]]; do
        wait_for_one_job
    done
else
    for idx in "${!JOB_NAMES[@]}"; do
        echo "[$(date '+%H:%M:%S')] [START] ${JOB_NAMES[$idx]}  display=$DISPLAY  log=${JOB_LOGS[$idx]}"
        if run_job "$idx" "$DISPLAY"; then
            COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
            echo "[$(date '+%H:%M:%S')] [DONE] ${JOB_NAMES[$idx]}"
        else
            FAILED_JOBS=$((FAILED_JOBS + 1))
            echo "[$(date '+%H:%M:%S')] [FAIL] ${JOB_NAMES[$idx]}  log=${JOB_LOGS[$idx]}" >&2
        fi
    done
fi

trap - EXIT
cleanup

echo ""
echo "======================================================================"
echo "  Completed jobs: ${COMPLETED_JOBS}/${TOTAL_JOBS}"
echo "  Failed jobs: ${FAILED_JOBS}"
echo "  Logs: ${LOG_DIR}"
echo "  Artifacts: ${ARTIFACT_DIR}"
echo "======================================================================"

if [[ "$FAILED_JOBS" -gt 0 ]]; then
    exit 1
fi

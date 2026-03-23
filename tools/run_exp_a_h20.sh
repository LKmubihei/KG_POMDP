#!/usr/bin/env bash
# run_exp_a_h20.sh
# Runs Experiment A only (single-task ablation) in parallel.
#
# Experiment A — long_horizon_comparison.py:
#   KG-ADAPT | No-LLM | Heuristic | No-D
#   Tasks:
#     - prepare_breakfast        (scenes 4,69,134)
#     - movie_and_snack_night    (scenes 69,86,134)
#     - working_in_bedroom       (scenes 377,524,615)
#
# Usage:
#   bash tools/run_exp_a_h20.sh
#   bash tools/run_exp_a_h20.sh --real-llm
#   bash tools/run_exp_a_h20.sh --real-llm --max-parallel 3
#   bash tools/run_exp_a_h20.sh --real-llm --partial-kg
#
# Notes:
#   - Default parallelism is 3 jobs; the effective upper bound is 3 jobs total.
#   - When parallelism > 1, Xvfb is used to isolate Unity / AI2-THOR displays.
#   - --partial-kg is optional. Without it, all task-object steps start as search.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

usage() {
    cat <<'EOF'
Usage:
  bash tools/run_exp_a_h20.sh [--real-llm] [--partial-kg] [--max-parallel N]

Options:
  --real-llm          Use real LLM API
  --partial-kg        Use partial KG so some task objects start with known locations
  --max-parallel N    Maximum concurrent task jobs (default: 3)
  -h, --help          Show this help

Environment:
  MAX_PARALLEL_JOBS     Fallback for --max-parallel
  MAX_CONTROLLER_STEPS  Per-run controller budget (default: 4000)
  METHODS_OVERRIDE      Override methods, e.g. KG-ADAPT,No-LLM,Heuristic,No-D
EOF
}

REAL_LLM_ARGS=()
PARTIAL_KG_ARGS=()
USE_REAL_LLM=false
MAX_PARALLEL_JOBS="${MAX_PARALLEL_JOBS:-3}"
METHODS="${METHODS_OVERRIDE:-KG-ADAPT,No-LLM,Heuristic,No-D}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --real-llm)
            REAL_LLM_ARGS=(--real-llm)
            USE_REAL_LLM=true
            shift
            ;;
        --partial-kg)
            PARTIAL_KG_ARGS=(--partial-kg)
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
SCRIPT_A="experiments/long_horizon_comparison.py"

RUN_TS="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="temp/run_exp_a_h20_${RUN_TS}"
LOG_DIR="$RUN_ROOT/logs"
ARTIFACT_DIR="$RUN_ROOT/artifacts"
mkdir -p "$LOG_DIR" "$ARTIFACT_DIR"

declare -a JOB_NAMES=()
declare -a JOB_TASKS=()
declare -a JOB_SCENES=()
declare -a JOB_LOGS=()

add_job() {
    local label="$1"
    local task="$2"
    local scenes="$3"
    JOB_NAMES+=("$label")
    JOB_TASKS+=("$task")
    JOB_SCENES+=("$scenes")
    JOB_LOGS+=("$LOG_DIR/${label}.log")
}

add_job "expA_prepare_breakfast" "prepare_breakfast" "4,69,134"
add_job "expA_movie_and_snack_night" "movie_and_snack_night" "69,86,134"
add_job "expA_working_in_bedroom" "working_in_bedroom" "377,524,615"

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
declare -a BG_TASKS=()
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

archive_latest_result() {
    local task="$1"
    local latest=""
    latest="$(ls -1t "temp/results_${task}_"*.json 2>/dev/null | head -n 1 || true)"
    if [[ -n "$latest" && -f "$latest" ]]; then
        cp "$latest" "$ARTIFACT_DIR/"
    fi
}

run_job() {
    local idx="$1"
    local display="$2"
    local task="${JOB_TASKS[$idx]}"
    local scenes="${JOB_SCENES[$idx]}"
    local log_file="${JOB_LOGS[$idx]}"

    DISPLAY="$display" \
    "$PY" "$SCRIPT_A" \
        --task "$task" \
        --scenes "$scenes" \
        --methods "$METHODS" \
        --use-detic \
        "${PARTIAL_KG_ARGS[@]}" \
        "${REAL_LLM_ARGS[@]}" \
        >"$log_file" 2>&1
}

wait_for_one_job() {
    local finished_pid=""
    local status=0
    local new_pids=()
    local new_names=()
    local new_tasks=()
    local new_logs=()
    local pid name task log
    local i

    if wait -n -p finished_pid "${BG_PIDS[@]}"; then
        status=0
    else
        status=$?
    fi

    for i in "${!BG_PIDS[@]}"; do
        pid="${BG_PIDS[$i]}"
        name="${BG_NAMES[$i]}"
        task="${BG_TASKS[$i]}"
        log="${BG_LOGS[$i]}"
        if [[ "$pid" == "$finished_pid" ]]; then
            if [[ "$status" -eq 0 ]]; then
                COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                archive_latest_result "$task"
                echo "[$(date '+%H:%M:%S')] [DONE] $name"
            else
                FAILED_JOBS=$((FAILED_JOBS + 1))
                echo "[$(date '+%H:%M:%S')] [FAIL] $name  log=$log" >&2
            fi
            continue
        fi
        new_pids+=("$pid")
        new_names+=("$name")
        new_tasks+=("$task")
        new_logs+=("$log")
    done

    BG_PIDS=("${new_pids[@]}")
    BG_NAMES=("${new_names[@]}")
    BG_TASKS=("${new_tasks[@]}")
    BG_LOGS=("${new_logs[@]}")
}

echo "======================================================================"
echo "  Experiment A: Single-task ablation"
echo "  Budget: MAX_CONTROLLER_STEPS=${MAX_CONTROLLER_STEPS}"
echo "  LLM: ${REAL_LLM_ARGS[*]:-mock semantic}"
echo "  Partial KG: $(if [[ ${#PARTIAL_KG_ARGS[@]} -gt 0 ]]; then echo yes; else echo no; fi)"
echo "  Methods: ${METHODS}"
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
        BG_TASKS+=("${JOB_TASKS[$idx]}")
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
            archive_latest_result "${JOB_TASKS[$idx]}"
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
echo "  Copied artifacts: ${ARTIFACT_DIR}"
echo "  Original raw results: temp/results_<task>_*.json"
echo "======================================================================"

if [[ "$FAILED_JOBS" -gt 0 ]]; then
    exit 1
fi

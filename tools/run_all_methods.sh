#!/usr/bin/env bash
# run_all_methods.sh
# Runs the 5-method ablation study × 3 tasks × matching scenes.
#
# Experiment A — long_horizon_comparison.py (single-task ablation):
#   KG-ADAPT | No-LLM | Heuristic | No-D
#   Tasks: prepare_breakfast, movie_and_snack_night, working_in_bedroom
#
# Experiment B — multi_task_scene.py (cross-task KG persistence):
#   KG-ADAPT vs New-KG across: prepare_breakfast → movie_and_snack_night
#
# Usage:
#   bash tools/run_all_methods.sh               # mock LLM (fast, no API key)
#   bash tools/run_all_methods.sh --real-llm    # real GPT-5 (needs DEEPSEEK_API_KEY)
#
# Budget: MAX_CONTROLLER_STEPS=4000 per scene run.
#
# Why 4000?  Detic scanning is expensive:
#   - Room visit: 16 TeleportFull (n_scan_positions)
#   - Per anchor: up to 4 viewpoints × 3 yaw_offsets × 4 horizons = 48 TeleportFull
#   - Worst case (3 rooms × 3 anchors): (16 + 3×48) × 3 ≈ 480 scan steps
#   - Add POMDP iterations, container-opening, navigation ≈ 1500-3000 total
#   → 4000 gives 25% headroom above worst-case; oracle/No-LLM rarely exceed 1500.

set -euo pipefail
cd "$(dirname "$0")/.."

REAL_LLM=""
if [[ "${1:-}" == "--real-llm" ]]; then
    REAL_LLM="--real-llm"
fi

export DISPLAY=:0
export PYTHONPATH=src:epog-main
export MAX_CONTROLLER_STEPS=4000
unset ALL_PROXY all_proxy http_proxy https_proxy 2>/dev/null || true

PY=".venv/bin/python"
mkdir -p temp

echo "======================================================================"
echo "  KG-ADAPT 5-method ablation study"
echo "  Budget: MAX_CONTROLLER_STEPS=${MAX_CONTROLLER_STEPS}"
echo "  LLM: ${REAL_LLM:-mock semantic}"
echo "  Vision: Detic (real visual model, score_thresh=0.15)"
echo "======================================================================"

# ── Experiment A: single-task ablation (long_horizon_comparison.py) ──────────
SCRIPT_A="experiments/long_horizon_comparison.py"
METHODS="KG-ADAPT,No-LLM,Heuristic,No-D"

echo ""
echo "===== Experiment A: Single-task ablation (KG-ADAPT / No-LLM / Heuristic / No-D) ====="

echo ""
echo ">>> A-1/3: prepare_breakfast  (scenes 4,69,134)"
$PY $SCRIPT_A \
    --task prepare_breakfast \
    --scenes 4,69,134 \
    --methods "$METHODS" \
    --use-detic \
    $REAL_LLM \
    2>&1 | tee temp/expA_breakfast_$(date +%Y%m%d_%H%M%S).log

echo ""
echo ">>> A-2/3: movie_and_snack_night  (scenes 69,86,134)"
$PY $SCRIPT_A \
    --task movie_and_snack_night \
    --scenes 69,86,134 \
    --methods "$METHODS" \
    --use-detic \
    $REAL_LLM \
    2>&1 | tee temp/expA_movie_$(date +%Y%m%d_%H%M%S).log

echo ""
echo ">>> A-3/3: working_in_bedroom  (scenes 377,524,615)"
$PY $SCRIPT_A \
    --task working_in_bedroom \
    --scenes 377,524,615 \
    --methods "$METHODS" \
    --use-detic \
    $REAL_LLM \
    2>&1 | tee temp/expA_bedroom_$(date +%Y%m%d_%H%M%S).log

# ── Experiment B: cross-task KG persistence (multi_task_scene.py) ────────────
SCRIPT_B="experiments/multi_task_scene.py"

echo ""
echo "===== Experiment B: Cross-task KG persistence (KG-ADAPT vs New-KG) ====="

# B-1: Cross-task sequence — prepare_breakfast → movie_and_snack_night
#      Shared scenes: 69, 134
echo ""
echo ">>> B-1: cross-task  prepare_breakfast → movie_and_snack_night  (scenes 69,134)"
$PY $SCRIPT_B \
    --exp main \
    --tasks "prepare_breakfast,movie_and_snack_night" \
    --scenes 69,134 \
    --seeds 1 \
    --use-detic \
    $REAL_LLM \
    2>&1 | tee temp/expB_cross_breakfast_movie_$(date +%Y%m%d_%H%M%S).log

# B-2: Same-task repeat — prepare_breakfast × 2 (scene reset, KG kept)
#      Uses all 3 breakfast scenes: 4, 69, 134
echo ""
echo ">>> B-2: same-task ×2  prepare_breakfast  (scenes 4,69,134)"
$PY $SCRIPT_B \
    --exp main \
    --tasks "prepare_breakfast,prepare_breakfast" \
    --scenes 4,69,134 \
    --seeds 1 \
    --use-detic \
    $REAL_LLM \
    2>&1 | tee temp/expB_repeat_breakfast_$(date +%Y%m%d_%H%M%S).log

# B-3: Same-task repeat — movie_and_snack_night × 2
#      Uses all 3 movie scenes: 69, 86, 134
echo ""
echo ">>> B-3: same-task ×2  movie_and_snack_night  (scenes 69,86,134)"
$PY $SCRIPT_B \
    --exp main \
    --tasks "movie_and_snack_night,movie_and_snack_night" \
    --scenes 69,86,134 \
    --seeds 1 \
    --use-detic \
    $REAL_LLM \
    2>&1 | tee temp/expB_repeat_movie_$(date +%Y%m%d_%H%M%S).log

# B-4: Same-task repeat — working_in_bedroom × 2
#      Uses all 3 bedroom scenes: 377, 524, 615
echo ""
echo ">>> B-4: same-task ×2  working_in_bedroom  (scenes 377,524,615)"
$PY $SCRIPT_B \
    --exp main \
    --tasks "working_in_bedroom,working_in_bedroom" \
    --scenes 377,524,615 \
    --seeds 1 \
    --use-detic \
    $REAL_LLM \
    2>&1 | tee temp/expB_repeat_bedroom_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "======================================================================"
echo "  All done. JSON artifacts in temp/"
echo "  Exp A logs: temp/expA_*.log          (single-task ablation)"
echo "  Exp B logs: temp/expB_*.log          (KG persistence)"
echo "    B-1 cross-task:  breakfast→movie   (scenes 69,134)"
echo "    B-2 same-task×2: breakfast         (scenes 4,69,134)"
echo "    B-3 same-task×2: movie             (scenes 69,86,134)"
echo "    B-4 same-task×2: bedroom           (scenes 377,524,615)"
echo "======================================================================"

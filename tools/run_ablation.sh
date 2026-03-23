#!/usr/bin/env bash
# run_ablation.sh — 3 任务 × 7 场景消融实验（双任务并行版）
#
# 加速策略：
#   1. 同一场景所有方法在一个 Python 进程里跑（省去重复模型加载）
#   2. 最多两个任务并行（各用独立 Xvfb 虚拟显示），互不干扰
#
# 预计耗时：~2~3.5h（vs 原版 4.5~7.5h，使用真实 Detic）
#
# 用法：
#   bash tools/run_ablation.sh                    # 自动输出目录
#   bash tools/run_ablation.sh temp/my_ablation   # 指定目录
#   bash tools/run_ablation.sh "" --skip-done     # 断点续跑
#
# 依赖：
#   apt install xvfb   (并行模式需要)
#   OPENAI_API_KEY 环境变量

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${1:-$ROOT_DIR/temp/ablation_$(date +%Y%m%d_%H%M%S)}"
SKIP_DONE="${2:-}"

# ── 前置检查 ──────────────────────────────────────────────────
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "[ERROR] OPENAI_API_KEY is not set" >&2; exit 1
fi
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://toapis.com/v1}"
MAX_PARALLEL_TASKS="${MAX_PARALLEL_TASKS:-2}"
METHODS_OVERRIDE="${METHODS_OVERRIDE:-}"
PYTHON="$ROOT_DIR/.venv/bin/python"
mkdir -p "$OUTPUT_DIR"
RESULTS_JSONL="$OUTPUT_DIR/results.jsonl"
[[ -f "$RESULTS_JSONL" ]] || : > "$RESULTS_JSONL"

# ── 实验矩阵 ──────────────────────────────────────────────────
# 按任务分组（并行时每组用独立 display）
declare -A TASK_SCENES
TASK_SCENES["prepare_breakfast"]="4 69"
TASK_SCENES["movie_and_snack_night"]="69 86 134"
TASK_SCENES["working_in_bedroom"]="377 524"

METHODS=("KG-ADAPT" "No-LLM" "Partial-PDDL" "U-only" "EPoG-LLM")
if [[ -n "$METHODS_OVERRIDE" ]]; then
  IFS=',' read -r -a METHODS <<<"$METHODS_OVERRIDE"
fi

# ── 检测并行能力 ───────────────────────────────────────────────
USE_PARALLEL=false
if command -v Xvfb &>/dev/null && [[ "$MAX_PARALLEL_TASKS" -gt 1 ]]; then
  USE_PARALLEL=true
  echo "[INFO] 检测到 Xvfb，启用最多 ${MAX_PARALLEL_TASKS} 个任务组并行"
else
  echo "[INFO] 未找到 Xvfb，使用串行模式（安装: sudo apt install xvfb）"
fi

# ── 核心：单场景跑所有方法（一个 Python 进程） ────────────────
run_scene_batch() {
  local task="$1"
  local scene="$2"
  local display="$3"   # e.g. :10
  local scene_log="$OUTPUT_DIR/${task}_scene${scene}_ALL.log"

  # skip-done：检查所有方法 json 是否都存在
  if [[ "$SKIP_DONE" == "--skip-done" ]]; then
    local all_done=true
    for method in "${METHODS[@]}"; do
      local jf="$OUTPUT_DIR/${task}_scene${scene}_${method// /-}.json"
      [[ -f "$jf" ]] || { all_done=false; break; }
    done
    if $all_done; then
      echo "  [SKIP] $task / scene $scene（所有方法已完成）"
      return 0
    fi
  fi

  echo ""
  echo "── [$(date '+%H:%M:%S')] $task / scene $scene  display=$display ──"
  echo "   log: $scene_log"

  # 把方法列表和输出目录传给 Python
  local methods_json
  methods_json=$(printf '"%s",' "${METHODS[@]}")
  methods_json="[${methods_json%,}]"

  env \
    -u ALL_PROXY -u all_proxy \
    -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
    OPENAI_API_KEY="$OPENAI_API_KEY" \
    OPENAI_BASE_URL="$OPENAI_BASE_URL" \
    DISPLAY="$display" \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/epog-main" \
    "$PYTHON" - <<PY 2>&1 | tee "$scene_log"
import json, os, sys, time
from pathlib import Path
from openai import OpenAI

sys.path.insert(0, "$ROOT_DIR/src")
sys.path.insert(0, "$ROOT_DIR/epog-main")
os.chdir("$ROOT_DIR")

from experiments.long_horizon_comparison import run_method

task    = ${task@Q}
scene   = int(${scene@Q})
methods = ${methods_json}
out_dir = Path(${OUTPUT_DIR@Q})
jsonl   = Path(${RESULTS_JSONL@Q})

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
)

for method in methods:
    json_path = out_dir / f"{task}_scene{scene}_{method.replace(' ','-')}.json"

    # skip-done
    if json_path.exists() and "${SKIP_DONE}" == "--skip-done":
        existing = json.loads(json_path.read_text())
        if "completed" in existing:
            print(f"[SKIP] {method} already done (completed={existing['completed']})")
            continue

    print(f"\n{'='*60}")
    print(f"[{time.strftime('%H:%M:%S')}] Running: {method} / {task} / scene {scene}")
    print(f"{'='*60}")

    # KG-ADAPT / Oracle / EPoG-LLM 需要真实 LLM，其余方法不需要。
    use_llm = method in ("KG-ADAPT", "Oracle", "EPoG-LLM")
    result = run_method(
        task_dir=f"data/task/{task}",
        scene_id=scene,
        method=method,
        llm_client=client if use_llm else None,
        llm_model="gpt-5",
        partial_kg=True,
        use_detic=True,
        detic_score_thresh=0.15,
    )

    row = {
        "task":         task,
        "scene_id":     scene,
        "method":       method,
        "completed":    result.completed,
        "outer_steps":  result.outer_steps,
        "rooms":        result.rooms_visited,
        "distance_m":   result.distance_m,
        "n_d_steps":    result.n_d_steps,
        "n_u_steps":    result.n_u_steps,
        "n_goals":      result.n_goals,
        "elapsed_s":    result.elapsed_s,
        "llm_calls":    result.llm_calls,
        "failed_steps": result.failed_steps,
        "error":        result.error or "",
    }

    json_path.write_text(json.dumps(row, indent=2, ensure_ascii=False))
    with jsonl.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    status = "✓" if result.completed else "✗"
    print(f"[{time.strftime('%H:%M:%S')}] {status} {method}: "
          f"SR={'Y' if result.completed else 'N'}  "
          f"rooms={result.rooms_visited}  "
          f"elapsed={result.elapsed_s:.0f}s")
PY
}

# ── 单任务串行处理所有场景 ────────────────────────────────────
run_task_group() {
  local task="$1"
  local display="$2"
  local scenes="${TASK_SCENES[$task]}"

  echo ""
  echo "════════════════════════════════════════"
  echo " 任务组: $task  display=$display"
  echo "════════════════════════════════════════"

  for scene in $scenes; do
    run_scene_batch "$task" "$scene" "$display" || \
      echo "[WARN] $task scene $scene 部分失败，继续..." >&2
  done
}

# ── 并行/串行主调度 ───────────────────────────────────────────
start_time=$(date +%s)
XVFB_PIDS=()

echo "================================================================"
echo " KG-ADAPT 消融实验（加速版）"
echo " 输出目录: $OUTPUT_DIR"
TOTAL_SCENES=$(for t in "${!TASK_SCENES[@]}"; do echo ${TASK_SCENES[$t]}; done | wc -w)
echo " 场景总数: ${TOTAL_SCENES}"
echo " 方法: ${METHODS[*]}"
echo " 模式: $(if $USE_PARALLEL; then echo "并行（最多${MAX_PARALLEL_TASKS}任务同时跑）"; else echo '串行'; fi)"
echo "================================================================"

if $USE_PARALLEL; then
  # 为每个任务启动独立 Xvfb 和后台进程；同一时刻最多运行两个任务组
  DISPLAY_OFFSET=10
  declare -a BG_PIDS TASK_NAMES TASK_LOGS

  reap_finished_jobs() {
    local new_pids=()
    local new_names=()
    local new_logs=()
    local pid name log
    local i
    for i in "${!BG_PIDS[@]}"; do
      pid="${BG_PIDS[$i]}"
      name="${TASK_NAMES[$i]}"
      log="${TASK_LOGS[$i]}"
      if kill -0 "$pid" 2>/dev/null; then
        new_pids+=("$pid")
        new_names+=("$name")
        new_logs+=("$log")
      else
        if wait "$pid"; then
          echo "  [DONE] $name 完成 (pid=$pid)"
        else
          echo "  [FAIL] $name 失败 (pid=$pid)  log=$log" >&2
        fi
      fi
    done
    BG_PIDS=("${new_pids[@]}")
    TASK_NAMES=("${new_names[@]}")
    TASK_LOGS=("${new_logs[@]}")
  }

  idx=0
  for task in "${!TASK_SCENES[@]}"; do
    while [[ "${#BG_PIDS[@]}" -ge "$MAX_PARALLEL_TASKS" ]]; do
      wait -n "${BG_PIDS[@]}" || true
      reap_finished_jobs
    done

    disp=":$((DISPLAY_OFFSET + idx))"
    task_log="$OUTPUT_DIR/_task_${task}.log"

    # 启动 Xvfb（如果还没运行在该 display）
    if ! pgrep -f "Xvfb $disp " &>/dev/null; then
      Xvfb "$disp" -screen 0 1024x768x24 -ac &
      XVFB_PIDS+=($!)
      sleep 1   # 等 Xvfb 启动
    fi

    echo "[$(date '+%H:%M:%S')] 启动后台: $task (display=$disp)"
    run_task_group "$task" "$disp" >"$task_log" 2>&1 &
    BG_PIDS+=($!)
    TASK_NAMES+=("$task")
    TASK_LOGS+=("$task_log")
    (( idx++ )) || true
  done

  # 等待剩余任务组完成
  echo ""
  echo "等待所有任务组完成..."
  while [[ "${#BG_PIDS[@]}" -gt 0 ]]; do
    wait -n "${BG_PIDS[@]}" || true
    reap_finished_jobs
  done

  # 清理 Xvfb
  for pid in "${XVFB_PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done

else
  # 串行：按任务顺序逐场景跑
  base_display="${DISPLAY:-:0}"
  for task in "${!TASK_SCENES[@]}"; do
    run_task_group "$task" "$base_display" || true
  done
fi

# ── 汇总表 ────────────────────────────────────────────────────
echo ""
echo "================================================================"
echo " 汇总结果"
echo "================================================================"

"$PYTHON" - <<PY
import json, sys
from pathlib import Path
from collections import defaultdict

jsonl = Path(${RESULTS_JSONL@Q})
if not jsonl.exists() or not jsonl.read_text().strip():
    print("无结果数据"); sys.exit(0)

rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]

# 去重：同 (task, scene_id, method) 只保留最新一条
seen = {}
for r in rows:
    seen[(r["task"], r["scene_id"], r["method"])] = r
rows = list(seen.values())

tasks   = sorted(set(r["task"] for r in rows))
methods = ["KG-ADAPT", "No-LLM", "Partial-PDDL", "U-only", "Oracle"]
methods = [m for m in methods if any(r["method"] == m for r in rows)]

stats = defaultdict(lambda: {"sr": [], "rooms": [], "steps": [], "elapsed": []})
for r in rows:
    k = (r["task"], r["method"])
    stats[k]["sr"].append(1 if r.get("completed") else 0)
    stats[k]["rooms"].append(r.get("rooms", 0))
    stats[k]["steps"].append(r.get("outer_steps", 0))
    stats[k]["elapsed"].append(r.get("elapsed_s", 0))

# 表头
task_abbr = {
    "prepare_breakfast":     "Breakfast",
    "movie_and_snack_night": "Movie",
    "working_in_bedroom":    "Bedroom",
}
col_tasks = [task_abbr.get(t, t[:10]) for t in tasks]
print(f"\n{'方法':<16}" + "".join(f"  {t:<19}" for t in col_tasks))
print(f"{'':16}" + "".join(f"  {'SR%':>4} {'Rooms':>5} {'Steps':>5}" for _ in tasks))
print("─" * (16 + len(tasks) * 19))

for method in methods:
    row_str = f"{method:<16}"
    for task in tasks:
        k = (task, method)
        if k not in stats or not stats[k]["sr"]:
            row_str += f"  {'—':>4} {'—':>5} {'—':>5}"
        else:
            n  = len(stats[k]["sr"])
            sr = sum(stats[k]["sr"]) / n * 100
            rm = sum(stats[k]["rooms"]) / n
            st = sum(stats[k]["steps"]) / n
            row_str += f"  {sr:>3.0f}% {rm:>5.1f} {st:>5.1f}"
    print(row_str)

print("─" * (16 + len(tasks) * 19))
print(f"\n整体成功率:")
for method in methods:
    all_rows = [r for r in rows if r["method"] == method]
    if not all_rows: continue
    n  = len(all_rows)
    sr = sum(1 for r in all_rows if r.get("completed"))
    elapsed = sum(r.get("elapsed_s",0) for r in all_rows)
    print(f"  {method:<16}: {sr/n*100:5.1f}%  ({sr}/{n})  总耗时 {elapsed/60:.1f}min")

n_done = len(rows)
print(f"\n完成: {n_done} 次运行")
print(f"JSONL: ${RESULTS_JSONL}")
PY

total_elapsed=$(( $(date +%s) - start_time ))
echo ""
echo "总耗时: $((total_elapsed/3600))h $((total_elapsed%3600/60))m ${total_elapsed}s"
echo "输出目录: $OUTPUT_DIR"

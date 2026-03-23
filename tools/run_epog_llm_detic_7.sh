#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTDIR="${1:-$ROOT_DIR/temp/epog_detic_7_$(date +%Y%m%d_%H%M%S)}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "[ERROR] OPENAI_API_KEY is not set" >&2
  exit 1
fi

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://toapis.com/v1}"
export OUTDIR
mkdir -p "$OUTDIR"

env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
OPENAI_API_KEY="$OPENAI_API_KEY" \
OPENAI_BASE_URL="$OPENAI_BASE_URL" \
DISPLAY="${DISPLAY:-:0}" \
PYTHONUNBUFFERED=1 \
PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/epog-main" \
"$ROOT_DIR/.venv/bin/python" - <<'PY' | tee "$OUTDIR/run.log"
from openai import OpenAI
from experiments.long_horizon_comparison import run_method
from pathlib import Path
import os, json

outdir = Path(os.environ["OUTDIR"])
outdir.mkdir(parents=True, exist_ok=True)
jsonl = outdir / "results.jsonl"
max_controller_steps = int(os.environ.get("MAX_CONTROLLER_STEPS", "0") or "0")
if max_controller_steps <= 0:
    max_controller_steps = None
max_action_budget = None if max_controller_steps is not None else 4

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
)

task_scenes = {
    "prepare_breakfast": [4, 69],
    "movie_and_snack_night": [69, 86, 134],
    "working_in_bedroom": [377, 524],
}

rows = []
for task, scenes in task_scenes.items():
    for scene_id in scenes:
        print(f"\n=== EPoG-LLM / {task} / scene {scene_id} ===", flush=True)
        r = run_method(
            task_dir=f"data/task/{task}",
            scene_id=scene_id,
            method="EPoG-LLM",
            llm_client=client,
            llm_model="gpt-5",
            partial_kg=True,
            use_detic=True,
            detic_score_thresh=0.15,
            max_controller_steps=max_controller_steps,
            max_action_budget=max_action_budget,
        )
        row = {
            "task": task,
            "scene_id": scene_id,
            "method": "EPoG-LLM",
            "completed": r.completed,
            "outer_steps": r.outer_steps,
            "rooms": r.rooms_visited,
            "distance_m": r.distance_m,
            "n_d_steps": r.n_d_steps,
            "n_u_steps": r.n_u_steps,
            "n_goals": r.n_goals,
            "elapsed_s": r.elapsed_s,
            "controller_steps": r.controller_steps,
            "llm_calls": r.llm_calls,
            "failed_steps": r.failed_steps,
            "error": r.error or "",
        }
        rows.append(row)
        with jsonl.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        jf = outdir / f"{task}_scene{scene_id}_EPoG-LLM.json"
        jf.write_text(json.dumps(row, ensure_ascii=False, indent=2))
        print(json.dumps(row, ensure_ascii=False), flush=True)

print("\n=== SUMMARY ===", flush=True)
succ = sum(1 for r in rows if r["completed"])
print(f"Success rate: {succ}/{len(rows)} = {succ/len(rows):.3f}", flush=True)
print(f"Results: {jsonl}", flush=True)
PY

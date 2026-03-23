#!/usr/bin/env bash
set -euo pipefail

# Run the current KG-ADAPT method on a fixed set of small-object scenes.
#
# Usage:
#   bash tools/run_small_object_scenes.sh
#   bash tools/run_small_object_scenes.sh temp/my_small_object_eval
#
# Requirements:
# - OPENAI_API_KEY must be exported in the shell
# - OPENAI_BASE_URL should be exported if you use a proxy gateway
# - DISPLAY should point to a valid X server for AI2-THOR (defaults to :0)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${1:-$ROOT_DIR/temp/small_object_eval_$(date +%Y%m%d_%H%M%S)}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is not set" >&2
  exit 1
fi

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://toapis.com/v1}"
export DISPLAY="${DISPLAY:-:0}"

mkdir -p "$OUTPUT_DIR"

SCENES=(
  "prepare_breakfast 69"
  "prepare_breakfast 134"
  "movie_and_snack_night 69"
  "movie_and_snack_night 134"
  "make_tea_and_relax 84"
)

RESULTS_JSONL="$OUTPUT_DIR/results.jsonl"
: > "$RESULTS_JSONL"

run_one() {
  local task="$1"
  local scene="$2"
  local slug="${task}_scene_${scene}"
  local log_path="$OUTPUT_DIR/${slug}.log"
  local json_path="$OUTPUT_DIR/${slug}.json"

  echo
  echo "=== RUN ${task} / scene ${scene} ==="
  echo "log:  ${log_path}"
  echo "json: ${json_path}"

  env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
    OPENAI_API_KEY="$OPENAI_API_KEY" \
    OPENAI_BASE_URL="$OPENAI_BASE_URL" \
    DISPLAY="$DISPLAY" \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=src:epog-main \
    "$ROOT_DIR/.venv/bin/python" - <<PY 2>&1 | tee "$log_path"
from openai import OpenAI
from experiments.run_epog_scenes import run_scene
import json
import os

task = ${task@Q}
scene = int(${scene@Q})
json_path = ${json_path@Q}

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
)

result = run_scene(
    task_dir=f"data/task/{task}",
    scene_id=scene,
    use_detic=True,
    detic_score_thresh=0.15,
    llm_client=client,
    llm_model="gpt-5",
)

row = {"task": task, **result}
with open(json_path, "w") as f:
    json.dump(row, f, indent=2, ensure_ascii=False)

print("RESULT_JSON")
print(json.dumps(row, indent=2, ensure_ascii=False))
PY

  "$ROOT_DIR/.venv/bin/python" - <<PY
import json
from pathlib import Path

json_path = Path(${json_path@Q})
jsonl_path = Path(${RESULTS_JSONL@Q})
row = json.loads(json_path.read_text())
with jsonl_path.open("a") as f:
    f.write(json.dumps(row, ensure_ascii=False) + "\\n")
PY
}

for item in "${SCENES[@]}"; do
  read -r task scene <<< "$item"
  run_one "$task" "$scene"
done

echo
echo "=== SUMMARY ==="
"$ROOT_DIR/.venv/bin/python" - <<PY
import json
from pathlib import Path

jsonl_path = Path(${RESULTS_JSONL@Q})
rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]

successes = sum(1 for row in rows if row.get("completed"))
for row in rows:
    print(
        f"{row['task']:<22} scene={row['scene_id']:<4} "
        f"completed={str(row['completed']):<5} "
        f"elapsed_s={row.get('elapsed_s')} "
        f"n_search_steps={row.get('n_search_steps')}"
    )

print()
print(f"Success rate: {successes}/{len(rows)} = {successes / max(1, len(rows)):.3f}")
print(f"Artifacts: {jsonl_path.parent}")
PY

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DETIC_DIR="${ROOT_DIR}/Detic"
POMDP_DIR="${ROOT_DIR}/POMDPPlanners"
PATCH_FILE="${ROOT_DIR}/third_party/patches/pomdpplanners-policy-import.patch"
DETIC_COMMIT="436cda2a2347df60a7c66daca0e8c59f93dc5e79"
POMDP_COMMIT="05bf1f9d82a2e888b17cac2976b7229889f89fbe"
DETIC_WEIGHT_URL="https://dl.fbaipublicfiles.com/detic/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth"
DETIC_WEIGHT_PATH="${DETIC_DIR}/models/detic_swinb.pth"
SENTENCE_MODEL_DIR="${ROOT_DIR}/models/all-MiniLM-L6-v2"

if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

log() {
  printf '[setup] %s\n' "$*"
}

clone_repo() {
  local url="$1"
  local dest="$2"
  local commit="$3"

  if [[ -d "${dest}/.git" ]]; then
    log "${dest##*/} already exists, skip clone"
    return 0
  fi

  if [[ -e "${dest}" ]]; then
    log "${dest} exists but is not a git repo; please inspect it manually"
    return 1
  fi

  log "cloning ${url} -> ${dest}"
  git clone "${url}" "${dest}"
  git -C "${dest}" checkout "${commit}"
}

apply_patch_if_needed() {
  local repo_dir="$1"
  local patch_file="$2"

  if git -C "${repo_dir}" apply --reverse --check "${patch_file}" >/dev/null 2>&1; then
    log "patch already applied in ${repo_dir##*/}"
    return 0
  fi

  if git -C "${repo_dir}" apply --check "${patch_file}" >/dev/null 2>&1; then
    log "applying patch to ${repo_dir##*/}"
    git -C "${repo_dir}" apply "${patch_file}"
    return 0
  fi

  log "patch cannot be applied cleanly in ${repo_dir##*/}; please inspect manually"
  return 1
}

download_file() {
  local url="$1"
  local output="$2"

  if [[ -f "${output}" ]]; then
    log "file already exists: ${output}"
    return 0
  fi

  mkdir -p "$(dirname "${output}")"
  if command -v curl >/dev/null 2>&1; then
    log "downloading ${output}"
    curl -L "${url}" -o "${output}"
  elif command -v wget >/dev/null 2>&1; then
    log "downloading ${output}"
    wget "${url}" -O "${output}"
  else
    log "curl/wget not found; cannot download ${url}"
    return 1
  fi
}

download_sentence_model() {
  if [[ -f "${SENTENCE_MODEL_DIR}/config.json" ]]; then
    log "sentence-transformer model already exists"
    return 0
  fi

  mkdir -p "$(dirname "${SENTENCE_MODEL_DIR}")"

  if "${PYTHON_BIN}" -c 'import sentence_transformers' >/dev/null 2>&1; then
    log "downloading sentence-transformer model with ${PYTHON_BIN}"
    "${PYTHON_BIN}" - <<PY
from sentence_transformers import SentenceTransformer
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").save(
    r"${SENTENCE_MODEL_DIR}"
)
PY
    return 0
  fi

  if command -v git-lfs >/dev/null 2>&1; then
    log "sentence_transformers not found; falling back to git-lfs clone"
    rm -rf "${SENTENCE_MODEL_DIR}.tmp"
    git clone https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 \
      "${SENTENCE_MODEL_DIR}.tmp"
    rm -rf "${SENTENCE_MODEL_DIR}"
    mv "${SENTENCE_MODEL_DIR}.tmp" "${SENTENCE_MODEL_DIR}"
    return 0
  fi

  log "cannot download all-MiniLM-L6-v2: need sentence_transformers or git-lfs"
  return 1
}

clone_repo "https://github.com/facebookresearch/Detic.git" "${DETIC_DIR}" "${DETIC_COMMIT}"
clone_repo "https://github.com/yaacovpariente/POMDPPlanners.git" "${POMDP_DIR}" "${POMDP_COMMIT}"
apply_patch_if_needed "${POMDP_DIR}" "${PATCH_FILE}"
download_file "${DETIC_WEIGHT_URL}" "${DETIC_WEIGHT_PATH}"
download_sentence_model

log "done"
log "Detic extra build dependencies are not installed by this script."

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_THREAD_LIMIT=2 OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export OPENDEAF_WHISPER_DIR="${OPENDEAF_WHISPER_DIR:-$HOME/models/whisper-large-v3-turbo-ct2}"
bind="${OPENDEAF_WORKER_BIND:-127.0.0.1}"
case "$bind" in
  127.0.0.1) ;;
  *) echo 'Use the loopback address 127.0.0.1.' >&2; exit 2 ;;
esac

server=(python3 -B -m uvicorn --host "$bind" --workers 1 --no-access-log --no-proxy-headers
        --no-server-header --log-level critical --limit-concurrency 8 --timeout-keep-alive 3)
ocr=("${server[@]}" --port 8736 ocr_vlm_worker:app)
asr=("${server[@]}" --port 8737 asr_worker:app)
case "${1:---dry-run}" in
  --dry-run)
    printf 'Dry run only. CPU workers, no model load or socket binding.\n'
    printf '%q ' "${ocr[@]}"; printf '\n'
    printf '%q ' "${asr[@]}"; printf '\n'
    printf 'OPENDEAF_VLM_ENDPOINT=http://%s:8736/v1/chat/completions\n' "$bind"
    printf 'OPENDEAF_ASR_ENDPOINT=http://%s:8737/v1/audio/transcriptions\n' "$bind"
    exit 0 ;;
  --run) ;;
  *) echo 'Usage: start_workers.sh [--dry-run|--run]' >&2; exit 2 ;;
esac

# Linux only. Reserve 8 GiB for existing workloads above a 6 GiB scope.
if [[ ! -r /proc/meminfo ]] || (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 3) )); then
  echo 'Live launch requires Linux and Bash 4.3+.' >&2; exit 1
fi
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if (( available < 14 * 1024 * 1024 )); then
  echo 'Insufficient headroom. Require 14 GiB MemAvailable before launch.' >&2; exit 1
fi
if (( $(awk '/^SwapTotal:/ {print $2}' /proc/meminfo) > 0 )); then
  group=$(awk -F: '$1 == 0 {print $3}' /proc/self/cgroup)
  if [[ -z "$group" || "$(cat "/sys/fs/cgroup$group/memory.swap.max" 2>/dev/null)" != 0 ]]; then
    echo 'Active swap. Use the no-swap cgroup command in README.md.' >&2; exit 1
  fi
fi
python3 -B - <<'PY'
import asr_worker, ocr_vlm_worker, uvicorn
for module in (asr_worker, ocr_vlm_worker):
    backend, ready = module.readiness()
    if not ready:
        raise SystemExit(f"Missing local prerequisites for {backend}. See README.md.")
PY

pids=()
cleanup() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"${ocr[@]}" & pids+=("$!")
"${asr[@]}" & pids+=("$!")
wait -n

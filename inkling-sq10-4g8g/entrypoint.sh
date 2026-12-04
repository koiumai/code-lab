#!/usr/bin/env bash
set -euo pipefail
cd /opt/inkling
case "${PROFILE:-balanced}" in
  balanced) default_vram=0.15; default_ram=4.1; default_offload=off ;;
  short) default_vram=0.5; default_ram=3.5; default_offload=on ;;
  conservative) default_vram=0; default_ram=4.2; default_offload=off ;;
  *) echo "Unknown PROFILE" >&2; exit 2 ;;
esac
model=${MODEL_PATH:-/models/Inkling-2-Mini-SQ-10.strata}
[[ -r "$model" ]] || { echo "Mount the SQ-10 model at $model" >&2; exit 2; }
if [[ ${VERIFY_MODEL:-0} == 1 ]]; then
  printf '%s  %s\n' ac4d452ad03e4930abd9d46f9c5eec22b2f75a1da45a1e49bd24ccd58b065934 "$model" | sha256sum -c -
fi
# 24,564 MiB RTX 4090 -> reserve 20,468 MiB, as measured.
# This is a planning reserve, NOT a hardware fence. A real 4 GiB GPU needs a retest.
gpu_total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
target=${VRAM_TARGET_MIB:-4096}
reserve=$((gpu_total > target ? gpu_total - target : 0))
reserve=${VRAM_RESERVE_MIB:-$reserve}
args=(--native "$model" --parallel 1 --kv "${KV:-fp8}"
 --max-context "${MAX_CONTEXT:-32768}" --kv-offload "${KV_OFFLOAD:-$default_offload}"
 --vram-experts-gb "${VRAM_EXPERTS_GIB:-$default_vram}" --ram-experts-gb "${RAM_EXPERTS_GIB:-$default_ram}"
 --vram-reserve-mib "$reserve" --cpu-threads "${CPU_THREADS:-12}" --chunk "${CHUNK:-128}")
case "${MODE:-bench}" in
 bench) exec python3 /opt/inkling/measure.py /opt/inkling/strata-inkling --bench "${args[@]}" --prompt-len "${PROMPT_LEN:-64}" --gen "${GEN:-128}" "$@" ;;
 serve) exec /opt/inkling/strata-inkling --serve "${args[@]}" --draft off "$@" ;;
 *) echo "MODE must be bench or serve" >&2; exit 2 ;;
esac

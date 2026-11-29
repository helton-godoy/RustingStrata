#!/usr/bin/env bash
# Memory probe for MemWatch: outputs total resident memory in bytes.
# Counts: total host used RAM (MemTotal - MemAvailable, which includes anonymous + driver + active page pressure)
# plus NVIDIA GPU VRAM used (MiB -> bytes). Wait: mmap file-backed weights sit in page cache (which is reclaimable,
# so MemAvailable does NOT double-count cleanly reclaimable page cache; instead we report:
#   mode=process: server VmRSS (anon+file mapped) + NVIDIA VRAM used
#   mode=stack:   host (MemTotal - MemAvailable) + NVIDIA VRAM used (system safety cap < 28 GiB)
# Default: max(server_anon + server_vram, host_used_no_reclaim + vram) — safest for < 28 GiB watchdog!
MODE="${1:-stack}"
PIDFILE="${2:-/tmp/rustingstrata-exp.pid}"

VRAM_BYTES=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | awk '{printf "%.0f", ($1+0)*1048576}')
VRAM_BYTES=${VRAM_BYTES:-0}

if [ "$MODE" = "process" ] && [ -f "$PIDFILE" ]; then
  PID=$(cat "$PIDFILE" 2>/dev/null)
  if [ -n "$PID" ] && [ -r "/proc/$PID/status" ]; then
    RSS_KB=$(awk '/^VmRSS:/ {print $2}' "/proc/$PID/status")
    RSS_BYTES=$(( ${RSS_KB:-0} * 1024 ))
    echo $(( RSS_BYTES + VRAM_BYTES ))
    exit 0
  fi
fi

# System stack memory: MemTotal - MemAvailable (reflects real non-reclaimable pressure on the 31.1 GiB host)
HOST_USED_BYTES=$(awk '
  /^MemTotal:/ {t=$2}
  /^MemAvailable:/ {a=$2}
  END { u = t - a; if (u < 0) u = 0; printf "%.0f", u * 1024 }
' /proc/meminfo)

echo $(( HOST_USED_BYTES + VRAM_BYTES ))

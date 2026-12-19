#!/usr/bin/env bash
set -euo pipefail

# Reversible Linux system optimization & diagnostic script for Qwen4-35B-A3B
# Hardware: Intel i5-11300H + GTX 1650 Mobile (4GB) + Intel Iris Xe + 32GB RAM + NVMe
#
# Modes:
#   --check       Read-only audit of all OS, CPU, memory, NVMe, and GPU knobs
#   --apply-user  Apply non-root user/process recommendations (prints tuned env vars)
#   --apply-root  Apply system-wide kernel/NVMe/GPU optimizations with backup for --revert
#   --revert      Restore previous root sysctl/NVMe values saved by --apply-root

BACKUP_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/qwen4_opt_backup"
NVME_DEV="${QWEN4_NVME_DEV:-nvme0n1}"

usage() {
    cat <<EOF
Usage: $0 [--check | --apply-user | --apply-root | --revert | --install-persistent | --uninstall-persistent]
EOF
}

check_sys() {
    echo "=== CPU & Scheduling ==="
    echo "Cores online: $(nproc) (physical cores on i5-11300H: 0,1,2,3; SMT siblings: 4,5,6,7)"
    for c in /sys/devices/system/cpu/cpu[0-3]; do
        [ -d "$c/cpufreq" ] || continue
        echo "  $(basename "$c"): gov=$(cat "$c/cpufreq/scaling_governor" 2>/dev/null || echo ?) cur=$(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null || echo ?) max=$(cat "$c/cpufreq/scaling_max_freq" 2>/dev/null || echo ?)"
    done
    if [ -r /sys/devices/system/cpu/vulnerabilities/gather_data_sampling ]; then
        echo "  GDS mitigation: $(cat /sys/devices/system/cpu/vulnerabilities/gather_data_sampling)"
    fi
    echo "  AVX-512 flags: $(grep -m1 flags /proc/cpuinfo | tr ' ' '\n' | grep -E '^avx512|^bmi2$' | sort | tr '\n' ' ')"

    echo "=== Memory & VM ==="
    echo "  memlock ulimit: $(ulimit -l)"
    echo "  vm.swappiness: $(cat /proc/sys/vm/swappiness 2>/dev/null || echo ?)"
    echo "  THP enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo ?)"
    echo "  THP defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null || echo ?)"
    echo "  kernel.io_uring_disabled: $(cat /proc/sys/kernel/io_uring_disabled 2>/dev/null || echo ?)"
    free -h

    echo "=== Swap & ZRAM ==="
    if command -v swapon >/dev/null 2>&1; then
        swapon --show 2>/dev/null || echo "  (none)"
    fi
    if command -v zramctl >/dev/null 2>&1; then
        zramctl 2>/dev/null || true
    fi
    local swap_used_mb
    swap_used_mb=$(awk '/^SwapTotal:/ {t=$2} /^SwapFree:/ {f=$2} END {printf "%d", (t-f)/1024}' /proc/meminfo 2>/dev/null || echo 0)
    if [ "$swap_used_mb" -gt 512 ] 2>/dev/null; then
        echo "  [WARN] Swap em uso=${swap_used_mb} MiB; com modelo ~31,7 GB evite pressao de RAM antes de subir o servidor."
    fi

    echo "=== NVMe ($NVME_DEV & Workspace) ==="
    if [ -d "/sys/block/$NVME_DEV/queue" ]; then
        echo "  scheduler: $(cat "/sys/block/$NVME_DEV/queue/scheduler" 2>/dev/null || echo ?)"
        echo "  nr_requests: $(cat "/sys/block/$NVME_DEV/queue/nr_requests" 2>/dev/null || echo ?)"
        echo "  read_ahead_kb: $(cat "/sys/block/$NVME_DEV/queue/read_ahead_kb" 2>/dev/null || echo ?)"
        echo "  iostats: $(cat "/sys/block/$NVME_DEV/queue/iostats" 2>/dev/null || echo ?)"
    else
        echo "  /sys/block/$NVME_DEV/queue not found"
    fi
    if [ -r /sys/module/nvme_core/parameters/default_ps_max_latency_us ]; then
        echo "  nvme_core.default_ps_max_latency_us: $(cat /sys/module/nvme_core/parameters/default_ps_max_latency_us)"
    fi
    df -h . | sed 's/^/  /'
    local avail_gb used_pct
    avail_gb=$(df -BG --output=avail . 2>/dev/null | awk 'NR==2 {gsub(/[^0-9]/,""); print $1}' || echo 0)
    used_pct=$(df --output=pcent . 2>/dev/null | awk 'NR==2 {gsub(/[^0-9]/,""); print $1}' || echo 0)
    if [ "${avail_gb:-0}" -lt 30 ] || [ "${used_pct:-0}" -gt 80 ]; then
        echo "  [WARN] Espaco livre no NVMe baixo (${avail_gb} GiB livres, ${used_pct}% usado); compile testes com CARGO_PROFILE_DEV_DEBUG=0 e limpe target/debug se preciso."
    fi

    echo "=== GPUs ==="
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,persistence_mode,power.limit,clocks.max.sm,clocks.max.memory,memory.used,memory.free,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv
        local vram_free_mb
        vram_free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null | head -n1 | tr -d ' ' || echo 4096)
        if [ "${vram_free_mb:-4096}" -lt 3500 ] 2>/dev/null; then
            echo "  [WARN] VRAM livre na GTX 1650=${vram_free_mb} MiB (<3500 MiB). Mantenha compositor/browser/IDE na Intel Iris Xe!"
            nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null || nvidia-smi 2>/dev/null || true
        fi
    fi
    if [ -r /sys/class/drm/card0/gt_cur_freq_mhz ]; then
        echo "  Intel Iris Xe gt_cur=$(cat /sys/class/drm/card0/gt_cur_freq_mhz) MHz max=$(cat /sys/class/drm/card0/gt_max_freq_mhz 2>/dev/null || echo ?) MHz boost=$(cat /sys/class/drm/card0/gt_boost_freq_mhz 2>/dev/null || echo ?) MHz"
    fi

    echo "=== Recommendations ==="
    local ra
    ra=$(cat "/sys/block/$NVME_DEV/queue/read_ahead_kb" 2>/dev/null || echo 0)
    if [ "$ra" -gt 16 ] 2>/dev/null; then
        echo "  [INFO] read_ahead_kb=$ra; for mmap random PLE reads, --apply-root sets 8 KB (not needed when O_DIRECT/io_uring is active)."
    fi
    echo "  [INFO] If NVMe APST causes wakeup spikes when idle >250ms, boot param nvme_core.default_ps_max_latency_us=0 (or engine STRATA_SSD_KEEPALIVE=100) avoids PS3/PS4 latency."
    echo "  [INFO] Debian/Deepin/Ubuntu persistent config:"
    echo "    /etc/security/limits.d/99-rustingstrata.conf -> '* soft memlock unlimited' e '* hard memlock unlimited'"
    echo "    /etc/sysctl.d/99-rustingstrata.conf          -> 'vm.swappiness = 1'"
}

apply_user() {
    echo "=== Applying Non-Root User Recommendations ==="
    ulimit -l unlimited 2>/dev/null || true
    cat <<'EOF'
# Source or export these in your inference shell (alinhado ao run-qwen4-optimized.sh):
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_PREFILL_PROTECT=1
export STRATA_PRELOAD=0
export STRATA_CPU_PREFETCH=0
export STRATA_COLD_KEEP=1
export STRATA_NO_PAGEOUT=1
export STRATA_DIRECT_ROWS=0
export STRATA_NO_UPDATE_CHECK=1
export STRATA_SSD_KEEPALIVE=100
export STRATA_CUDA_TRIM_STACK=1
# Opt-in apenas para --long-ctx (> 16384 tokens, KV F16 em RAM):
# export STRATA_KV_HOST=all
EOF
    echo "User memlock limit: $(ulimit -l)"
}

apply_root() {
    if [ "$(id -u)" -ne 0 ]; then
        echo "ERROR: --apply-root requires root privileges (run with sudo)." >&2
        exit 1
    fi
    mkdir -p "$BACKUP_DIR"
    if [ ! -f "$BACKUP_DIR/swappiness" ]; then
        echo "Saving current settings to $BACKUP_DIR..."
        cat /proc/sys/vm/swappiness > "$BACKUP_DIR/swappiness"
        [ -r /proc/sys/vm/page-cluster ] && cat /proc/sys/vm/page-cluster > "$BACKUP_DIR/page_cluster" || true
        cat /sys/kernel/mm/transparent_hugepage/enabled | sed -n 's/.*\[\(.*\)\].*/\1/p' > "$BACKUP_DIR/thp_enabled"
        cat "/sys/block/$NVME_DEV/queue/read_ahead_kb" > "$BACKUP_DIR/read_ahead_kb"
        cat "/sys/block/$NVME_DEV/queue/nr_requests" > "$BACKUP_DIR/nr_requests"
        [ -r "/sys/block/$NVME_DEV/queue/iostats" ] && cat "/sys/block/$NVME_DEV/queue/iostats" > "$BACKUP_DIR/nvme_iostats" || true
        if [ -d /sys/block/sda/queue ]; then
            [ -r /sys/block/sda/queue/read_ahead_kb ] && cat /sys/block/sda/queue/read_ahead_kb > "$BACKUP_DIR/sda_read_ahead_kb" || true
            [ -r /sys/block/sda/queue/iostats ] && cat /sys/block/sda/queue/iostats > "$BACKUP_DIR/sda_iostats" || true
        fi
        cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor > "$BACKUP_DIR/governor"
        [ -r /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost ] && cat /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost > "$BACKUP_DIR/hwp_dynamic_boost" || true
    fi

    local zram_active=0
    if grep -q '^/dev/zram' /proc/swaps 2>/dev/null; then
        zram_active=1
    elif command -v zramctl >/dev/null 2>&1; then
        modprobe zram >/dev/null 2>&1 || true
        local zdev=""
        zdev=$(zramctl --find --size 8G --algorithm zstd 2>/dev/null || zramctl --find --size 8G --algorithm lz4 2>/dev/null || true)
        if [ -z "$zdev" ] && [ -r /sys/class/zram-control/hot_add ]; then
            local zid
            zid=$(cat /sys/class/zram-control/hot_add 2>/dev/null || true)
            if [ -n "$zid" ] && [ -b "/dev/zram$zid" ]; then
                zdev="/dev/zram$zid"
                zramctl "$zdev" --size 8G --algorithm zstd >/dev/null 2>&1 || zramctl "$zdev" --size 8G --algorithm lz4 >/dev/null 2>&1 || zdev=""
            fi
        fi
        if [ -n "$zdev" ] && mkswap "$zdev" >/dev/null 2>&1 && swapon -p 100 "$zdev" >/dev/null 2>&1; then
            zram_active=1
            echo "$zdev" > "$BACKUP_DIR/zram_created"
        elif [ -n "$zdev" ]; then
            zramctl --reset "$zdev" >/dev/null 2>&1 || true
        fi
    fi

    if [ "$zram_active" -eq 1 ]; then
        sysctl -w vm.swappiness=10 >/dev/null
        [ -w /proc/sys/vm/page-cluster ] && sysctl -w vm.page-cluster=0 >/dev/null || true
    else
        sysctl -w vm.swappiness=1 >/dev/null
    fi
    echo madvise > /sys/kernel/mm/transparent_hugepage/enabled
    echo 8 > "/sys/block/$NVME_DEV/queue/read_ahead_kb"
    echo 1023 > "/sys/block/$NVME_DEV/queue/nr_requests"
    [ -w "/sys/block/$NVME_DEV/queue/iostats" ] && echo 0 > "/sys/block/$NVME_DEV/queue/iostats" || true
    if [ -w "/sys/block/$NVME_DEV/queue/scheduler" ]; then
        echo none > "/sys/block/$NVME_DEV/queue/scheduler" 2>/dev/null || true
    fi
    if [ -d /sys/block/sda/queue ]; then
        [ -w /sys/block/sda/queue/read_ahead_kb ] && echo 16 > /sys/block/sda/queue/read_ahead_kb || true
        [ -w /sys/block/sda/queue/iostats ] && echo 0 > /sys/block/sda/queue/iostats || true
    fi
    [ -w /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost ] && echo 1 > /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost || true
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
        [ -w "$g" ] && echo performance > "$g"
    done
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -pm 1 >/dev/null 2>&1 || true
    fi
    echo "Root optimizations applied (zram=$zram_active). Run '$0 --revert' to restore."
}

revert_root() {
    if [ "$(id -u)" -ne 0 ]; then
        echo "ERROR: --revert requires root privileges." >&2
        exit 1
    fi
    if [ ! -d "$BACKUP_DIR" ]; then
        echo "No backup found in $BACKUP_DIR" >&2
        exit 1
    fi
    if [ -f "$BACKUP_DIR/zram_created" ]; then
        local zdev
        zdev=$(cat "$BACKUP_DIR/zram_created")
        [ "$zdev" = "1" ] && zdev=/dev/zram0
        [ -b "$zdev" ] && swapoff "$zdev" >/dev/null 2>&1 || true
        [ -b "$zdev" ] && zramctl --reset "$zdev" >/dev/null 2>&1 || true
        rm -f "$BACKUP_DIR/zram_created"
    fi
    [ -r "$BACKUP_DIR/swappiness" ] && sysctl -w "vm.swappiness=$(cat "$BACKUP_DIR/swappiness")" >/dev/null
    [ -r "$BACKUP_DIR/page_cluster" ] && [ -w /proc/sys/vm/page-cluster ] && sysctl -w "vm.page-cluster=$(cat "$BACKUP_DIR/page_cluster")" >/dev/null || true
    [ -r "$BACKUP_DIR/thp_enabled" ] && echo "$(cat "$BACKUP_DIR/thp_enabled")" > /sys/kernel/mm/transparent_hugepage/enabled
    [ -r "$BACKUP_DIR/read_ahead_kb" ] && echo "$(cat "$BACKUP_DIR/read_ahead_kb")" > "/sys/block/$NVME_DEV/queue/read_ahead_kb"
    [ -r "$BACKUP_DIR/nr_requests" ] && echo "$(cat "$BACKUP_DIR/nr_requests")" > "/sys/block/$NVME_DEV/queue/nr_requests"
    [ -r "$BACKUP_DIR/nvme_iostats" ] && [ -w "/sys/block/$NVME_DEV/queue/iostats" ] && echo "$(cat "$BACKUP_DIR/nvme_iostats")" > "/sys/block/$NVME_DEV/queue/iostats" || true
    [ -r "$BACKUP_DIR/sda_read_ahead_kb" ] && [ -w /sys/block/sda/queue/read_ahead_kb ] && echo "$(cat "$BACKUP_DIR/sda_read_ahead_kb")" > /sys/block/sda/queue/read_ahead_kb || true
    [ -r "$BACKUP_DIR/sda_iostats" ] && [ -w /sys/block/sda/queue/iostats ] && echo "$(cat "$BACKUP_DIR/sda_iostats")" > /sys/block/sda/queue/iostats || true
    [ -r "$BACKUP_DIR/hwp_dynamic_boost" ] && [ -w /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost ] && echo "$(cat "$BACKUP_DIR/hwp_dynamic_boost")" > /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost || true
    if [ -r "$BACKUP_DIR/governor" ]; then
        local gov
        gov=$(cat "$BACKUP_DIR/governor")
        for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
            [ -w "$g" ] && echo "$gov" > "$g"
        done
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -pm 0 >/dev/null 2>&1 || true
    fi
    echo "Reverted settings from $BACKUP_DIR."
}

install_persistent() {
    if [ "$(id -u)" -ne 0 ]; then
        echo "ERROR: --install-persistent requires root privileges." >&2
        exit 1
    fi
    local self_path
    self_path="$(readlink -f "$0")"
    cat >/etc/sysctl.d/99-rustingstrata-qwen4.conf <<'EOF'
vm.swappiness = 10
vm.page-cluster = 0
EOF
    cat >/etc/udev/rules.d/60-qwen4-nvme.rules <<EOF
ACTION=="add|change", KERNEL=="$NVME_DEV", ATTR{queue/read_ahead_kb}="8", ATTR{queue/scheduler}="none", ATTR{queue/nr_requests}="1023", ATTR{queue/iostats}="0"
ACTION=="add|change", KERNEL=="sda", ATTR{queue/read_ahead_kb}="16", ATTR{queue/iostats}="0"
EOF
    cat >/etc/systemd/system/qwen4-infer-tune.service <<EOF
[Unit]
Description=Qwen4 35B-A3B Inference Host Tuning (ZRAM, NVMe, CPU, GTX 1650)
After=local-fs.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=$self_path --apply-root
ExecStop=$self_path --revert

[Install]
WantedBy=multi-user.target
EOF
    sysctl --system >/dev/null 2>&1 || true
    udevadm control --reload-rules >/dev/null 2>&1 || true
    systemctl daemon-reload >/dev/null 2>&1 && systemctl enable --now qwen4-infer-tune.service >/dev/null 2>&1 || true
    echo "Installed persistent sysctl, udev rules, and systemd unit qwen4-infer-tune.service."
}

uninstall_persistent() {
    if [ "$(id -u)" -ne 0 ]; then
        echo "ERROR: --uninstall-persistent requires root privileges." >&2
        exit 1
    fi
    systemctl disable --now qwen4-infer-tune.service >/dev/null 2>&1 || true
    rm -f /etc/systemd/system/qwen4-infer-tune.service /etc/sysctl.d/99-rustingstrata-qwen4.conf /etc/udev/rules.d/60-qwen4-nvme.rules
    systemctl daemon-reload >/dev/null 2>&1 || true
    udevadm control --reload-rules >/dev/null 2>&1 || true
    sysctl --system >/dev/null 2>&1 || true
    echo "Removed persistent tuning files and systemd service."
}

case "${1:---check}" in
    --check) check_sys ;;
    --apply-user) apply_user ;;
    --apply-root) apply_root ;;
    --revert) revert_root ;;
    --install-persistent) install_persistent ;;
    --uninstall-persistent) uninstall_persistent ;;
    -h|--help) usage ;;
    *) usage; exit 1 ;;
esac

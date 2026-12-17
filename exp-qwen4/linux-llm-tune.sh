#!/usr/bin/env bash
# Tuning reversível do kernel Linux (Deepin 25 / OSTree) para inferência local de LLM com RustingStrata.
# Uso:
#   ./linux-llm-tune.sh apply    # faz backup (1ª vez), aplica tuning persistente + runtime
#   ./linux-llm-tune.sh restore  # reverte todos os ajustes para o backup original
#   ./linux-llm-tune.sh status   # mostra estado atual de kernel, CPU, I/O, GPU e serviços

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_FILE="$SCRIPT_DIR/linux-state-backup.env"
SYSCTL_FILE="/etc/sysctl.d/99-rustingstrata-llm.conf"
UDEV_FILE="/etc/udev/rules.d/60-rustingstrata-io.rules"
LIMITS_FILE="/etc/security/limits.d/99-rustingstrata-llm.conf"
TARGET_USER="${SUDO_USER:-$USER}"

# Serviços não-críticos de maior ruído de I/O/CPU/RAM no Deepin 25 (preserva rede, áudio, desktop, bluetooth e CUPS)
USER_SERVICES=(
    "deepin-anything-index.service"
    "deepin-ai-daemon.service"
)
SYS_SERVICES=(
    "deepin-anything-daemon.service"
    "ModemManager.service"
)

read_val() {
    if [[ -r "$1" ]]; then
        cat "$1" 2>/dev/null || true
    fi
}

read_sched() {
    local f="/sys/block/$1/queue/scheduler"
    if [[ -r "$f" ]]; then
        sed -n 's/.*\[\([^]]*\)\].*/\1/p' "$f"
    fi
}

save_backup_once() {
    if [[ -f "$BACKUP_FILE" ]]; then
        echo "[backup] Backup original já preservado em $BACKUP_FILE"
        return
    fi
    {
        echo "# Snapshot original salvo em $(date -Iseconds)"
        echo "ORIG_SWAPPINESS=$(sysctl -n vm.swappiness)"
        echo "ORIG_VFS_CACHE_PRESSURE=$(sysctl -n vm.vfs_cache_pressure)"
        echo "ORIG_DIRTY_RATIO=$(sysctl -n vm.dirty_ratio)"
        echo "ORIG_DIRTY_BG_RATIO=$(sysctl -n vm.dirty_background_ratio)"
        echo "ORIG_PAGE_CLUSTER=$(sysctl -n vm.page-cluster)"
        echo "ORIG_COMPACTION=$(sysctl -n vm.compaction_proactiveness)"
        echo "ORIG_WATERMARK_BOOST=$(sysctl -n vm.watermark_boost_factor 2>/dev/null || echo 15000)"
        echo "ORIG_AUTOGROUP=$(sysctl -n kernel.sched_autogroup_enabled)"
        echo "ORIG_HWP_BOOST=$(read_val /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost)"
        echo "ORIG_SDA_SCHED=$(read_sched sda)"
        echo "ORIG_SDA_NR=$(read_val /sys/block/sda/queue/nr_requests)"
        echo "ORIG_SDA_RA=$(read_val /sys/block/sda/queue/read_ahead_kb)"
        echo "ORIG_SDA_RQAFF=$(read_val /sys/block/sda/queue/rq_affinity)"
        echo "ORIG_SDA_ADDRAND=$(read_val /sys/block/sda/queue/add_random)"
        echo "ORIG_NVME_RQAFF=$(read_val /sys/block/nvme0n1/queue/rq_affinity)"
        echo "ORIG_NVME_ADDRAND=$(read_val /sys/block/nvme0n1/queue/add_random)"
        local pm
        pm="$(nvidia-smi -q | awk -F: '/Persistence Mode/ {gsub(/ /,"",$2); print $2; exit}')"
        echo "ORIG_NV_PM=${pm:-Disabled}"
        local active_user=()
        for s in "${USER_SERVICES[@]}"; do
            if systemctl --user is-active --quiet "$s" 2>/dev/null; then
                active_user+=("$s")
            fi
        done
        echo "ORIG_USER_SERVICES=\"${active_user[*]}\""
        local active_sys=()
        for s in "${SYS_SERVICES[@]}"; do
            if systemctl is-active --quiet "$s" 2>/dev/null; then
                active_sys+=("$s")
            fi
        done
        echo "ORIG_SYS_SERVICES=\"${active_sys[*]}\""
    } > "$BACKUP_FILE"
    echo "[backup] Snapshot original salvo em $BACKUP_FILE"
}

cmd_apply() {
    save_backup_once

    echo "[1/5] Aplicando parâmetros de kernel VM e scheduler ($SYSCTL_FILE)..."
    sudo tee "$SYSCTL_FILE" >/dev/null <<'EOF'
# Tuning reversível de kernel Linux para inferência local de LLM (RustingStrata / Qwen 4 35B A3B)
# Protege o page cache do Shard 1 (19,1 GiB) e páginas quentes do PLE contra swap e reclaim agressivo
vm.swappiness = 1
vm.vfs_cache_pressure = 50
vm.compaction_proactiveness = 0
vm.watermark_boost_factor = 0
vm.page-cluster = 0
vm.dirty_background_ratio = 5
vm.dirty_ratio = 20

# Remove divisão igualitária artificial por grupo de TTY para permitir prioridade real ao RustingStrata
kernel.sched_autogroup_enabled = 0
EOF
    sudo sysctl -p "$SYSCTL_FILE" >/dev/null
    sudo tee "$LIMITS_FILE" >/dev/null <<EOF
# Permite ao usuário $TARGET_USER elevar prioridade (nice -15) e travar memória sem rodar o motor como root
$TARGET_USER - nice -15
$TARGET_USER - memlock unlimited
EOF

    echo "[2/5] Ativando Intel HWP dynamic boost no i5-11300H..."
    if [[ -w /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost ]] || [[ -e /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost ]]; then
        echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost >/dev/null
    fi
    for epb in /sys/devices/system/cpu/cpu*/power/energy_perf_bias; do
        if [[ -e "$epb" ]]; then
            echo 0 | sudo tee "$epb" >/dev/null 2>&1 || true
        fi
    done

    echo "[3/5] Otimizando fila de I/O dos SSDs (sda: bfq -> mq-deadline, nr_requests=256)..."
    sudo tee "$UDEV_FILE" >/dev/null <<'EOF'
# Otimização de I/O para SSDs (SATA e NVMe) voltada a leitura de pesos LLM
ACTION=="add|change", KERNEL=="sd[a-z]", ATTR{queue/rotational}=="0", ATTR{queue/scheduler}="mq-deadline", ATTR{queue/nr_requests}="256", ATTR{queue/read_ahead_kb}="1024", ATTR{queue/rq_affinity}="2", ATTR{queue/add_random}="0"
ACTION=="add|change", KERNEL=="nvme[0-9]n[0-9]", ATTR{queue/rq_affinity}="2", ATTR{queue/add_random}="0"
EOF
    if [[ -e /sys/block/sda/queue/scheduler ]]; then
        echo mq-deadline | sudo tee /sys/block/sda/queue/scheduler >/dev/null
        echo 256 | sudo tee /sys/block/sda/queue/nr_requests >/dev/null
        echo 1024 | sudo tee /sys/block/sda/queue/read_ahead_kb >/dev/null
        echo 2 | sudo tee /sys/block/sda/queue/rq_affinity >/dev/null
        echo 0 | sudo tee /sys/block/sda/queue/add_random >/dev/null
    fi
    if [[ -e /sys/block/nvme0n1/queue/rq_affinity ]]; then
        echo 2 | sudo tee /sys/block/nvme0n1/queue/rq_affinity >/dev/null
        echo 0 | sudo tee /sys/block/nvme0n1/queue/add_random >/dev/null
    fi

    echo "[4/5] Ativando NVIDIA Persistence Mode na GTX 1650 (mantendo limite térmico padrão de 50 W)..."
    sudo nvidia-smi -i 0 -pm 1 >/dev/null

    echo "[5/5] Pausando serviços de segundo plano não-críticos (reversível via 'restore')..."
    for s in "${USER_SERVICES[@]}"; do
        if systemctl --user is-active --quiet "$s" 2>/dev/null; then
            systemctl --user stop "$s" && echo "  - parado (user): $s"
        fi
    done
    for s in "${SYS_SERVICES[@]}"; do
        if systemctl is-active --quiet "$s" 2>/dev/null; then
            sudo systemctl stop "$s" && echo "  - parado (sys):  $s"
        fi
    done

    echo "[ok] Tuning aplicado com sucesso."
    cmd_status
}

cmd_restore() {
    if [[ ! -f "$BACKUP_FILE" ]]; then
        echo "Erro: backup $BACKUP_FILE não encontrado." >&2
        exit 1
    fi
    # shellcheck disable=SC1090
    source "$BACKUP_FILE"

    echo "[1/5] Removendo arquivos persistentes e restaurando sysctl..."
    sudo rm -f "$SYSCTL_FILE" "$UDEV_FILE" "$LIMITS_FILE"
    sudo sysctl -w \
        "vm.swappiness=${ORIG_SWAPPINESS:-60}" \
        "vm.vfs_cache_pressure=${ORIG_VFS_CACHE_PRESSURE:-100}" \
        "vm.dirty_ratio=${ORIG_DIRTY_RATIO:-40}" \
        "vm.dirty_background_ratio=${ORIG_DIRTY_BG_RATIO:-10}" \
        "vm.page-cluster=${ORIG_PAGE_CLUSTER:-3}" \
        "vm.compaction_proactiveness=${ORIG_COMPACTION:-20}" \
        "vm.watermark_boost_factor=${ORIG_WATERMARK_BOOST:-15000}" \
        "kernel.sched_autogroup_enabled=${ORIG_AUTOGROUP:-1}" >/dev/null

    echo "[2/5] Restaurando HWP dynamic boost..."
    if [[ -e /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost ]]; then
        echo "${ORIG_HWP_BOOST:-0}" | sudo tee /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost >/dev/null
    fi

    echo "[3/5] Restaurando escalonador de I/O dos SSDs..."
    if [[ -e /sys/block/sda/queue/scheduler ]]; then
        echo "${ORIG_SDA_SCHED:-bfq}" | sudo tee /sys/block/sda/queue/scheduler >/dev/null
        echo "${ORIG_SDA_NR:-64}" | sudo tee /sys/block/sda/queue/nr_requests >/dev/null
        echo "${ORIG_SDA_RA:-128}" | sudo tee /sys/block/sda/queue/read_ahead_kb >/dev/null
        echo "${ORIG_SDA_RQAFF:-1}" | sudo tee /sys/block/sda/queue/rq_affinity >/dev/null
        echo "${ORIG_SDA_ADDRAND:-0}" | sudo tee /sys/block/sda/queue/add_random >/dev/null
    fi
    if [[ -e /sys/block/nvme0n1/queue/rq_affinity ]]; then
        echo "${ORIG_NVME_RQAFF:-1}" | sudo tee /sys/block/nvme0n1/queue/rq_affinity >/dev/null
        echo "${ORIG_NVME_ADDRAND:-0}" | sudo tee /sys/block/nvme0n1/queue/add_random >/dev/null
    fi

    echo "[4/5] Restaurando NVIDIA Persistence Mode..."
    if [[ "${ORIG_NV_PM:-Disabled}" == "Disabled" ]]; then
        sudo nvidia-smi -i 0 -pm 0 >/dev/null
    fi

    echo "[5/5] Reiniciando serviços que estavam ativos no snapshot original..."
    for s in ${ORIG_SYS_SERVICES:-}; do
        sudo systemctl start "$s" && echo "  - restaurado (sys):  $s"
    done
    for s in ${ORIG_USER_SERVICES:-}; do
        systemctl --user start "$s" && echo "  - restaurado (user): $s"
    done

    echo "[ok] Estado original restaurado."
    cmd_status
}

cmd_status() {
    echo "=== STATUS LINUX TUNING ==="
    sysctl vm.swappiness vm.vfs_cache_pressure vm.compaction_proactiveness vm.watermark_boost_factor vm.page-cluster vm.dirty_background_ratio vm.dirty_ratio kernel.sched_autogroup_enabled 2>/dev/null
    echo "intel_pstate.hwp_dynamic_boost = $(read_val /sys/devices/system/cpu/intel_pstate/hwp_dynamic_boost)"
    echo "cpu0.governor / epp = $(read_val /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) / $(read_val /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)"
    echo "sda: sched=$(read_sched sda) nr=$(read_val /sys/block/sda/queue/nr_requests) ra=$(read_val /sys/block/sda/queue/read_ahead_kb)K rq_aff=$(read_val /sys/block/sda/queue/rq_affinity)"
    echo "nvme0n1: sched=$(read_sched nvme0n1) rq_aff=$(read_val /sys/block/nvme0n1/queue/rq_affinity)"
    echo "nvidia: $(nvidia-smi -q | awk -F: '/Persistence Mode/ {gsub(/^ +/,"",$2); print "Persistence=" $2; exit}') | $(nvidia-smi --query-gpu=memory.used,power.limit,clocks.sm,temperature.gpu --format=csv,noheader)"
    for s in "${USER_SERVICES[@]}"; do
        echo "user/$s = $(systemctl --user is-active "$s" 2>/dev/null || true)"
    done
    for s in "${SYS_SERVICES[@]}"; do
        echo "sys/$s = $(systemctl is-active "$s" 2>/dev/null || true)"
    done
}

case "${1:-status}" in
    apply)   cmd_apply ;;
    restore) cmd_restore ;;
    status)  cmd_status ;;
    *)
        echo "Uso: $0 {apply|restore|status}" >&2
        exit 2
        ;;
esac

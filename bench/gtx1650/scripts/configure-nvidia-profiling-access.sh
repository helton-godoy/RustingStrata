#!/usr/bin/env bash
# Configure NVIDIA GPU performance-counter access on Debian/Deepin Linux.
# Enabling access permits all local users to read GPU performance counters.
set -Eeuo pipefail

CONF=/etc/modprobe.d/rustingstrata-nvidia-profiling.conf
CONTENT=$'# Managed by RustingStrata profiling access script\noptions nvidia NVreg_RestrictProfilingToAdminUsers=0'
ACTION=${1:-status}

usage() {
  cat <<'USAGE'
Uso
  configure-nvidia-profiling-access.sh status
  configure-nvidia-profiling-access.sh test
  sudo configure-nvidia-profiling-access.sh enable
  sudo configure-nvidia-profiling-access.sh disable

enable libera contadores NVIDIA para todos os usuários locais após reiniciar.
disable remove apenas a configuração criada por este script.
test executa uma sonda CUDA mínima com Nsight Compute, sem sudo.
O script nunca reinicia o computador ou descarrega o driver.
USAGE
}

status() {
  echo 'Estado do driver NVIDIA'
  if [[ -r /proc/driver/nvidia/params ]]; then
    grep -E '^(RmProfilingAdminOnly|RestrictProfilingToAdminUsers):' /proc/driver/nvidia/params || true
  else
    echo 'Parâmetros do driver indisponíveis.'
  fi
  echo 'Configuração deste script'
  if [[ -f "$CONF" ]]; then
    cat "$CONF"
  else
    echo 'Ausente.'
  fi
  echo 'Opções de profiling configuradas para o módulo'
  if command -v modprobe >/dev/null; then
    modprobe --showconfig | awk '$1=="options" && $2=="nvidia" && /RestrictProfilingToAdminUsers/ {print}' || true
  fi
}

require_root() {
  if (( EUID != 0 )); then
    echo 'Execute esta ação com sudo.' >&2
    exit 1
  fi
  export PATH=/usr/sbin:/usr/bin:/sbin:/bin
}

owned_config() {
  [[ -f "$CONF" && ! -L "$CONF" ]] && printf '%s\n' "$CONTENT" | cmp -s - "$CONF"
}

check_initramfs() {
  KERNEL=$(uname -r)
  if ! command -v update-initramfs >/dev/null; then
    echo 'update-initramfs indisponível. Nenhuma alteração feita.' >&2
    exit 1
  fi
  if [[ ! -f "/boot/initrd.img-$KERNEL" ]]; then
    echo "Imagem /boot/initrd.img-$KERNEL não encontrada. Verifique o método de boot antes de alterar." >&2
    exit 1
  fi
}

refresh_initramfs() {
  update-initramfs -u -k "$KERNEL"
}

case "$ACTION" in
  status) status ;;
  enable)
    require_root
    if [[ -e "$CONF" || -L "$CONF" ]]; then
      if owned_config; then
        echo 'Configuração já existente. Verifique o estado e reinicie se necessário.'
        status
        exit 0
      fi
      echo "Arquivo existente não gerenciado pelo script. Nada alterado em $CONF." >&2
      exit 1
    fi
    if modprobe --showconfig | awk '$1=="options" && $2=="nvidia" && /RestrictProfilingToAdminUsers/ {found=1} END {exit !found}'; then
      echo 'Já existe uma opção de profiling para NVIDIA. Revise-a antes de adicionar outra.' >&2
      status
      exit 1
    fi
    check_initramfs
    tmp=$(mktemp /etc/modprobe.d/.rustingstrata-profiling.XXXXXX)
    trap 'rm -f -- "$tmp"' EXIT
    printf '%s\n' "$CONTENT" > "$tmp"
    chmod 644 "$tmp"
    mv -T -- "$tmp" "$CONF"
    if ! refresh_initramfs; then
      echo 'Falha ao atualizar initramfs. Removendo a configuração criada.' >&2
      rm -f -- "$CONF"
      refresh_initramfs || echo 'A reconstrução de recuperação também falhou. Verifique o initramfs antes de reiniciar.' >&2
      exit 1
    fi
    echo 'Acesso configurado. Reinicie manualmente e execute status e test.'
    ;;
  disable)
    require_root
    if [[ ! -e "$CONF" && ! -L "$CONF" ]]; then
      echo 'Nenhuma configuração deste script para remover.'
      exit 0
    fi
    if ! owned_config; then
      echo "O arquivo $CONF foi alterado ou não pertence ao script. Nada removido." >&2
      exit 1
    fi
    check_initramfs
    rm -- "$CONF"
    if ! refresh_initramfs; then
      printf '%s\n' "$CONTENT" > "$CONF"
      chmod 644 "$CONF"
      echo 'Falha ao atualizar initramfs. Configuração restaurada. Verifique o initramfs antes de reiniciar.' >&2
      exit 1
    fi
    echo 'Configuração removida. Reinicie manualmente para aplicar a reversão.'
    ;;
  test)
    if (( EUID == 0 )); then
      echo 'Execute test como usuário comum para verificar o acesso real.' >&2
      exit 1
    fi
    ncu=$(command -v ncu || true)
    if [[ -z "$ncu" ]]; then
      ncu=$(compgen -G '/opt/nvidia/nsight-compute/*/ncu' | sort -V | tail -1 || true)
    fi
    nvcc=$(command -v nvcc || true)
    [[ -n "$nvcc" ]] || nvcc=/usr/local/cuda/bin/nvcc
    if [[ ! -x "$ncu" || ! -x "$nvcc" ]]; then
      echo 'Nsight Compute (ncu) e CUDA Toolkit (nvcc) são necessários para a sonda.' >&2
      exit 1
    fi
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    cat > "$tmp/probe.cu" <<'CUDA'
#include <cuda_runtime.h>
__global__ void probe(int *p) { if (threadIdx.x == 0) *p = 42; }
int main() {
  int *p = nullptr;
  if (cudaMalloc(&p, sizeof(int)) != cudaSuccess) return 2;
  probe<<<1, 32>>>(p);
  cudaError_t result = cudaDeviceSynchronize();
  cudaFree(p);
  return result == cudaSuccess ? 0 : 3;
}
CUDA
    "$nvcc" -arch=sm_75 -o "$tmp/probe" "$tmp/probe.cu"
    "$ncu" --set basic --launch-count 1 "$tmp/probe"
    echo 'Contadores acessíveis ao usuário atual.'
    ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac

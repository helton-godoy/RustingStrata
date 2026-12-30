# Perfil de hardware do Swift Qwen 4

## Resultado

Os contadores NVIDIA funcionaram após a reinicialização. Foram capturados dois kernels reais do servidor, com relatórios nativos preservados no estado local privado. A configuração de produção foi restaurada após os ensaios. Nenhuma mudança de quantização, contexto ou driver foi aplicada.

## Kernels CUDA

| Métrica | `gemvn_q5_0` | `gemmi_q5_k` |
| --- | ---: | ---: |
| Duração na captura | 31,10 µs | 4,60 ms |
| Throughput de computação | 36,80% | 44,85% |
| Throughput DRAM | 35,36% | 9,56% |
| Ciclos sem warp elegível | 67,37% | 67,95% |
| Ocupação atingida | 66,60% | 49,52% |
| Registradores por thread | 64 | 128 |
| Ondas por SM | 1,14 | 18,29 |

A captura de cada kernel cobre um lançamento, com 17 passagens de replay. Os relógios e caches não foram fixados. As durações do perfilador não substituem os tempos da aplicação.

O primeiro kernel apresentou espera por dependências de memória e uma grade pequena. O segundo apresentou 720.896 bytes de solicitações de spill local e cerca de 62% de setores globais excessivos na análise do Nsight. Isso orienta a investigação do acesso aos pesos quantizados e da pressão de registradores em `gemmi_q`, em `src/cuda/kernels.cu`. Os percentuais não são ganhos esperados de ponta a ponta.

## Experimentos sem perfilador

| Configuração | Prefill mediano, tokens/s | Decode mediano, tokens/s |
| --- | ---: | ---: |
| Controle antes do bloco 128 | 186,07 | 36,83 |
| Bloco denso 128 | 204,89 | 39,15 |
| Controle seguinte | 199,38 | 37,97 |
| Bloco denso 128 repetido | 220,01 | 40,09 |
| Controle final | 206,26 | 39,59 |

Cada linha usa dois prompts de prefill e seis de decode de 96 tokens. Os controles variaram com o estado do sistema. O ganho de decode na repetição foi de aproximadamente 1,3% sobre o controle seguinte. Não há evidência suficiente para promover o ajuste.

| Espera CUDA experimental | Prefill mediano, tokens/s | Decode mediano, tokens/s |
| --- | ---: | ---: |
| Controle experimental antes | 202,40 | 38,48 |
| Uma rodada de espera ativa | 204,82 | 39,71 |
| Oito rodadas de espera ativa | 198,77 | 39,44 |
| Controle experimental depois | 207,13 | 40,57 |

Cada rodada contém 256 instruções de espera ativa antes de nova consulta. Após o limite, o experimento bloqueia no evento CUDA. Os controles usam o mesmo binário experimental com o recurso desligado. O último controle superou as variantes em decode. Não foi aplicado o patch experimental à produção. Os testes de código de 96 tokens não constituem qualificação completa de programação.

## Hardware e firmware

- CPU i5-11300H, quatro núcleos físicos e oito threads, AVX2, AVX-512 e AVX-512 VNNI disponíveis. `intel_pstate` em modo performance, turbo habilitado e perfil ACPI performance.
- GTX 1650 com driver 595.91.07 e VBIOS 90.17.7C.00.09. Durante uma geração, o link negociou PCIe 3.0 x4. A velocidade caiu para geração 1 em repouso. A capacidade anunciada de x16 pelo dispositivo não garante x16 neste notebook.
- A Intel Iris Xe usa i915 e Mesa 24.3.0. A GPU aparece no Vulkan. O backend CUDA do servidor usa a NVIDIA. Usar a Intel para inferência exigiria teste separado de desempenho e consumo de RAM.
- Os pacotes `intel-microcode`, `linux-firmware`, `nvidia-driver-595-open` e `nvidia-firmware-595-595.91.07` estão instalados nas versões candidatas dos repositórios Deepin. Os arquivos InRelease remotos de beige e driver-25 coincidiram com os índices locais consultados. Há firmware TGL GuC, HuC e DMC em disco. O carregamento efetivo de GuC/HuC não foi confirmado nos logs privilegiados.
- A BIOS H4CN37WW V2.06 coincide com a versão listada pela [Lenovo para o tipo 82K1](https://pcsupport.lenovo.com/tr/tr/products/laptops-and-netbooks/gaming-series/ideapad-gaming-3-15ihu6/82k1/downloads/ds549711-bios-update-for-windows-10-64-bit-ideapad-gaming-3-15ihu6).
- O NVMe informa firmware 2.1C0628. Não foi possível confirmar uma versão mais recente para esse SSD específico. `fwupd` e `nvme-cli` não estão instalados. São ferramentas opcionais de inventário e manutenção. Nenhuma atualização de firmware foi instalada.

## Acesso a outros contadores

O usuário comum conseguiu contar ciclos e instruções da CPU em espaço de usuário. Durante uma geração de 160 tokens, a razão agregada foi aproximadamente 0,96 instrução por ciclo. A coleta não mede uma instrução individual nem prova sozinha o gargalo.

O kernel negou acesso aos contadores globais i915, controlador de memória e energia de pacote. A configuração atual de `perf_event_paranoid` é 2. O acesso liberado à NVIDIA não concede essas permissões. A coleta com privilégios temporários ainda precisa ser validada neste sistema.

O [coletor](../../tools/profile_hardware_pmu.py) não altera configurações. Para uma coleta do servidor enquanto uma tarefa está em execução, execute no terminal

```bash
cd /home/helton/git/inference_engine/RustingStrata
sudo python3 tools/profile_hardware_pmu.py \
  --pid "$(systemctl --user show rustingstrata-swift.service -p MainPID --value)" \
  --seconds 20 --system --include-kernel
```

As métricas de CPU pertencem às threads existentes no início da coleta. Os contadores de i915, memória e energia são globais e podem incluir atividade de outros programas. O campo `min_running_ratio` indica a fração de tempo em que o contador foi escalonado. Valores baixos reduzem a confiabilidade da estimativa. É possível omitir `--system` e `--include-kernel` para uma coleta sem sudo em espaço de usuário.

## Próximas prioridades

1. Medir memória e CPU com a coleta privilegiada durante uma tarefa representativa. Correlacionar tráfego do controlador de memória com os especialistas na CPU e transferências CUDA.
2. Examinar os acessos aos pesos e spills em `gemmi_q`. Testar uma variante por vez, com comparação de prefill e decode sem perfilador e qualificação de código.
3. Medir espera entre CPU e `moe_combine` sem replay de kernel que possa interferir no protocolo de comunicação com a CPU.
4. Preservar quatro threads, KV q8, 49.152 tokens e a configuração atual até que uma variante passe nas verificações de velocidade, qualidade e estabilidade.

Os relatórios nativos do Nsight e as métricas de cada ensaio foram preservados na pasta privada de estado local `2026-12-20-ncu`. Não foram alterados drivers, firmware ou permissões adicionais do kernel.

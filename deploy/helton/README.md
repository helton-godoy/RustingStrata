# Implantação local no computador Helton

O executável de serviço vem de `~/.local/lib/rustingstrata/1.8.6-helton.1/rustingstrata`. A pasta do Git é a raiz de fonte e configuração. O diretório irmão `modelos` contém links para os pesos existentes no SATA e NVMe, com os nomes originais dos shards.

O drop-in `rustingstrata-swift.service.d/99-helton.conf` prepara o serviço de usuário existente para manter o mesmo alias Swift, a porta 8080, o perfil atualmente em uso e o armazenamento da fila. A unidade só deve ser recarregada na janela autorizada, com o SATA montado e a fila ociosa. Guarde a unidade e seus drop-ins anteriores para reversão.

| Preset | Uso |
|---|---|
| `swift-atual` | Swift IQ4_XS, contexto 49.152, KV q8 no host, MTP 1/suffix, requantização q5_0+head, prefill CPU. Continuidade do serviço. |
| `swift-16k` | Mesmo Swift IQ4_XS, Q5/16k, sem MTP, prefill CPU ou requantização densa. Controle para A/B. |
| `swift-32k` | Swift IQ2_S, Q5/32k, chunk 1024. Candidato para contexto longo. |
| `swift-256k-experimental` | Swift IQ2_S, Q2/256k. Requer teste de recuperação e estabilidade. |
| `tiel-4k` | Tiel IQ4_XS, Q8/4k, chunk 512, MTP 1/suffix. Baseline sem requantização adicional. |
| `qwen35-2b-q4`, `qwen35-4b-q4`, `s5-nano` | CUDA, Q8/4k, chunk 512, MTP 0; candidatos para cargas curtas. |
| `qwen35-2b-q8-cpu` | CPU, F16/4k, chunk 256; tentativa CUDA anterior teve OOM. |
| `openset-qwen35-cpu-experimental` | CPU, F16/2k, chunk 128; depende de verificar identidade e inferência. |

Os dez presets foram analisados pela CLI instalada até o bind de uma porta ocupada, com todos os caminhos de pesos presentes. Nenhum desses ensaios carregou pesos. A prova de alternância sob demanda foi feita separadamente em CPU, com um GGUF sintético e dois aliases de contexto diferente. A configuração de serviço deve continuar fixada em Swift até outra decisão.

O teste de roteador não comprova ocupação de VRAM ou desempenho CUDA. Com agentes que escolhem o primeiro alias, o modelo muda de forma implícita se a seleção não for coordenada. Com chaves configuradas, os clientes comuns não podem trocar o modelo por requisição. Teste o campo `model` da resposta após mudar de perfil.

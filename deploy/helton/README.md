# Implantação local no computador Helton (RustingStrata 1.9.1-helton.2)

O executável de serviço fica instalado em `~/.local/lib/rustingstrata/1.9.1-helton.2/rustingstrata`, preservando `~/.local/lib/rustingstrata/1.9.1-helton.1/` e `~/.local/lib/rustingstrata/1.8.6-helton.1/` intactos como fallback/rollback imediato. Os pesos do modelo padrão ficam em `/media/helton/arquivos/inference_engine/modelos/quasar-swift-q4km/` (com shard 2 reutilizado via symlink) e em `/home/helton/.local/share/rusting_strata/swift-fixo/`.

O drop-in `rustingstrata-swift.service.d/99-helton.conf` prepara o serviço de usuário na porta `127.0.0.1:8080` com `STRATA_CUDA_PARALLEL_UPLOAD=0` (evita contenção em 4 núcleos físicos), o perfil lossless `swift-atual` (agora apontando para `Swift-Qwen4-35B-A3B-QUASAR-Q4_K_M-00001-of-00002.gguf`, alias `qwen4-swift-35b-a3b`) e o armazenamento da fila existente em `~/.local/share/rusting_strata/`. Só recarregue/ative a unidade após confirmar `nvidia-smi` saudável e a fila ociosa.

| Preset | Uso |
|---|---|
| `swift-atual` | **Padrão lossless P1**: Swift `QUASAR-Q4_K_M`, ctx 49.152, KV q8 (`--kv-stream --kv-resident-mib 128`), `prefill-cpu = true`, MTP 1/suffix, sem `dense-requant`. |
| `swift-atual-q5head-optin` | **Opt-in lossy** (troca fidelidade por ~15-23% mais decode): adiciona `dense-requant = q5_0+head` no `QUASAR-Q4_K_M` (`mean_kld ~0.042` nats medido anteriormente no `IQ4_XS`). |
| `swift-16k` | Mesmo Swift `QUASAR-Q4_K_M`, Q5/16k, sem MTP ou requantização densa. Controle curto. |
| `swift-32k` | Swift `QUASAR-Q4_K_M`, Q5/32k com `kv-stream` (`kv-resident-mib = 128`), chunk 1024. Contexto longo em 32k. |
| `swift-256k-experimental` | Swift `QUASAR-Q4_K_M`, Q2/256k com `kv-stream` (`kv-resident-mib = 64`). Experimental; exige teste de recuperação por tarefa. |
| `tiel-4k` | Tiel IQ4_XS, Q8/4k, chunk 512, MTP 1/suffix. Baseline sem requantização adicional. |
| `qwen35-2b-q4`, `qwen35-4b-q4`, `s5-nano` | CUDA, Q8/4k, chunk 512, MTP 0; candidatos para cargas curtas. |
| `qwen35-2b-q8-cpu` | CPU, F16/4k, chunk 256; tentativa CUDA anterior teve OOM. |
| `openset-qwen35-cpu-experimental` | CPU, F16/2k, chunk 128; depende de verificação de identidade e inferência. |

## Servidor MCP de desenvolvimento (`dev_mcp`)

O binário auxiliar `dev_mcp` (instalado ao lado do `rustingstrata`) expõe as ferramentas de código via stdio (`mcpServers`) mantendo:
- Política padrão `readonly` (oculta e bloqueia escrita/edição/execução quando `--dev-policy` não é informado).
- Confinamento estrito ao `--workspace <DIR>` (bloqueia `..`, escapes por symlink e arquivos sensíveis como `.env`, `.git/config|hooks|credentials`, `.strata-dev`).
- Zero ferramentas administrativas ou de troca de modelo (`/api/load`, chaves ou administração ficam fora do MCP de desenvolvimento).

Exemplo de entrada em `~/.local/share/rusting_strata/mcp.json` (inicie sem `--dev-policy` para leitura apenas, ou acrescente `"--dev-policy", "safe"` explicitamente quando autorizar edição e testes no workspace):

```json
{
  "mcpServers": {
    "dev": {
      "command": "/home/helton/.local/lib/rustingstrata/1.9.1-helton.2/dev_mcp",
      "args": ["--workspace", "/caminho/do/projeto", "--dev-policy", "safe"]
    }
  }
}
```

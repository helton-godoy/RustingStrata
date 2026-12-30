# Auto-Claude com Swift-Qwen4 no RustingStrata

O launcher abaixo configura o primeiro shard do Swift-Qwen4 como modelo do
RustingStrata e publica a API em `http://127.0.0.1:8080/v1`:

```sh
./examples/auto-claude/serve-swift-qwen4.sh
```

O arquivo informado é `Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf`. O motor
carrega o segundo shard automaticamente; os dois precisam permanecer juntos.
O id da API e o identificador do provedor local no Auto-Claude são
`qwen4-swift-35b-a3b`.

No Auto-Claude, adicione a conta **RustingStrata** com URL
`http://127.0.0.1:8080/v1`, sem chave de API. Selecione **Swift Qwen4 35B A3B
IQ4_XS** para as fases que devem usar este modelo. O launcher usa o perfil
existente `run-qwen4-optimized.sh` em modo `--agent-serve`, preservando suas
preferências locais. Para trocar o arquivo GGUF sem editar o launcher, defina
`SWIFT_QWEN4_MODEL` antes de executar.

O perfil destina-se à bancada GTX 1650 documentada no RustingStrata. O modo
`--coding-quality` desliga o dense-requant que alteraria a qualidade dos pesos;
`--agent-serve` define o orçamento e a saída contínua usados pelo agente. A
execução requer o driver NVIDIA/CUDA acessível ao processo. O launcher termina
com um diagnóstico se o dispositivo não puder ser inicializado.

# Recuperação do decode após o merge

## Referências

O merge `1a1df339` integra o upstream `c8fcf101` ao primeiro pai `119fff8e`.
O `main` remoto apontava para `c8fcf101` na verificação de 19/12/2026.
O checkpoint local `8ef4f618` preserva o estado anterior às correções.
Os detalhes da campanha anterior estão em
[`PLAN.md`](../../bench/gtx1650/data/opt-qwen4-max/PLAN.md).

## Perfil de execução

Na GTX 1650 de 4 GiB, o perfil depende de `STRATA_NO_PAGEOUT=1` e
`STRATA_COLD_KEEP=1`, além dos demais ajustes registrados em
[`final-winner.json`](../../bench/gtx1650/data/opt-qwen4-max/configs/final-winner.json).
Sem o primeiro ajuste, a política de descarte pode expulsar páginas do cache de
arquivos. A triagem do merge sem esse ajuste obteve 19,7/33,5 tokens/s no padrão
com prompts de 512/2048 tokens, 13,6 no código e 17,2 na prosa. Com o perfil
completo, a triagem obteve 33,4/38,7, 30,4 e 30,4, respectivamente.
Essas rodadas únicas orientam o diagnóstico. A qualificação intercalada deve
ser usada para avaliar a variação e o aceite.

O launcher `bench/gtx1650/scripts/run-qwen4-optimized.sh` já exporta os dois
ajustes por padrão. Para iniciar o servidor com o modelo local, informe
`MODEL` e execute o launcher com `serve`. O perfil de código com especulação
usa `--coding` e tem parâmetros próprios.

## Repetir a comparação

Use builds release das duas revisões com os mesmos flags de compilação e o
mesmo GGUF. Copie `final-winner.json` para dois arquivos locais, substitua
`binary` pelo executável de cada revisão e `model` pelo primeiro shard do GGUF.
Mantenha `flags` e `env` iguais. Execute a comparação com o harness existente.

```sh
python3 bench/gtx1650/data/opt-qwen4-max/bench_harness.py ab \
  --control "$CONTROL_CONFIG" --candidate "$CANDIDATE_CONFIG" \
  --tag decode-check --n 6 --suites default,code,prose \
  --max-decode-regression-pct 5
```

O limite de 5% é um exemplo de gate. Defina-o a partir da repetibilidade
medida no equipamento. O comando retorna erro se qualquer mediana de decode
ultrapassar a perda permitida ou se uma rodada for inválida. O harness salva
telemetria e comandos em `bench/gtx1650/runs/`, ignorado pelo Git. Use
`BENCH_OUT` para escolher outro destino local. Revise os dados antes de publicar.

## Continuidade e reversão

O fluxo do agente, a memória em três camadas e as permissões estão descritos em
[`HARNESS.md`](../HARNESS.md). Use a CLI com `--ctx 16384`, permissões explícitas
e checkpoints locais. O OpenCode usa o perfil em `examples/opencode/` e o
supervisor `tools/opencode_continuity.py`. Os checkpoints e transcrições devem
permanecer no estado local do usuário.

Para recuperar uma etapa, consulte os commits e use `git revert` no commit da
correção. O histórico privado original conserva o merge e o checkpoint. A
referência `publish/sanitized` contém uma importação sanitizada sem ancestrais
privados. Antes de enviar qualquer referência, execute `tools/repo_audit.py` e
`tools/repo_history_audit.py` para a referência exata. Revise também os arquivos
binários, a autoria e as permissões de acesso ao repositório de destino.

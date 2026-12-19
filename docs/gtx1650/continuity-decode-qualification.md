# Decode por carga com o controlador persistente

Em 19/12/2026, o release `a7eb267a` foi comparado ao pré-merge
`119fff8e` com o Swift Qwen4 35B A3B IQ4_XS na GTX 1650 de 4 GiB.
O perfil `final-winner.json` foi usado com os mesmos parâmetros para ambos os
executáveis, incluindo contexto 16.384, KV q5 e `STRATA_NO_PAGEOUT=1`.
Os hashes SHA-256 do controle e do candidato são, respectivamente,
`03a53f654fe44f7da4947568d113290c74907aa7609c73f7257270df9aad551b` e
`6091d180829485f92ab0748d89adef88ea46689d0baca971914b607b942daf24`.

## Resultados

| Carga | Pré-merge (tok/s) | Release (tok/s) | Variação | Intervalo de 95% |
| --- | ---: | ---: | ---: | ---: |
| Padrão, 512 tokens de prompt | 33,92 | 33,95 | +0,07% | −0,44% a +1,81% |
| Padrão, 2.048 tokens de prompt | 39,23 | 39,15 | −0,19% | −2,42% a +1,55% |
| Código, 1.024 tokens de prompt | 31,93 | 31,25 | −2,11% | −3,28% a +0,47% |
| Prosa, 1.024 tokens de prompt | 31,48 | 31,40 | −0,24% | −1,18% a +0,80% |

Todas as cargas passaram no limite de perda de 5%. Foram 39 rodadas válidas,
com seis candidatos e sete controles por suíte. O controle local de cada
candidato é a média dos dois controles vizinhos. A tabela usa a mediana
desses controles locais e a mediana dos candidatos. Os intervalos vêm do
bootstrap pareado do harness.

O pico de VRAM ficou entre 3.329 e 3.339 MiB, com temperatura máxima de
63 a 68 °C nas rodadas. A alimentação permaneceu em corrente alternada e
o governador em `performance`. Nenhuma rodada foi interrompida pelos
limites de memória ou por mudança no estado do sistema. O benchmark é
isolado. As medições representam as cargas do harness, com 128 tokens de
saída por amostra.

As [amostras de decode](continuity-decode-samples.csv) incluem todas as
rodadas e os dois comprimentos da suíte padrão. A [qualificação da fila e
da compactação](../continuity/turbo-live-qualification.md) usou o mesmo
release em um teste separado com o Qwen4 real.

## Repetição

Copie o perfil vencedor para dois arquivos locais e altere apenas os
identificadores e caminhos dos executáveis. Aponte os dois arquivos para o
mesmo GGUF. Com a GPU livre, execute:

```sh
python3 bench/gtx1650/data/opt-qwen4-max/bench_harness.py ab \
  --control "$CONTROL_CONFIG" --candidate "$CANDIDATE_CONFIG" \
  --n 6 --suites default,code,prose --tag continuity-qualification \
  --max-decode-regression-pct 5
```

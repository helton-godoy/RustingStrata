# Preservação dos ajustes em atualizações

O perfil vencedor permanece versionado em
`bench/gtx1650/data/opt-qwen4-max/configs/final-winner.json`. O launcher
`bench/gtx1650/scripts/run-qwen4-optimized.sh` mantém os padrões validados para
esta bancada, incluindo contexto 16384, KV q5 e proteção contra descarte de
páginas. Esses valores pertencem ao hardware, modelo e carga documentados.
O maior resultado isolado do histórico não substitui uma qualificação repetida.
Consulte [as medições e suas limitações](merge-recovery.md).

## Preferências persistentes

Execute `python3 tools/run_qwen4.py serve` para carregar automaticamente
`$XDG_CONFIG_HOME/rustingstrata/preferences.json`, usando `~/.config` quando
XDG_CONFIG_HOME não estiver definido. Crie esse arquivo local com permissão 600.

```json
{
  "schema_version": 1,
  "env": {
    "MODEL": "/caminho/local/modelo.gguf",
    "CTX": "16384",
    "STRATA_NO_PAGEOUT": "1",
    "STRATA_COLD_KEEP": "1"
  }
}
```

O ambiente explícito prevalece sobre as preferências do usuário, seguidas pelas
preferências do projeto e pelos padrões do launcher. Para carregar o arquivo
do projeto, informe seu caminho em `STRATA_PROJECT_PREFERENCES`. As opções da
linha de comando seguem a precedência do launcher. Use `STRATA_PREFERENCES` para selecionar outro arquivo. Um caminho
explícito ausente, JSON inválido ou versão desconhecida interrompe a execução.
O carregador nunca grava, migra ou redefine esse arquivo. A execução direta do
launcher também carrega as preferências JSON antes de aplicar seus padrões.
Isso inclui os modos `serve --agent-serve` e `agent`. O binário Rust chamado
diretamente continua usando seus próprios argumentos e presets.

Guarde configurações locais, modelos, cache e calibrações fora do checkout.
Preserve também o diretório de cache configurado no launcher e os arquivos
`strata-<modelo>.json` usados pelo engine. Copie esses artefatos antes de atualizar,
com permissões restritas, junto com o comando efetivo e a revisão do executável.
O launcher oferece `--calibrated` para aplicar a calibração. Não o ative
indiscriminadamente sobre parâmetros explícitos já qualificados. Confira o
resumo efetivo antes de iniciar a carga real.

## Procedimento de atualização

1. Registre revisão, diff limpo, perfil, calibração, modelo e hashes dos shards,
   driver, contexto, carga e resultados de referência. Faça checkpoint local e
   cópia dos arquivos persistentes. Conserve o executável anterior.
2. Integre upstream ou fork em uma branch de atualização. Revise mudanças no
   launcher, parser de flags, calibração, cache, kernels e memória. Resolva
   conflitos preservando os valores vencedores e a intenção das alterações.
3. Faça alterações de configuração em um arquivo candidato. Não substitua
   `final-winner.json` nem a calibração aprovada durante experimentos.
4. Confira as opções suportadas pelo novo executável e o comando efetivo.
   Parâmetros removidos precisam de migração explícita e documentada. Preserve
   arquivos antigos e registre equivalências e alterações de unidade. Não
   descarte campos desconhecidos nem use valores padrão silenciosamente.
5. Execute testes proporcionais ao impacto e a comparação intercalada descrita
   no relatório. Promova o candidato apenas após desempenho, qualidade,
   memória e estabilidade atenderem ao objetivo. Registre decisão, evidências,
   revisão e perfil anterior em um commit. Reverta em caso de regressão.

O schema atual aceita a versão 1. Para converter explicitamente um arquivo
legado no formato `{"env": {...}}`, execute
`python3 tools/launcher_preferences.py migrate /caminho/preferences.json`.
O comando preserva o original em `.pre-v1.bak` com permissão 600 e substitui
o arquivo atomicamente. Ele recusa versões desconhecidas e não sobrescreve um
backup existente. Se houver interrupção, confira os dois arquivos antes de
repetir. Para reverter, restaure o backup com permissão 600. Campos desconhecidos
exigem revisão manual. `python3 tools/launcher_preferences.py sources` mostra
a origem das preferências aplicadas sem imprimir seus valores.

## Quando repetir testes

Mudanças apenas de documentação exigem revisão e auditoria dos arquivos
alterados. Alterações no carregador exigem testes de precedência, ausência,
JSON inválido e preservação do arquivo. Uma atualização do engine exige testes
do caminho afetado, smoke test com o perfil vencedor e comparação das cargas
representativas, usando os mesmos parâmetros e condições de medição.

Uma bateria completa é justificada quando há troca de modelo, quantização,
hardware, driver ou backend, mudança de contexto ou objetivo concreto, alteração
ampla de kernels ou gestão de memória, incompatibilidade de calibração,
regressão sem causa localizada ou busca deliberada de um novo vencedor.
Valide também retomada nas duas interfaces quando o harness mudar.

Reexecutar toda a busca combinatória após cada alteração consome tempo, energia
e ciclos térmicos, acrescenta ruído e pode selecionar um pico sem repetibilidade.
Uma configuração vencedora continua sendo a referência até evidências indicarem
invalidação. Testes direcionados e controles intercalados detectam regressões
com menor custo. Amplie a campanha quando os resultados ou o impacto exigirem.

## Diagnóstico pelo próprio usuário

Comece pelo resumo do launcher e compare contexto, KV, threads, chunk, MTP,
requantização e variáveis de runtime com o perfil vencedor. Verifique modelo,
VRAM disponível, RAM, temperatura, processos concorrentes e versão do driver.
Use os modos `info`, `check` e `bench` do launcher conforme sua ajuda.
Se o decode cair, confira primeiro `STRATA_NO_PAGEOUT=1` e `STRATA_COLD_KEEP=1`.
Meça uma variável por vez em cópia do perfil. Guarde comando, resultado e decisão
para evitar repetir hipóteses já descartadas. Execute a calibração apenas quando
a configuração ou a evidência justificar e compare o candidato com o vencedor.

Esses mecanismos preservam os arquivos locais e tornam regressões verificáveis.
Atualizações futuras continuam exigindo revisão e validação. Nenhum resultado
histórico garante desempenho idêntico sob condições diferentes.

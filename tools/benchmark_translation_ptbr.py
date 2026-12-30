#!/usr/bin/env python3
"""Benchmark local Qwen Code UI translation. Starts one transient RustingStrata unit at a time."""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
import urllib.error
import urllib.request

# English strings from Qwen Code's serve i18n locale.
BATCHES = [
    ['Protected input', 'Focused input. Cursor: {{position}}', 'Unfocused input.',
     'Selected {{value}}', 'Focused Toggle on: {{value}}', 'Conversation cleared.'],
    ['Waiting for confirmation', 'Working. Escape to cancel.',
     'History items {{start}}-{{end}} of {{total}}', 'Worktree: {{value}}',
     'Workflow mode: on (unavailable)', 'Shift+Up/Down or PageUp/Down to read history; Ctrl+Home/End for first/latest.'],
    ['Could not list models. Enter model IDs manually.', 'Loading models from provider…',
     'Cannot disable an extension-provided MCP server here.', 'Cleared authentication for "{{name}}".',
     'MCP "{{name}}" disabled for all projects.', 'Enable extension "{{name}}" to manage this MCP server.'],
    ['Add a marketplace in the Sources tab to discover extensions.',
     'Update available for "{{name}}".', '"{{name}}" is already up to date.',
     'Failed to check "{{name}}" for updates.', 'Could not load this marketplace.',
     "You've used up your credits.{{reset}} Please try again after the reset."],
]
MODELS = {
    'qwen35-4b-q4': '/media/helton/arquivos/models/rusting_strata/Qwen3.5-4B-UD-Q4_K_XL.gguf',
    'qwen35-2b-q8': '/media/helton/arquivos/models/rusting_strata/Qwen3.5-2B-UD-Q8_K_XL.gguf',
    'qwen35-2b-q4': '/media/helton/arquivos/models/rusting_strata/Qwen3.5-2B-UD-Q4_K_XL.gguf',
}
UNIT = 'rustingstrata-translation-bench.service'
URL = 'http://127.0.0.1:18080'
BIN = '/home/helton/git/inference_engine/RustingStrata/target/release/rustingstrata'

def command(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout.strip()

def request(body):
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)

def wait_for_gpu():
    for _ in range(120):
        free = command('nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits')
        if int(free.splitlines()[0]) >= 3500:
            return
        time.sleep(1)
    raise RuntimeError('GPU não liberou 3500 MiB; teste interrompido')

def run(label, model, out, protected=False, technical=False):
    if command('systemctl', '--user', 'show', UNIT, '-p', 'LoadState', '--value') != 'not-found':
        raise RuntimeError('Unidade de teste já existe; não será alterada')
    if not Path(model).is_file():
        raise FileNotFoundError(model)
    wait_for_gpu()
    start = time.monotonic()
    command('systemd-run', '--user', '--collect', '--unit=' + UNIT.removesuffix('.service'),
            '--property=MemorySwapMax=0', '--property=MemoryMax=12G',
            '--setenv=STRATA_PRELOAD=0', '--setenv=STRATA_CPU_PREFETCH=0',
            '--setenv=STRATA_NO_UPDATE_CHECK=1', '--', BIN, 'serve', '--model', model,
            '--gpu', '--backend', 'cuda', '--ctx', '4096', '--threads', '4', '--chunk', '512',
            '--kv', 'q8', '--mtp', '0', '--vram-margin', '384', '--reasoning-effort', 'off',
            '--addr', '127.0.0.1:18080', '--alias', 'translation-bench', '--no-webui')
    try:
        for _ in range(360):
            try:
                with urllib.request.urlopen(URL + '/health', timeout=2) as response:
                    if json.load(response).get('status') == 'ok':
                        break
            except (OSError, urllib.error.URLError, ValueError):
                pass
            state = command('systemctl', '--user', 'show', UNIT, '-p', 'ActiveState', '--value')
            if state not in ('active', 'activating'):
                raise RuntimeError('Servidor encerrou: ' + command('journalctl', '--user', '-u', UNIT, '-n', '20', '--no-pager'))
            time.sleep(1)
        else:
            raise TimeoutError('Inicialização excedeu o prazo')
        startup = time.monotonic() - start
        rows = []
        for index, batch in enumerate(BATCHES):
            source = {str(i): text for i, text in enumerate(batch)}
            sent = dict(source)
            masks = {}
            if protected:
                pattern = r'\{\{[^{}]+\}\}|Shift\+Up/Down|PageUp/Down|Ctrl\+Home/End|Escape|MCP|Qwen Code|/upgrade'
                if technical:
                    pattern += r'|\b(?:Worktree|worktree|marketplace|Sources)\b'
                for key, value in source.items():
                    masks[key] = {}
                    def replace(match):
                        token = '__KEEP_' + str(sum(len(m) for m in masks.values())) + '__'
                        masks[key][token] = match.group(0)
                        return token
                    sent[key] = re.sub(pattern, replace, value)
            prompt = ('Translate these Qwen Code user-interface strings from English into natural Brazilian Portuguese (pt-BR). '
                      'Keep every {{placeholder}}, command, shortcut, product name and punctuation needed for code intact. '
                      'Return only a JSON object with exactly the same keys and translated string values.\n' +
                      ('Copy every __KEEP_N__ marker exactly once, unchanged. Use Brazilian Portuguese. '
                       'For worktree, prefer worktree; for marketplace, prefer marketplace. '
                       'Use concise UI wording. ' if protected else '') +
                      json.dumps(sent, ensure_ascii=False))
            body = {'model': 'translation-bench', 'messages': [{'role': 'user', 'content': prompt}],
                    'temperature': 0, 'seed': 42, 'reasoning_effort': 'off', 'max_tokens': 768}
            tick = time.monotonic()
            result = request(body)
            elapsed = time.monotonic() - tick
            content = result['choices'][0]['message'].get('content') or ''
            clean = content.strip()
            fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', clean, re.S)
            if fenced:
                clean = fenced.group(1)
            try:
                translated = json.loads(clean)
            except (ValueError, TypeError):
                translated = None
            valid = isinstance(translated, dict) and set(translated) == set(source) and all(isinstance(v, str) for v in translated.values())
            checks = []
            literal_checks = []
            if valid and protected:
                for key, mapping in masks.items():
                    literal_checks.append(all(translated[key].count(token) == 1 for token in mapping))
                    for token, literal in mapping.items():
                        translated[key] = translated[key].replace(token, literal)
            if valid:
                for k, original in source.items():
                    expected = collections.Counter(re.findall(r'\{\{[^{}]+\}\}', original))
                    actual = collections.Counter(re.findall(r'\{\{[^{}]+\}\}', translated[k]))
                    checks.append(expected == actual)
            timing = result.get('timings', {})
            rows.append({'source': source, 'translation': translated, 'raw': content if not valid else None,
                         'valid_json': valid, 'fenced_json': bool(fenced), 'placeholder_checks': checks, 'literal_checks': literal_checks, 'elapsed_s': round(elapsed, 3),
                         'tokens': result.get('usage', {}).get('completion_tokens'),
                         'decode_tps': timing.get('predicted_per_second'), 'prefill_tps': timing.get('prompt_per_second'),
                         'finish': result['choices'][0].get('finish_reason')})
            print(label, 'lote', index + 1, 'JSON', valid, 'segundos', round(elapsed, 2), flush=True)
        out.write_text(json.dumps({'model': label, 'path': model, 'startup_s': round(startup, 2), 'batches': rows}, ensure_ascii=False, indent=2))
    finally:
        subprocess.run(['systemctl', '--user', 'stop', UNIT], check=False, capture_output=True)
        wait_for_gpu()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--protected', action='store_true', help='Mascara literais antes da tradução')
    parser.add_argument('--technical', action='store_true', help='Protege também termos técnicos e nomes de abas')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for label in args.models:
        run(label, MODELS[label], args.output / (label + ('-technical' if args.technical else '-protected' if args.protected else '') + '.json'), args.protected or args.technical, args.technical)

if __name__ == '__main__':
    main()

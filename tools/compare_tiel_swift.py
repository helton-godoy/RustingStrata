#!/usr/bin/env python3
"""Compare local Tiel and Swift on the same short translation and coding tasks."""
import json
import os
from pathlib import Path
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from benchmark_translation_ptbr import BATCHES

ROOT = Path('/home/helton/git/inference_engine')
BIN = ROOT / 'RustingStrata/target/release/rustingstrata'
OUT = Path('/home/helton/.local/state/rustingstrata/tiel-comparison-2026-12-21')
MODELS = {
    'tiel': Path('/media/helton/arquivos/models/rusting_strata/Tiel-Coder-35B-A3B-MTP-UD-IQ4_XS.gguf'),
    'swift': ROOT / '.bench_cache/Swift-Qwen4-660ec6cb/IQ4_XS/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf',
    's5': Path('/media/helton/arquivos/models/translation-bench/s5-nano/S5-nano-Q4_K_M.gguf'),
    'qwen35': Path('/media/helton/arquivos/models/rusting_strata/Qwen3.5-4B-UD-Q4_K_XL.gguf'),
}
UNIT = 'translation-tiel-compare.service'
URL = 'http://127.0.0.1:18080'
TASKS = [
    ('merge_intervals',
     'Escreva apenas Python para merge_intervals(intervals), que une intervalos fechados [inicio, fim] '
     'sobrepostos ou que se tocam. Retorne lista de listas ordenada. Não altere a entrada.',
     "a=[[5,7],[1,3],[3,4],[9,9]]; old=[v[:] for v in a]\n"
     "assert merge_intervals(a)==[[1,4],[5,7],[9,9]] and a==old\n"
     "assert merge_intervals([])==[]\nassert merge_intervals([[1,8],[2,3]])==[[1,8]]"),
    ('balanced',
     'Escreva apenas Python para balanced(text), que retorna bool indicando se (), [] e {} estão '
     'corretamente aninhados. Ignore os demais caracteres.',
     "assert balanced('a{[()]}') is True\nassert balanced('([)]') is False\n"
     "assert balanced('') is True\nassert balanced('(') is False\nassert balanced(']') is False"),
]

def ctl(*args):
    return subprocess.run(['systemctl', '--user', *args], text=True, capture_output=True)

def request(prompt, limit=768):
    body = {'model': 'compare', 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0, 'seed': 42, 'reasoning_effort': 'off', 'max_tokens': limit}
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as response:
        data = json.load(response)
    return data['choices'][0]['message'].get('content') or '', data.get('timings', {}), round(time.monotonic()-t, 3)

def code_test(content, checks):
    lines = content.strip().splitlines()
    fence = chr(96) * 3
    if lines and lines[0].startswith(fence) and lines[-1].strip() == fence:
        lines = lines[1:-1]
    source = '\n'.join(lines) + '\n' + checks + "\nprint('CHECKS_PASSED_9421')\n"
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    cmd = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session',
           '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib',
           '--ro-bind', '/lib64', '/lib64', '--proc', '/proc', '--dev', '/dev',
           '--tmpfs', '/tmp', '--chdir', '/tmp', '--', '/usr/bin/python3', '-I', '-']
    with tempfile.TemporaryFile() as log:
        try:
            p = subprocess.run(cmd, input=source.encode(), stdout=log, stderr=log,
                               timeout=6, preexec_fn=limits)
            log.seek(0)
            output = log.read(65536).decode(errors='replace')
            return p.returncode == 0 and output.rstrip().endswith('CHECKS_PASSED_9421'), output[-800:]
        except subprocess.TimeoutExpired:
            return False, 'timeout'

def measure(label):
    if ctl('show', UNIT, '-p', 'LoadState', '--value').stdout.strip() != 'not-found':
        raise RuntimeError('A unidade de comparação já existe')
    model = MODELS[label]
    small = label in ('s5', 'qwen35')
    temporary_tiel = ROOT / '.bench_cache/tiel-comparison-2026-12-21' / model.name
    if label == 'tiel' and temporary_tiel.is_file():
        model = temporary_tiel
    if not model.is_file():
        raise FileNotFoundError(model)
    start = time.monotonic()
    profile = (['--mtp', '0'] if small else
               ['--mtp', '1', '--spec-type', 'suffix', '--dense-requant', 'q5_0+head'])
    subprocess.run(['systemd-run', '--user', '--collect', '--unit=' + UNIT.removesuffix('.service'),
                    '--property=MemorySwapMax=0', '--property=MemoryMax=' + ('12G' if small else '28G'),
                    '--setenv=STRATA_PRELOAD=0', '--setenv=STRATA_CPU_PREFETCH=0',
                    '--setenv=STRATA_NO_UPDATE_CHECK=1', '--', str(BIN), 'serve',
                    '--model', str(model), '--gpu', '--backend', 'cuda', '--ctx', '4096',
                    '--threads', '4', '--pin-mode', 'physical-all', '--prefill-cpu',
                    '--chunk', '512', '--kv', 'q8', *profile, '--vram-margin', '384', '--cache-ram', '1024',
                    '--ple-cache-mib', '256', '--reasoning-effort', 'off',
                    '--addr', '127.0.0.1:18080', '--alias', 'compare', '--no-webui'], check=True)
    try:
        for _ in range(360):
            try:
                with urllib.request.urlopen(URL + '/health', timeout=2) as r:
                    if json.load(r).get('status') == 'ok':
                        break
            except (OSError, ValueError, urllib.error.URLError):
                pass
            if ctl('is-active', '--quiet', UNIT).returncode != 0:
                log = subprocess.run(['journalctl', '--user', '-u', UNIT, '-n', '30', '--no-pager'],
                                     capture_output=True, text=True).stdout
                raise RuntimeError(log)
            time.sleep(1)
        else:
            raise TimeoutError('Inicialização')
        startup = round(time.monotonic()-start, 2)
        rows = []
        for batch in ([] if small else BATCHES):
            src = {str(i): s for i, s in enumerate(batch)}
            masks = {}
            def mask(m):
                key = '__KEEP_' + str(len(masks)) + '__'
                masks[key] = m.group(0)
                return key
            pattern = r'\{\{[^{}]+\}\}|Shift\+Up/Down|PageUp/Down|Ctrl\+Home/End|Escape|MCP|Qwen Code|/upgrade'
            sent = {k: re.sub(pattern, mask, v) for k, v in src.items()}
            prompt = ('Translate these Qwen Code user-interface strings from English into natural Brazilian Portuguese (pt-BR). '
                      'Keep every {{placeholder}}, command, shortcut, product name and punctuation needed for code intact. '
                      'Return only a JSON object with exactly the same keys and translated string values.\n'
                      'Copy every __KEEP_N__ marker exactly once, unchanged. Use Brazilian Portuguese. '
                      'For worktree, prefer worktree; for marketplace, prefer marketplace. '
                      'Use concise UI wording. ' + json.dumps(sent, ensure_ascii=False))
            content, timing, elapsed = request(prompt)
            clean = content.strip()
            fence = chr(96) * 3
            if clean.startswith(fence) and clean.endswith(fence):
                clean = '\n'.join(clean.splitlines()[1:-1])
            try:
                translated = json.loads(clean)
                valid = isinstance(translated, dict) and set(translated) == set(src) and all(isinstance(v,str) for v in translated.values())
            except ValueError:
                translated, valid = {}, False
            if valid:
                for k in translated:
                    for token, literal in masks.items():
                        translated[k] = translated[k].replace(token, literal)
            rows.append({'source': src, 'translation': translated, 'valid': valid,
                         'timings': timing, 'elapsed_s': elapsed, 'raw': content if not valid else None})
            print(label, 'lote', len(rows), 'segundos', elapsed, 'JSON', valid, flush=True)
        coding = []
        for name, prompt, checks in TASKS:
            content, timing, elapsed = request(prompt, 320)
            passed, log = code_test(content, checks)
            coding.append({'task': name, 'content': content, 'passed': passed, 'test_log': log,
                           'timings': timing, 'elapsed_s': elapsed})
            print(label, name, 'passou', passed, flush=True)
        (OUT / (label + '.json')).write_text(json.dumps(
            {'model': str(model), 'startup_s': startup, 'translation': rows, 'coding': coding},
            ensure_ascii=False, indent=2))
    finally:
        ctl('stop', UNIT)
        for _ in range(120):
            free = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                  capture_output=True, text=True)
            if free.returncode == 0 and int(free.stdout.splitlines()[0]) >= 3500:
                break
            time.sleep(1)
        else:
            raise RuntimeError('GPU não foi liberada')

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for label in sys.argv[1:] or ['tiel', 'swift']:
        measure(label)

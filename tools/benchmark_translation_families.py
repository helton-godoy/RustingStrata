#!/usr/bin/env python3
"""Measure local translation models on Qwen Code UI messages."""
import argparse
import collections
import json
from pathlib import Path
import re
import statistics
import time
import urllib.request

from benchmark_translation_ptbr import BATCHES

SOURCES = [s for batch in BATCHES for s in batch]
PLACEHOLDERS = r'\{\{[^{}]+\}\}'
PROTECTED = r'\{\{[^{}]+\}\}|Shift\+Up/Down|PageUp/Down|Ctrl\+Home/End|Escape|MCP|Qwen Code'
URL = 'http://127.0.0.1:18081'

def mask(s):
    literals = {}
    def replace(m):
        key = 'ZXQKEEP' + str(len(literals)) + 'QXZ'
        literals[key] = m.group(0)
        return key
    return re.sub(PROTECTED, replace, s), literals

def restore(s, literals):
    ok = all(s.count(k) == 1 for k in literals)
    for k, v in literals.items():
        s = s.replace(k, v)
    return s, ok

def placeholder_ok(source, translated):
    return collections.Counter(re.findall(PLACEHOLDERS, source)) == collections.Counter(re.findall(PLACEHOLDERS, translated))

def gemma(s):
    prompt = ('<start_of_turn>user\n'
              'You are a professional English (en) to Portuguese (pt-BR) translator. '
              'Your goal is to accurately convey the meaning and nuances of the original English text '
              'while adhering to Portuguese grammar, vocabulary, and cultural sensitivities. '
              'Produce only the Portuguese translation, without any additional explanations or commentary. '
              'Please translate the following English text into Portuguese:\n\n\n' + s +
              '<end_of_turn>\n<start_of_turn>model\n')
    data = json.dumps({'prompt': prompt, 'n_predict': 128, 'temperature': 0,
                       'cache_prompt': False, 'stop': ['<end_of_turn>']}).encode()
    req = urllib.request.Request(URL + '/completion', data, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as response:
        result = json.load(response)
    return result['content'].strip(), result.get('timings', {})

def nllb_batch(model, tokenizer, texts):
    import torch
    inputs = tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=512)
    with torch.inference_mode():
        ids = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids('por_Latn'),
                             max_new_tokens=128, num_beams=1, do_sample=False)
    return tokenizer.batch_decode(ids, skip_special_tokens=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('engine', choices=['gemma', 'nllb', 'opus'])
    ap.add_argument('--model')
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    start = time.monotonic()
    if args.engine in ('nllb', 'opus'):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        torch.set_num_threads(4)
        options = {'src_lang': 'eng_Latn'} if args.engine == 'nllb' else {}
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, **options)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, local_files_only=True).eval()
        if args.engine == 'opus' and '>>pob<<' not in tokenizer.supported_language_codes:
            raise ValueError('Seletor pt_BR não disponível no tokenizador')
    startup = time.monotonic() - start
    runs = []
    for protected in (False, True):
        rows = []
        started = time.monotonic()
        for i in range(0, len(SOURCES), 6):
            originals = SOURCES[i:i+6]
            prepared = [mask(s) if protected else (s, {}) for s in originals]
            if args.engine == 'nllb':
                outputs = [(s, {}) for s in nllb_batch(model, tokenizer, [p[0] for p in prepared])]
            elif args.engine == 'opus':
                inputs = tokenizer(['>>pob<< ' + p[0] for p in prepared], return_tensors='pt',
                                   padding=True, truncation=True, max_length=512)
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=128, num_beams=1, do_sample=False)
                outputs = [(s, {}) for s in tokenizer.batch_decode(ids, skip_special_tokens=True)]
            else:
                outputs = [gemma(p[0]) for p in prepared]
            for original, (_, literals), (translated, timing) in zip(originals, prepared, outputs):
                translated, literals_ok = restore(translated, literals)
                rows.append({'source': original, 'translation': translated,
                             'placeholders_ok': placeholder_ok(original, translated),
                             'literals_ok': literals_ok, 'timings': timing})
            print(args.engine, 'protegido' if protected else 'original', i+len(originals), '/', len(SOURCES), flush=True)
        runs.append({'protected': protected, 'elapsed_s': round(time.monotonic()-started, 3), 'rows': rows})
    args.output.write_text(json.dumps({'engine': args.engine, 'startup_s': round(startup, 3), 'runs': runs},
                                      ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Read-only local inference probe for retrieval near the 32k context limit."""
import argparse
import json
import time
import urllib.request

CODES = ['LIMAO-7319', 'COBRE-4826', 'NEVE-9053']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8080')
    parser.add_argument('--model', default='qwen4-swift-35b-a3b')
    parser.add_argument('--target', type=int, default=30000)
    args = parser.parse_args()

    def post(path, body):
        request = urllib.request.Request(
            args.url.rstrip('/') + path, json.dumps(body).encode(),
            {'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(request, timeout=1200) as response:
            return json.load(response)

    def messages(n):
        rows = [
            f'Registro {i:05d}: sensor {i % 79}, leitura {i * 17 % 997}, lote {i % 31}. '
            'Verificação de rotina concluída.'
            for i in range(n)
        ]
        for fraction, code in zip((0.1, 0.5, 0.9), CODES):
            rows.insert(int(n * fraction), f'Código de verificação especial: {code}.')
        return [{'role': 'user', 'content': '\n'.join(rows) +
                 '\nQuais são os três códigos de verificação especial, na ordem em que aparecem? '
                 'Responda apenas os códigos.'}]

    def count(msgs):
        return post('/v1/chat/count_tokens', {
            'model': args.model, 'messages': msgs, 'reasoning_effort': 'off',
        })['input_tokens']

    if args.target < 1000:
        parser.error('--target must be at least 1000')
    low, high = 100, max(2500, args.target // 10)
    if count(messages(low)) > args.target:
        parser.error('target is below the minimum probe size')
    while count(messages(high)) <= args.target:
        high *= 2
    while low + 1 < high:
        middle = (low + high) // 2
        if count(messages(middle)) <= args.target:
            low = middle
        else:
            high = middle

    msgs = messages(low)
    expected = count(msgs)
    start = time.monotonic()
    result = post('/v1/chat/completions', {
        'model': args.model, 'messages': msgs, 'max_tokens': 128,
        'temperature': 0, 'reasoning_effort': 'off', 'stream': False,
    })
    elapsed = time.monotonic() - start
    choice = result['choices'][0]
    answer = choice['message'].get('content') or ''
    found = [code in answer for code in CODES]
    print(json.dumps({
        'prompt_tokens': result.get('usage', {}).get('prompt_tokens'),
        'expected_prompt_tokens': expected, 'elapsed_s': round(elapsed, 2),
        'codes_found': found, 'finish_reason': choice.get('finish_reason'),
        'timings': result.get('timings', {}),
    }, ensure_ascii=False))
    if not all(found):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Measure six local decode samples after one warm-up request."""
import argparse
import json
import statistics
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', help='Name of the profile being measured')
    parser.add_argument('--url', default='http://127.0.0.1:8080')
    parser.add_argument('--model', default='qwen4-swift-35b-a3b')
    args = parser.parse_args()

    def request(index):
        prompt = (f'{args.label}-{index:02d}. Escreva somente código Python. '
                  'Implemente uma classe de fila de prioridade com inserção, remoção, '
                  'testes de exemplos e documentação. Continue até completar todos os métodos.')
        body = {
            'model': args.model, 'messages': [{'role': 'user', 'content': prompt}],
            'stream': False, 'temperature': 0, 'reasoning_effort': 'off',
            'max_tokens': 128, 'seed': 42,
        }
        req = urllib.request.Request(
            args.url.rstrip('/') + '/v1/chat/completions', json.dumps(body).encode(),
            {'Content-Type': 'application/json'},
        )
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.load(response)
        timing = result['timings']
        return {
            'decode': timing['predicted_per_second'],
            'prefill': timing['prompt_per_second'],
            'tokens': result['usage']['completion_tokens'],
            'elapsed': round(time.monotonic() - start, 3),
            'valid': bool((result['choices'][0]['message'].get('content') or '').strip()),
        }

    request(0)
    samples = [request(index) for index in range(1, 7)]
    print(json.dumps({
        'profile': args.label,
        'median_decode': statistics.median(row['decode'] for row in samples),
        'median_prefill': statistics.median(row['prefill'] for row in samples),
        'samples': samples,
    }))
    if not all(row['valid'] and row['tokens'] >= 100 for row in samples):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

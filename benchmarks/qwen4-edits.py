#!/usr/bin/env python3
"""Replay small edits against a running localhost Qwen4 server. No model setup."""

import argparse
import json
from pathlib import Path
import time

from run import request


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'src/llama-moe-experts.h',
    'src/llama-moe-slot.h',
    'src/llama-moe-tensor-loader.h',
    'src/llama-moe-tensor-loader.cpp',
    'src/llama-moe-protected-cache.h',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--model', default='qwen4-35b-a3b-rco-gsq-iq3-xxs')
    parser.add_argument('--require-reuse', action='store_true')
    parser.add_argument('--copies', type=int, default=1, help='Repeat the code for a longer context')
    args = parser.parse_args()
    if not 1 <= args.copies <= 8:
        parser.error('--copies must be in 1..8')
    source = '\n'.join(f'// {name}\n{(ROOT / name).read_text(encoding="utf-8")}' for name in FILES)
    source = '\n'.join([source] * args.copies)
    prefix = (f'{source}\n\nEvaluate this C++ expression. Reply with the decimal integer only.\n'
              'les_parse_protected_slots("36", 241) + ')
    for i, operand in enumerate((5, 7, 9)):
        payload = {
            'model': args.model,
            'messages': [{'role': 'user', 'content': prefix + str(operand)}],
            'max_tokens': 16, 'cache_prompt': True, 'temperature': 0, 'seed': 123,
            'chat_template_kwargs': {'enable_thinking': False},
        }
        start = time.perf_counter()
        result = request(args.port, '/v1/chat/completions', json.dumps(payload))
        elapsed = time.perf_counter() - start
        answer = result['choices'][0]['message']['content'].strip().partition('\n')[0].strip('*` ')
        t = result['timings']
        print(json.dumps({'operand': operand, 'answer': answer, 'cached': t['cache_n'],
                          'processed': t['prompt_n'], 'prompt_ms': t['prompt_ms'],
                          'wall_s': round(elapsed, 3)}), flush=True)
        if answer != str(36 + operand):
            raise SystemExit('Incorrect answer after evaluating the code')
        if i and args.require_reuse and (t['cache_n'] <= 0 or t['prompt_n'] > 32):
            raise SystemExit('Expected the shared code prefix to be reused')


if __name__ == '__main__':
    main()

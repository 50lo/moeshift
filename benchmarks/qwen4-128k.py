#!/usr/bin/env python3
"""Measure Qwen4 cold prefill, decode and memory at a 128K context on one fresh macOS worker.

With --follow-ups it continues the conversation and reports each turn."""

import argparse
import hashlib
import http.client
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from run import PAYLOADS, TIMINGS, request, server
from rusage import child_pids, memory

ROOT = PAYLOADS.parent
COPIES = 21
PROMPT_TOKENS = 127051  # 21 copies of the long prompt with the Qwen4 template
SAMPLED = {'physical': 'peak_sampled_physical_footprint_bytes', 'rss': 'peak_sampled_rss_bytes'}
# Two short questions around one long paste, as in a coding session.
FOLLOW_UPS = ('Turn that into a detailed reproducibility checklist.',
              'Check this excerpt against your checklist:\n\n{excerpt}',
              'Which three items matter most, and why?')


def command(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def settings(values):
    # Model and expert locations are machine-specific. Keep tuning values only.
    return {key: value for key, value in values.items()
            if key not in ('model', 'moe-experts') and '/' not in str(value)}


def processes(router):
    # The router starts its only worker lazily.
    result = {'router': memory(router.pid)}
    for pid in child_pids(router.pid):
        result['worker'] = memory(pid)
    return result


def benchmark(args):
    if args.output.exists():
        raise ValueError('Output already exists; choose a new --output filename.')
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    model, entry = next(iter(config['models'].items()))
    if args.port is None:
        args.port = config['port']
    payload = json.loads((PAYLOADS / 'long.json').read_text(encoding='utf-8'))
    payload['model'] = model
    payload['max_tokens'] = args.max_tokens
    message = payload['messages'][0]
    source = message['content']
    message['content'] = '\n\n'.join([message['content']] * args.copies)
    if args.follow_ups:
        # A later turn resumes from a checkpoint, which the server only takes with caching on.
        payload['cache_prompt'] = True
    report = {
        'machine': command('sysctl', '-n', 'machdep.cpu.brand_string'),
        'installed_ram_bytes': int(command('sysctl', '-n', 'hw.memsize')),
        'macos': command('sw_vers', '-productVersion'),
        'commit': command('git', 'rev-parse', '--short', 'HEAD'),
        # The harness, its tests and documentation do not change the measured binary.
        'dirty': bool(command('git', 'status', '--porcelain', '--', '.', ':!benchmarks', ':!docs', ':!tests')),
        'binary_sha256': hashlib.sha256(Path(args.binary).read_bytes()).hexdigest(),
        'context_window': entry['args']['ctx-size'],
        'model': model,
        'config_args': settings(entry['args']),
        'config_env': settings(entry.get('env', {})),
        'swap_before': command('sysctl', '-n', 'vm.swapusage'),
    }
    peaks = dict.fromkeys(SAMPLED.values(), 0)
    done = threading.Event()

    def sample(router):
        while not done.is_set():
            try:
                current = processes(router)
            except OSError:
                current = {}
            for measure, key in SAMPLED.items():
                peaks[key] = max(peaks[key], sum(process[measure] for process in current.values()))
            done.wait(0.1)

    # Server output can contain private paths: keep it out of the tracked tree.
    args.server_log.parent.mkdir(parents=True, exist_ok=True)
    with args.server_log.open('w') as log, server(args, stdout=log, stderr=subprocess.STDOUT) as router:
        monitor = threading.Thread(target=sample, args=(router,))
        monitor.start()
        started = time.monotonic()
        try:
            result = request(args.port, '/v1/chat/completions', json.dumps(payload), timeout=2800)
            wall = time.monotonic() - started
            turns = []
            payload['max_tokens'] = args.follow_up_tokens
            pastes = 0
            for index in range(args.follow_ups):
                previous = (turns[-1] if turns else result)['choices'][0]['message']['content']
                template = FOLLOW_UPS[index % len(FOLLOW_UPS)]
                excerpt = source[:args.paste_chars[pastes % len(args.paste_chars)]]
                pastes += '{excerpt}' in template
                payload['messages'] += [
                    {'role': 'assistant', 'content': previous},
                    {'role': 'user', 'content': template.format(excerpt=excerpt)}]
                turns.append(request(args.port, '/v1/chat/completions', json.dumps(payload), timeout=2800))
            after = processes(router)
            swap = command('sysctl', '-n', 'vm.swapusage')
        finally:
            done.set()
            monitor.join()
    t, usage, choice = result['timings'], result['usage'], result['choices'][0]
    if set(after) != {'router', 'worker'}:
        raise ValueError('Expected one live worker')
    if t['cache_n'] != 0 or t['prompt_n'] != usage['prompt_tokens'] or (
            args.prompt_tokens and t['prompt_n'] != args.prompt_tokens):
        raise ValueError(f'Expected {args.prompt_tokens or "some"} uncached prompt tokens, got '
                         f'{t["prompt_n"]} with {t["cache_n"]} cached')
    if t['predicted_n'] != usage['completion_tokens'] or t['predicted_n'] != args.max_tokens:
        raise ValueError(f'Expected {args.max_tokens} generated tokens, got {t["predicted_n"]}')
    follow_ups = []
    for turn in turns:
        timings, reply = turn['timings'], turn['choices'][0]
        if timings['cache_n'] <= 0 or timings['predicted_n'] != args.follow_up_tokens:
            raise ValueError(f'Expected a cached prefix and {args.follow_up_tokens} generated tokens in each follow-up, '
                             f'got {timings["cache_n"]} cached and {timings["predicted_n"]} generated')
        follow_ups.append({
            'timings': {key: timings[key] for key in TIMINGS}, 'finish_reason': reply['finish_reason'],
            'response_sha256': hashlib.sha256(reply['message']['content'].encode()).hexdigest()})
    if follow_ups:
        report['follow_ups'] = follow_ups
    report.update(
        usage=usage, timings=t, wall_s=wall, finish_reason=choice['finish_reason'],
        response_sha256=hashlib.sha256(choice['message']['content'].encode()).hexdigest(),
        process_memory=after,
        sum_lifetime_peak_footprints_bytes=sum(process['peak'] for process in after.values()),
        swap_after=swap, **peaks)
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        output.write(text)
    print(text, end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='./build/bin/lode-server')
    parser.add_argument('--config', required=True, help='Lode JSON configuration; its first model is measured')
    parser.add_argument('--port', type=int, help='Local server port (default: the configured port)')
    parser.add_argument('--output', type=Path, required=True, help='New JSON report, for example under benchmarks/results/')
    parser.add_argument('--server-log', type=Path, default=ROOT / 'build/bench/server.log',
                        help='Server output; keep it untracked (default: build/bench/server.log)')
    parser.add_argument('--copies', type=int, default=COPIES,
                        help=f'Repeat the long prompt within one user message (default: {COPIES})')
    parser.add_argument('--max-tokens', type=int, default=512, help='Require this many generated tokens (default: 512)')
    parser.add_argument('--prompt-tokens', type=int,
                        help=f'Require this many prompt tokens (default: {PROMPT_TOKENS} with {COPIES} copies, otherwise unchecked)')
    parser.add_argument('--follow-ups', type=int, default=0,
                        help='Continue the conversation for this many turns with prompt caching on (default: 0)')
    parser.add_argument('--follow-up-tokens', type=int, default=128,
                        help='Require this many generated tokens in each follow-up (default: 128)')
    parser.add_argument('--paste-chars', default='6000',
                        help='Characters of the long prompt in the pasted follow-up; '
                             'the values of a comma-separated list are used in turn (default: 6000)')
    args = parser.parse_args()
    try:
        args.paste_chars = [int(value) for value in args.paste_chars.split(',')]
    except ValueError:
        args.paste_chars = [0]
    if sys.platform != 'darwin' or (args.port is not None and not 1 <= args.port <= 65535):
        parser.error('Requires macOS and a port in 1..65535')
    if args.copies < 1 or args.max_tokens < 1 or args.follow_ups < 0 or args.follow_up_tokens < 1:
        parser.error('--copies, --max-tokens and --follow-up-tokens must be positive and --follow-ups nonnegative')
    if min(args.paste_chars) < 1:
        parser.error('--paste-chars takes positive numbers separated by commas')
    if args.prompt_tokens is None and args.copies == COPIES:
        args.prompt_tokens = PROMPT_TOKENS

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        benchmark(args)
    except KeyboardInterrupt:
        sys.exit('Benchmark interrupted; no report was written.')
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.CalledProcessError,
            http.client.HTTPException) as error:
        # HTTP error bodies may contain private paths: never print or save them.
        sys.exit(f'Benchmark failed: {error}')


if __name__ == '__main__':
    main()

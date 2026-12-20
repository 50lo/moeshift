#!/usr/bin/env python3
"""Run a coding agent on the tasks in benchmarks/agent-tasks and record passes, tokens and time.

The agent command follows `--`. It starts in a fresh copy of the task files with the prompt
on stdin, and finds the server in MOESHIFT_URL and the model in MOESHIFT_MODEL. macOS
sandbox-exec limits it to writing in --work and to connecting to the local server."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from run import request, server

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / 'agent-tasks'
# Never let a model-written command read credentials. Reading the hidden checks would spoil the result.
SECRETS = ('.ssh', '.aws', '.gnupg', '.netrc', '.config/gh', '.pi/agent/auth.json', '.codex', '.claude',
           'Library/Keychains', 'Library/Application Support', 'Library/Cookies')
PROMPT = re.compile(r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens')
REPLY = re.compile(r'\|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens')
RELEASE = re.compile(r'stop processing: n_tokens = (\d+)')


def sandbox(work, port, hide):
    def paths(values):
        return ' '.join(f'(subpath {json.dumps(str(value))})' for value in values)
    return ['/usr/bin/sandbox-exec', '-p', '\n'.join((
        '(version 1)', '(allow default)',
        '(deny file-write*)',
        f'(allow file-write* {paths([work])} (regex #"^/dev/"))',
        f'(deny file-read* {paths(hide)})',
        '(deny network*)',
        f'(allow network-outbound (remote ip "localhost:{port}"))',
        '(deny signal)', '(allow signal (target same-sandbox))'))]


def call(command, *, cwd, env, text, output, timeout):
    """Return the exit status, or None after the time limit. Nothing the command started survives."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=output,
                               stderr=subprocess.STDOUT, start_new_session=True)
    try:
        process.communicate(text.encode(), timeout=timeout)
        return process.returncode
    except subprocess.TimeoutExpired:
        return None
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()


def usage(log):
    prompts = [(float(ms), int(n)) for ms, n in PROMPT.findall(log)]
    replies = [(float(ms), int(n)) for ms, n in REPLY.findall(log)]
    return {'requests': len(replies),
            'prompt_tokens_processed': sum(n for _, n in prompts), 'prompt_s': round(sum(ms for ms, _ in prompts) / 1000, 1),
            'reply_tokens': sum(n for _, n in replies), 'reply_s': round(sum(ms for ms, _ in replies) / 1000, 1),
            'largest_context': max(map(int, RELEASE.findall(log)), default=0)}


def benchmark(args):
    if args.output.exists():
        raise ValueError('Output already exists; choose a new --output filename.')
    args.work.mkdir(parents=True)  # An existing directory may hold earlier work.
    work = args.work.resolve()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    model = next(iter(config['models']))
    args.port = config['port']
    home = work / 'home'
    (work / 'tmp').mkdir()
    home.mkdir()
    env = {'PATH': ':'.join((str(Path(sys.executable).parent), '/opt/homebrew/bin', '/usr/bin', '/bin', '/usr/sbin', '/sbin')),
           'HOME': str(home), 'TMPDIR': str(work / 'tmp'), 'LANG': 'en_US.UTF-8', 'TERM': 'dumb',
           'PYTHONDONTWRITEBYTECODE': '1', 'MOESHIFT_URL': f'http://127.0.0.1:{args.port}/v1', 'MOESHIFT_MODEL': model}
    hide = [Path.home() / name for name in SECRETS] + [TASKS]
    report = {'agent': args.name, 'model': model, 'time_limit_s': args.timeout,
              'binary_sha256': hashlib.sha256(Path(args.binary).read_bytes()).hexdigest(), 'tasks': {}}
    log_path = work / 'server.log'
    with log_path.open('w') as log, server(args, stdout=log, stderr=subprocess.STDOUT):
        warmup = {'model': model, 'max_tokens': 16, 'messages': [{'role': 'user', 'content': 'Say hello.'}]}
        request(args.port, '/v1/chat/completions', json.dumps(warmup))
        for name in args.tasks:
            directory = work / name
            shutil.copytree(TASKS / name / 'files', directory)
            start = log_path.stat().st_size
            began = time.monotonic()
            with (work / f'{name}.out').open('wb') as output:
                status = call(sandbox(work, args.port, hide) + args.command, cwd=directory, env=env, output=output,
                              text=(TASKS / name / 'prompt.txt').read_text(encoding='utf-8'), timeout=args.timeout)
            wall = time.monotonic() - began
            with (work / f'{name}.check').open('wb') as output:
                # The check runs code the model wrote, so it stays in the sandbox too.
                check = call(sandbox(work, args.port, hide[:-1]) + [sys.executable, '-B', str(TASKS / name / 'check.py')],
                             cwd=directory, env={**env, 'PYTHONPATH': str(directory)}, text='', output=output, timeout=120)
            with log_path.open('rb') as lines:
                lines.seek(start)
                measured = usage(lines.read().decode(errors='replace'))
            report['tasks'][name] = {'passed': check == 0, 'timed_out': status is None, 'agent_status': status,
                                     'wall_s': round(wall, 1), **measured}
            print(name, json.dumps(report['tasks'][name]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


def main():
    names = sorted(path.parent.name for path in TASKS.glob('*/check.py'))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--binary', default='./build/bin/moeshift')
    parser.add_argument('--config', required=True, help='MoEShift JSON configuration; its first model is used')
    parser.add_argument('--name', required=True, help='Agent name for the report')
    parser.add_argument('--work', type=Path, required=True, help='New directory for task copies and logs')
    parser.add_argument('--output', type=Path, required=True, help='New JSON report')
    parser.add_argument('--timeout', type=int, default=900, help='Seconds per task (default: 900)')
    parser.add_argument('--tasks', nargs='+', choices=names, default=names)
    parser.add_argument('command', nargs='+', help='Agent command, after --')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('Requires macOS')

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        benchmark(args)
    except KeyboardInterrupt:
        sys.exit('Interrupted; no report was written.')
    except (OSError, ValueError, http.client.HTTPException) as error:
        sys.exit(f'Failed: {error}')


if __name__ == '__main__':
    main()

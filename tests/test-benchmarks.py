#!/usr/bin/env python3
"""Benchmark runner checks with a local fake Lode process; no model needed."""

import hashlib
import http.server
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'benchmarks/run.py'


def fake_server():
    args = sys.argv
    config = json.loads(Path(args[args.index('--config') + 1]).read_text())
    port = int(args[args.index('--port') + 1])
    calls = 0

    def event(value):
        with open(config['events'], 'a') as output:
            output.write(json.dumps(value) + '\n')

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            nonlocal calls
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls += 1
            event({'request': body, 'call': calls})
            if config.get('mode') == 'slow':
                time.sleep(60)
            if config.get('mode') == 'http-error':
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'/Users/private-user/secret-model')
                return
            timings = dict(cache_n=0, prompt_n=60, prompt_ms=100 * calls,
                           prompt_per_second=600 / calls, predicted_n=512,
                           predicted_ms=1000 * calls, predicted_per_second=512 / calls)
            if config.get('mode') == 'early-stop':
                timings['predicted_n'] = 64
            if config.get('mode') == 'cached' or (config.get('mode') == 'turns' and calls > 1):
                timings['cache_n'] = 5
            if config.get('mode') == 'invalid':
                timings['predicted_per_second'] = None
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({
                'timings': timings, 'usage': {'prompt_tokens': 60, 'completion_tokens': timings['predicted_n']},
                'choices': [{'finish_reason': 'stop' if config.get('mode') == 'early-stop' else 'length', 'message': {'content': 'private-user'}}],
                'system_fingerprint': '/Users/private-user/build',
            }).encode())

    def stop(*_):
        event({'stopped': os.getpid()})
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    event({'started': os.getpid()})
    if config.get('mode') == 'exit':
        return
    with http.server.HTTPServer(('127.0.0.1', port), Handler) as server:
        if config.get('worker'):
            print('worker ready', flush=True)
            with subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)']):
                server.serve_forever(poll_interval=0.05)
        else:
            server.serve_forever(poll_interval=0.05)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='benchmark test ')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.events = self.directory / 'events.jsonl'
        self.config = self.directory / 'config.json'
        self.config.write_text(json.dumps({'events': str(self.events)}))
        self.binary = self.directory / 'fake lode-server'
        self.binary.write_text(
            f'#!{sys.executable}\nimport runpy, sys\nsys.argv.insert(1, "--fake-server")\n'
            f'runpy.run_path({str(Path(__file__).resolve())!r}, run_name="__main__")\n')
        self.binary.chmod(0o755)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        self.output = self.directory / 'report.json'

    def command(self):
        return [sys.executable, str(RUNNER), '--binary', str(self.binary),
                '--config', str(self.config), '--port', str(self.port), '--output', str(self.output)]

    def run_benchmark(self):
        return subprocess.run(self.command(), capture_output=True, text=True, timeout=20)

    def read_events(self):
        return [json.loads(line) for line in self.events.read_text().splitlines()]

    @unittest.skipUnless(sys.platform == 'darwin', 'macOS process accounting')
    def test_qwen4_memory(self):
        for mode in ('ok', 'cached', 'early-stop'):
            with self.subTest(mode=mode):
                self.config.write_text(json.dumps({'events': str(self.events), 'worker': True, 'mode': mode}))
                command = [sys.executable, str(ROOT / 'benchmarks/qwen4-memory.py'),
                           '--binary', str(self.binary), '--config', str(self.config),
                           '--port', str(self.port), '--model', 'test-qwen4']
                result = subprocess.run(command, capture_output=True, text=True, timeout=20)
                self.assertIn('stopped', self.read_events()[-1])
                if mode != 'ok':
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, '')
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertNotIn('private-user', result.stdout)
                self.assertGreater(report['worker_peak_physical_footprint_bytes'], 0)
                self.assertEqual(report['generated_tokens'], 512)
                self.assertEqual(report['decode_tokens_per_second'], 512)
                self.assertEqual(report['prefill_tokens_per_second'], 600)
                expected = json.loads((ROOT / 'benchmarks/long.json').read_text())
                expected['model'] = 'test-qwen4'
                self.assertEqual([e['request'] for e in self.read_events() if 'request' in e], [expected])

    @unittest.skipUnless(sys.platform == 'darwin', 'macOS process accounting')
    def test_qwen4_sustained_and_reference(self):
        self.config.write_text(json.dumps({'events': str(self.events), 'worker': True}))
        command = [sys.executable, str(ROOT / 'benchmarks/qwen4-memory.py'),
                   '--binary', str(self.binary), '--config', str(self.config),
                   '--port', str(self.port), '--prompt', 'short', '--expect-sha256']
        digest = hashlib.sha256(b'private-user').hexdigest()
        result = subprocess.run(command + [digest, '--runs', '3'], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['warmup']['response_sha256'], digest)
        self.assertEqual(len(report['runs']), 3)
        self.assertEqual(report['median']['prefill_tokens_per_second'], 200)
        self.assertEqual(report['median']['decode_tokens_per_second'], 512/3)
        self.assertGreaterEqual(report['worker_peak_physical_footprint_bytes'],
                                report['warmup']['worker_peak_physical_footprint_bytes'])
        self.assertNotIn('private-user', result.stdout)
        failed = subprocess.run(command + ['0'*64, '--checkpoints'], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('Unexpected response SHA-256', failed.stderr)
        requests = [e['request'] for e in self.read_events() if 'request' in e]
        self.assertEqual([r['cache_prompt'] for r in requests], [False]*4 + [True])
        self.assertEqual(requests[0]['messages'], json.loads((ROOT / 'benchmarks/short.json').read_text())['messages'])

        repeated = subprocess.run(command + [digest, '--prompt-copies', '4'], capture_output=True, text=True, timeout=20)
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        message = requests[0]['messages'][0]
        request = [e['request'] for e in self.read_events() if 'request' in e][-1]
        self.assertEqual(request['messages'], [dict(message, content='\n\n'.join([message['content']] * 4))])
        self.assertFalse(request['cache_prompt'])

    @unittest.skipUnless(sys.platform == 'darwin', 'macOS process accounting')
    def test_qwen4_128k(self):
        model = {'args': {'model': str(self.directory / 'model.gguf'), 'moe-experts': str(self.directory),
                          'ctx-size': 131072, 'cache-type-k': 'q8_0'},
                 'env': {'LLAMA_MOE_PROTECTED_SLOTS': 60, 'PRIVATE': str(self.directory)}}
        log = self.directory / 'logs/server.log'
        command = [sys.executable, str(ROOT / 'benchmarks/qwen4-128k.py'), '--binary', str(self.binary),
                   '--config', str(self.config), '--output', str(self.output), '--server-log', str(log)]
        for mode, arguments in (('ok', ['--copies', '2']), ('ok', []), ('cached', ['--prompt-tokens', '60'])):
            with self.subTest(mode=mode, arguments=arguments):
                self.config.write_text(json.dumps({'events': str(self.events), 'worker': True, 'mode': mode,
                                                   'port': self.port, 'models': {'test-qwen4': model}}))
                result = subprocess.run(command + arguments, capture_output=True, text=True, timeout=20)
                self.assertIn('stopped', self.read_events()[-1])
                if not arguments or mode != 'ok':
                    # The fake server reports 60 prompt tokens, not the 127,051 of the default prompt.
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('uncached prompt tokens', result.stderr)
                    self.assertFalse(self.output.exists())
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(log.read_text(), 'worker ready\n')
                text = self.output.read_text()
                self.assertEqual(result.stdout, text)
                self.assertNotIn('private-user', text)
                self.assertNotIn(str(self.directory), text)
                report = json.loads(text)
                self.assertEqual(report['config_args'], {'ctx-size': 131072, 'cache-type-k': 'q8_0'})
                self.assertEqual(report['config_env'], {'LLAMA_MOE_PROTECTED_SLOTS': 60})
                self.assertEqual((report['context_window'], report['model']), (131072, 'test-qwen4'))
                self.assertEqual(report['timings']['predicted_per_second'], 512)
                self.assertEqual(report['response_sha256'], hashlib.sha256(b'private-user').hexdigest())
                self.assertEqual(set(report['process_memory']), {'router', 'worker'})
                self.assertEqual(report['sum_lifetime_peak_footprints_bytes'],
                                 sum(p['peak'] for p in report['process_memory'].values()))
                self.assertGreater(report['peak_sampled_physical_footprint_bytes'], 0)
                self.assertIsInstance(report['dirty'], bool)
                expected = json.loads((ROOT / 'benchmarks/long.json').read_text())
                expected['model'] = 'test-qwen4'
                expected['messages'][0]['content'] = '\n\n'.join([expected['messages'][0]['content']] * 2)
                self.assertEqual([e['request'] for e in self.read_events() if 'request' in e], [expected])
                self.output.unlink()

    def test_qwen4_128k_follow_ups(self):
        model = {'args': {'model': str(self.directory / 'model.gguf'), 'ctx-size': 131072}}
        command = [sys.executable, str(ROOT / 'benchmarks/qwen4-128k.py'), '--binary', str(self.binary),
                   '--config', str(self.config), '--output', str(self.output),
                   '--server-log', str(self.directory / 'server.log'), '--copies', '2',
                   '--follow-ups', '2', '--follow-up-tokens', '512']
        for mode in ('ok', 'turns'):
            with self.subTest(mode=mode):
                self.events.unlink(missing_ok=True)
                self.config.write_text(json.dumps({'events': str(self.events), 'worker': True, 'mode': mode,
                                                   'port': self.port, 'models': {'test-qwen4': model}}))
                result = subprocess.run(command, capture_output=True, text=True, timeout=20)
                self.assertIn('stopped', self.read_events()[-1])
                if mode == 'ok':
                    # The fake server reports no cached prefix on later turns.
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('cached prefix', result.stderr)
                    self.assertFalse(self.output.exists())
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                text = self.output.read_text()
                self.assertNotIn('private-user', text)
                report = json.loads(text)
                self.assertEqual(report['timings']['cache_n'], 0)
                self.assertEqual([turn['timings']['cache_n'] for turn in report['follow_ups']], [5, 5])
                self.assertEqual([turn['timings']['prompt_ms'] for turn in report['follow_ups']], [200, 300])
                for turn in report['follow_ups']:
                    self.assertEqual(set(turn), {'timings', 'finish_reason', 'response_sha256'})
                    self.assertEqual(turn['response_sha256'], hashlib.sha256(b'private-user').hexdigest())
                requests = [e['request'] for e in self.read_events() if 'request' in e]
                self.assertEqual([len(r['messages']) for r in requests], [1, 3, 5])
                self.assertTrue(all(r['cache_prompt'] for r in requests))
                self.assertEqual([r['messages'][-2]['content'] for r in requests[1:]], ['private-user'] * 2)
                first = json.loads((ROOT / 'benchmarks/long.json').read_text())['messages'][0]['content']
                self.assertEqual(requests[2]['messages'][-1]['content'],
                                 'Check this excerpt against your checklist:\n\n' + first[:6000])
        # Paste sizes are used in turn: the pastes are the second and the fifth follow-up.
        self.events.unlink()
        self.output.unlink()
        result = subprocess.run(command[:-4] + ['--follow-ups', '5', '--follow-up-tokens', '512', '--paste-chars', '300,1200'],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        requests = [e['request'] for e in self.read_events() if 'request' in e]
        self.assertEqual([len(r['messages'][-1]['content']) for r in requests[1:]],
                         [len(first[:n]) + 44 if n else size for n, size in ((0, 52), (300, 0), (0, 39), (0, 52), (1200, 0))])
        result = subprocess.run(command + ['--paste-chars', '300,0'], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--paste-chars', result.stderr)

    def test_sequence_medians_and_privacy(self):
        result = self.run_benchmark()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text())
        self.assertEqual(set(report), {'schema_version', 'protocol', 'benchmarks'})
        self.assertNotIn('private-user', self.output.read_text())
        self.assertNotIn(str(self.directory), self.output.read_text())
        self.assertEqual([item['name'] for item in report['benchmarks']], ['short', 'long'])
        for item in report['benchmarks']:
            self.assertEqual(len(item['runs']), 3)
            self.assertEqual(item['warmup']['timings']['prompt_ms'], 100)
            self.assertEqual(item['median']['prompt_ms'], 300)
            self.assertEqual(item['median']['predicted_ms'], 3000)
            self.assertEqual(item['median']['inference_ms'], 3300)
            self.assertEqual(len(item['payload_sha256']), 64)
        events = self.read_events()
        self.assertEqual(len([e for e in events if 'started' in e]), 2)
        self.assertEqual(len([e for e in events if 'stopped' in e]), 2)
        requests = [e['request'] for e in events if 'request' in e]
        self.assertEqual(len(requests), 8)
        for index, name in enumerate(('short', 'long')):
            payload = json.loads((ROOT / f'benchmarks/{name}.json').read_text())
            self.assertEqual(requests[index * 4:(index + 1) * 4], [payload] * 4)
            self.assertEqual(payload['max_tokens'], 512)
            self.assertFalse(payload['cache_prompt'])
            self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])

    def test_failures_stop_owned_server_without_uploading_errors(self):
        for mode in ('http-error', 'cached', 'invalid'):
            with self.subTest(mode=mode):
                self.config.write_text(json.dumps({'events': str(self.events), 'mode': mode}))
                result = self.run_benchmark()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.output.exists())
                self.assertNotIn('private-user', result.stderr)
                self.assertIn('stopped', self.read_events()[-1])

    def test_occupied_port_is_untouched(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', self.port))
            sock.listen()
            result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.events.exists())
        self.assertFalse(self.output.exists())

    def test_early_completion_keeps_actual_counts(self):
        self.config.write_text(json.dumps({'events': str(self.events), 'mode': 'early-stop'}))
        result = self.run_benchmark()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text())
        for benchmark in report['benchmarks']:
            for run in [benchmark['warmup']] + benchmark['runs']:
                self.assertEqual(run['usage']['completion_tokens'], 64)
                self.assertEqual(run['timings']['predicted_n'], 64)
                self.assertEqual(run['finish_reason'], 'stop')

    def test_gpu_time_summary(self):
        line = '[lode-server] gpu-time: rows={} buffers=42 busy={:.3f} idle={:.3f} read={:.3f} ms\n'
        end = '0.05.711.938 I [lode-server] slot print_timing: id  0 | task 0 |       total time =    2584.53 ms /    42 tokens\n'
        log = self.directory / 'server.log'
        # Two requests. The second starts with a slow pass and holds a three-row verification pass.
        log.write_text(line.format(1, 50, 10, 8) + line.format(1, 54, 14, 12) + end + end +
                       line.format(1, 90, 40, 39) + line.format(3, 120, 30, 29) +
                       line.format(1, 56, 12, 10) + line.format(1, 58, 16, 14) + end)
        command = [sys.executable, str(ROOT / 'benchmarks/gpu-time.py'), str(log)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [' '.join(row.split()) for row in result.stdout.splitlines()]
        self.assertEqual(rows, [
            'request 1: 2 passes busy 52.000 ms (standard error 2.000) idle 12.000 ms of which read 10.000 ms',
            'request 3: 3 passes busy 68.000 ms (standard error 11.015) idle 22.667 ms of which read 21.000 ms',
            'all requests: 5 passes busy 61.600 ms (standard error 7.222) idle 18.400 ms of which read 16.600 ms'])
        result = subprocess.run(command + ['--skip', '1'], capture_output=True, text=True, timeout=20)
        self.assertIn('request 3: 2 passes busy 57.000 ms', ' '.join(result.stdout.split()))
        result = subprocess.run(command + ['--rows', '3'], capture_output=True, text=True, timeout=20)
        self.assertIn('all requests: 1 passes busy 120.000 ms', ' '.join(result.stdout.split()))
        log.write_text(end)
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('LLAMA_GPU_TIME', result.stderr)

    def test_early_server_exit_fails_without_report(self):
        self.config.write_text(json.dumps({'events': str(self.events), 'mode': 'exit'}))
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exited before becoming ready', result.stderr)
        self.assertFalse(self.output.exists())

    def test_interrupt_stops_server_without_report(self):
        self.config.write_text(json.dumps({'events': str(self.events), 'mode': 'slow'}))
        process = subprocess.Popen(self.command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 10
            while not self.events.exists() or not any('request' in e for e in self.read_events()):
                self.assertLess(time.monotonic(), deadline, 'Runner did not send a request')
                time.sleep(0.05)
            process.send_signal(signal.SIGINT)
            _, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 130, stderr)
            self.assertIn('stopped', self.read_events()[-1])
            self.assertFalse(self.output.exists())
        finally:
            if process.poll() is None:
                process.terminate()
                process.communicate(timeout=15)

    def test_existing_output_is_not_overwritten(self):
        self.output.write_text('keep this')
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_text(), 'keep this')
        self.assertFalse(self.events.exists())


if __name__ == '__main__':
    if '--fake-server' in sys.argv:
        fake_server()
    else:
        unittest.main()

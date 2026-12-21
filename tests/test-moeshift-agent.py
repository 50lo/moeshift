#!/usr/bin/env python3
"""Coding agent checks against a scripted local server; no model needed.

Usage: test-moeshift-agent.py build/bin/moeshift-agent"""

import http.server
import json
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

AGENT = Path(sys.argv.pop(1) if len(sys.argv) > 1 else 'build/bin/moeshift-agent').resolve()

FAKE_SERVER = '''#!{python}
import http.server, json, os, sys
from pathlib import Path
config = json.loads(Path(sys.argv[sys.argv.index('--config') + 1]).read_text())
Path('server.pid').write_text(str(os.getpid()))
class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def end_headers(self):
        self.send_header('Connection', 'close')
        super().end_headers()
    def log_message(self, *_):
        pass
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200)
        self.end_headers()
        event = {{'choices': [{{'delta': {{'content': 'started'}}, 'finish_reason': 'stop'}}]}}
        self.wfile.write(b'data: ' + json.dumps(event).encode() + b'\\n\\ndata: [DONE]\\n\\n')
http.server.HTTPServer(('127.0.0.1', config['port']), Handler).serve_forever()
'''


def call(name, _cut=None, **arguments):
    """A reply with one tool call, its arguments split over two events as a real stream does."""
    text = json.dumps(arguments)[:_cut]
    start = {'index': 0, 'id': 'call_1', 'type': 'function', 'function': {'name': name, 'arguments': text[:5]}}
    rest = {'index': 0, 'function': {'arguments': text[5:]}}
    return [{'reasoning_content': 'hm'}, {'tool_calls': [start]}, {'tool_calls': [rest]}], 'length' if _cut else 'tool_calls'


def say(text):
    return [{'content': text}], 'stop'


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.directory)
        self.work = self.directory / 'work'
        self.work.mkdir()
        self.replies, self.requests = [], []
        test = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'  # Answers the client's Expect: 100-continue without a delay.

            def end_headers(self):
                self.send_header('Connection', 'close')
                super().end_headers()

            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                test.requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                reply = test.replies.pop(0)
                if isinstance(reply, int):
                    self.send_response(reply)
                    self.end_headers()
                    self.wfile.write(b'{"error": {"message": "broken"}}')
                    return
                self.send_response(200)
                self.end_headers()
                if reply == 'hang':
                    # A long prompt: nothing arrives until the client gives up.
                    test.hung.set()
                    select.select([self.connection], [], [], 20)
                    test.released.set()
                    return
                deltas, finish = reply
                timings = {'cache_n': 100, 'prompt_n': 10, 'prompt_ms': 1, 'predicted_n': 5, 'predicted_ms': 1}
                events = [{'choices': [{'delta': delta, 'finish_reason': None}]} for delta in deltas]
                events += [{'choices': [{'delta': {}, 'finish_reason': finish}], 'timings': {**timings, **test.timings}}]
                for event in events:
                    self.wfile.write(b'data: ' + json.dumps(event).encode() + b'\n\n')
                self.wfile.write(b'data: [DONE]\n\n')

        self.hung, self.released, self.timings = threading.Event(), threading.Event(), {}
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.config = self.write_config(self.server.server_port)

    def write_config(self, port):
        path = self.directory / 'config.json'
        path.write_text(json.dumps({'host': '127.0.0.1', 'port': port,
                                    'models': {'m': {'args': {'alias': 'm', 'ctx-size': 131072}}}}))
        return str(path)

    def run_agent(self, *replies, args=(), agent=AGENT):
        self.replies[:] = replies
        return subprocess.run([str(agent), '--config', self.config, *args], cwd=self.work, input='do it',
                              capture_output=True, text=True, timeout=30)

    def tool_result(self, request=1):
        return self.requests[request]['messages'][-1]['content']

    def test_history_only_grows(self):
        (self.work / 'a.txt').write_text('one\ntwo\n')
        result = self.run_agent(call('read', path='a.txt'), call('edit', path='a.txt', old='two', new='three'), say('done'))
        self.assertEqual((result.returncode, result.stdout), (0, 'done\n'), result.stderr)
        self.assertEqual((self.work / 'a.txt').read_text(), 'one\nthree\n')
        first, second, third = self.requests
        self.assertEqual(second['messages'][:len(first['messages'])], first['messages'])
        self.assertEqual(third['messages'][:len(second['messages'])], second['messages'])
        self.assertEqual(json.dumps(first['tools']), json.dumps(third['tools']))
        assistant, tool = second['messages'][-2:]
        self.assertEqual(assistant['reasoning_content'], 'hm')
        # The exact text the model wrote goes back, so that it matches the cached tokens.
        self.assertEqual(assistant['tool_calls'][0]['function']['arguments'], '{"path": "a.txt"}')
        self.assertEqual((tool['tool_call_id'], tool['content']), ('call_1', 'one\ntwo\n'))

    def test_project_instructions(self):
        (self.work / 'AGENTS.md').write_text('Use tabs.')
        self.run_agent(say('ok'))
        self.assertIn('Use tabs.', self.requests[0]['messages'][0]['content'])

    def test_read_range(self):
        (self.work / 'long.txt').write_text(''.join(f'line {n}\n' for n in range(1, 501)))
        self.run_agent(call('read', path='long.txt'), call('read', path='long.txt', offset='499', limit=5),
                       call('read', path='long.txt', offset=900), say('ok'))
        self.assertTrue(self.tool_result(1).startswith('line 1\n'))
        self.assertTrue(self.tool_result(1).endswith('line 200\n[lines 1-200 of 500]'))
        self.assertEqual(self.tool_result(2), 'line 499\nline 500\n[lines 499-500 of 500]')
        self.assertIn('has only 500 lines', self.tool_result(3))

    def test_search(self):
        (self.work / 'a.py').write_text('def f():\n    pass\n')
        self.run_agent(call('search', pattern='def [a-z]+'), call('search', pattern='nothing', path='a.py'), say('ok'))
        self.assertEqual(self.tool_result(1), 'a.py:1:def f():\n')
        self.assertEqual(self.tool_result(2), 'no matches')

    def test_edit_needs_one_match(self):
        (self.work / 'a.txt').write_text('x\nx\n')
        self.run_agent(call('edit', path='a.txt', old='x', new='y'), call('edit', path='a.txt', old='z', new='y'), say('ok'))
        self.assertIn('more than once', self.tool_result(1))
        self.assertIn('not found', self.tool_result(2))
        self.assertEqual((self.work / 'a.txt').read_text(), 'x\nx\n')

    def test_writes_stay_in_the_directory(self):
        os.symlink(self.directory, self.work / 'link')
        self.run_agent(call('write', path='../out.txt', content='x'), call('write', path='link/out.txt', content='x'),
                       call('write', path='new/in.txt', content='x'), say('ok'))
        self.assertIn('outside the working directory', self.tool_result(1))
        self.assertIn('outside the working directory', self.tool_result(2))
        self.assertEqual(self.tool_result(3), 'ok')
        self.assertFalse((self.directory / 'out.txt').exists())
        self.assertEqual((self.work / 'new/in.txt').read_text(), 'x')

    def test_bash_needs_permission(self):
        self.run_agent(call('bash', command='touch made'), say('ok'))
        self.assertIn('--yes', self.tool_result())
        self.assertFalse((self.work / 'made').exists())

    def test_bash(self):
        started = time.monotonic()
        self.run_agent(call('bash', command='echo out; echo err >&2; exit 3'), call('bash', command='sleep 60 & echo $!'),
                       call('bash', command='sleep 60', timeout=1), call('bash', command='yes | head -c 3000000'),
                       say('ok'), args=['--yes'])
        self.assertLess(time.monotonic() - started, 15)
        self.assertEqual(self.tool_result(1), 'out\nerr\n\n[exit status 3]')
        with self.assertRaises(ProcessLookupError):
            os.kill(int(self.tool_result(2)), 0)
        self.assertIn('stopped after 1 s', self.tool_result(3))
        self.assertLess(len(self.tool_result(4)), 9000)

    def test_cut_off_call_is_left_out(self):
        result = self.run_agent(call('write', _cut=20, path='a.txt', content='x' * 50), say('ok'))
        self.assertEqual(result.returncode, 0)
        self.assertFalse((self.work / 'a.txt').exists())
        kept, notice = self.requests[1]['messages'][-2:]
        self.assertNotIn('tool_calls', kept)
        self.assertIn('cut off', notice['content'])

    def test_server_error(self):
        result = self.run_agent(500)
        self.assertEqual(result.returncode, 1)
        self.assertIn('HTTP 500: broken', result.stderr)

    def test_full_context(self):
        self.timings = {'cache_n': 130000}
        result = self.run_agent(call('read', path='missing'))
        self.assertEqual((result.returncode, len(self.requests)), (1, 1))
        self.assertIn('context is full', result.stderr)

    def test_192k_context_limit(self):
        config = Path(self.config)
        settings = json.loads(config.read_text())
        settings['models']['m']['args']['ctx-size'] = 200000
        config.write_text(json.dumps(settings))
        self.timings = {'cache_n': 160000}
        result = self.run_agent(call('read', path='missing'), say('ok'))
        self.assertEqual((result.returncode, len(self.requests)), (0, 2))

        self.requests.clear()
        self.timings = {'cache_n': 195000}
        result = self.run_agent(call('read', path='missing'))
        self.assertEqual((result.returncode, len(self.requests)), (1, 1))
        self.assertIn('context is full', result.stderr)

    def test_starts_and_stops_the_server(self):
        bin_dir = self.directory / 'bin'
        bin_dir.mkdir()
        agent = shutil.copy(AGENT, bin_dir)
        (bin_dir / 'moeshift').write_text(FAKE_SERVER.format(python=sys.executable))
        (bin_dir / 'moeshift').chmod(0o755)
        self.server.shutdown()
        self.server.server_close()
        result = self.run_agent(agent=agent)
        self.assertEqual((result.returncode, result.stdout), (0, 'started\n'), result.stderr)
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.work / 'server.pid').read_text()), 0)

    def test_terminal(self):
        pid, terminal = pty.fork()
        if pid == 0:
            os.chdir(self.work)
            os.execv(AGENT, [str(AGENT), '--config', self.config])
        seen, changed = '', threading.Condition()

        def read_terminal():
            # Always keep reading: the agent blocks in tcsetattr while its output is unread.
            nonlocal seen
            while True:
                try:
                    data = os.read(terminal, 4096)
                except OSError:
                    return
                if not data:
                    return
                with changed:
                    seen += data.decode(errors='replace')
                    changed.notify()

        def wait_for(text):
            nonlocal seen
            with changed:
                self.assertTrue(changed.wait_for(lambda: text in seen, 10), f'{text!r} not in {seen!r}')
                seen = seen[seen.index(text) + len(text):]

        def type_line(text):
            wait_for('> ')
            os.write(terminal, text)

        threading.Thread(target=read_terminal, daemon=True).start()
        bash = call('bash', command='echo made > made')
        self.replies[:] = ['hang', bash, bash, say('finished')]
        type_line(b'first\r')
        self.assertTrue(self.hung.wait(10))
        os.write(terminal, b'\x03')  # Ctrl-C during a long prompt
        wait_for('[stopped]')
        self.assertTrue(self.released.wait(10), 'the request was not cancelled')
        type_line(b'second\r')
        wait_for('run it?')
        os.write(terminal, b'\x03')  # Ctrl-C at the question
        wait_for('[stopped]')
        self.assertFalse((self.work / 'made').exists())
        type_line(b'third\r')
        wait_for('run it?')
        os.write(terminal, b'y\r')
        wait_for('finished')
        self.assertTrue((self.work / 'made').exists())
        self.assertIn('not allow', self.requests[2]['messages'][-2]['content'])
        type_line(b'/quit\r')
        deadline = time.monotonic() + 10
        while (done := os.waitpid(pid, os.WNOHANG))[0] == 0:
            if time.monotonic() > deadline:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                self.fail('the agent did not quit')
            time.sleep(0.05)
        self.assertEqual(os.waitstatus_to_exitcode(done[1]), 0)


if __name__ == '__main__':
    unittest.main()

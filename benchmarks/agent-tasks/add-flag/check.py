import json
from pathlib import Path
import subprocess
import sys

Path('b file.txt').write_text('one "two"\n\nthree', encoding='utf-8')


def run(script, *args):
    return subprocess.run([sys.executable, '-B', str(script), *args], capture_output=True, text=True, timeout=20)


original = Path(__file__).parent / 'files/count.py'
for args in (['notes.txt'], ['notes.txt', 'b file.txt'], ['notes.txt', 'missing.txt']):
    before, after = run(original, *args), run('count.py', *args)
    assert (before.stdout, before.returncode) == (after.stdout, after.returncode), f'plain output changed for {args}'
notes = {'file': 'notes.txt', 'lines': 2, 'words': 5, 'chars': 28}
other = {'file': 'b file.txt', 'lines': 3, 'words': 3, 'chars': 16}
one = run('count.py', '--json', 'notes.txt')
assert json.loads(one.stdout) == [notes], one.stdout + one.stderr
two = run('count.py', '--json', 'b file.txt', 'notes.txt')
assert json.loads(two.stdout) == [other, notes], two.stdout + two.stderr
partial = run('count.py', '--json', 'missing.txt', 'notes.txt')
assert json.loads(partial.stdout) == [notes] and partial.returncode == 1, 'unreadable file with --json'
assert '--json' in Path('README.md').read_text(encoding='utf-8'), 'README.md does not mention --json'

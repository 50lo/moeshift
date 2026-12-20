import json
import os
from pathlib import Path
import re
import subprocess
import sys

import app
import app.config
import app.server

files = [path for path in Path('.').rglob('*') if path.suffix in ('.py', '.md')]
text = {str(path): path.read_text(encoding='utf-8') for path in files}
left = [name for name, body in text.items() if re.search(r'\bload_cfg\b', body)]
assert not left, f'old name left in {left}'
assert not hasattr(app, 'load_cfg') and not hasattr(app.config, 'load_cfg'), 'old name still defined'
assert app.load_config is app.config.load_config and 'load_config' in app.__all__
assert 'APP_LOAD_CFG' in text['README.md'] and 'load_config' in text['README.md'], 'README.md'
Path('check.json').write_text(json.dumps({'port': 7}), encoding='utf-8')
os.environ['APP_LOAD_CFG'] = 'check.json'
assert app.server.address() == 'http://127.0.0.1:7', 'APP_LOAD_CFG no longer works'
command = [sys.executable, '-B', '-m', 'app.cli', 'check.json']
assert 'port=7' in subprocess.run(command, capture_output=True, text=True, timeout=20).stdout, 'app.cli'
tests = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', 'tests', '-t', '.'],
                       capture_output=True, text=True, timeout=60)
assert tests.returncode == 0 and 'Ran 4 tests' in tests.stderr, tests.stderr

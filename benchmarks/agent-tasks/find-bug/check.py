import datetime
import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import report

spec = importlib.util.spec_from_file_location('original', Path(__file__).parent / 'files/report.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def output(module, *args):
    with redirect_stdout(io.StringIO()) as text:
        assert module.main(['sales.csv', *args]) == 0
    return text.getvalue()


for month in range(1, 13):
    sale = SimpleNamespace(date=datetime.date(2025, month, 15))
    assert report.GROUPS['quarter'](sale) == f'2025 Q{(month + 2) // 3}', f'month {month}'
rows = [line.split()[:2] for line in output(report, '--by', 'quarter').splitlines()[1:-1]]
assert rows == [['2025', f'Q{n}'] for n in (1, 2, 3, 4)], rows
assert sorted(report.GROUPS) == sorted(original.GROUPS)
for group in original.GROUPS:
    if group != 'quarter':
        for extra in ([], ['--csv'], ['--sort', 'amount', '--limit', '2'], ['--no-refunds']):
            assert output(report, '--by', group, *extra) == output(original, '--by', group, *extra), f'{group} {extra}'

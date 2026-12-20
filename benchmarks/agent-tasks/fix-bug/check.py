from pathlib import Path

from intervals import merge, subtract, total_length

original = Path(__file__).parent / 'files/test_intervals.py'
assert Path('test_intervals.py').read_bytes() == original.read_bytes(), 'the tests were changed'
assert merge([(0, 10), (2, 5)]) == [(0, 10)], 'contained interval'
assert merge([(5, 8), (0, 3), (3, 5)]) == [(0, 8)], 'touching intervals in any order'
assert merge([(0, 2), (4, 6), (1, 1)]) == [(0, 2), (4, 6)], 'separate and empty intervals'
assert total_length([(0, 10), (2, 5), (9, 12)]) == 12
assert subtract((0, 10), [(1, 8), (2, 4)]) == [(0, 1), (8, 10)]
assert subtract((3, 6), [(0, 9)]) == []

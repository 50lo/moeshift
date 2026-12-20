from pathlib import Path
import subprocess
import sys

from ttl_cache import TTLCache

now = [0.0]


def clock():
    return now[0]


for size, ttl in ((0, 1), (-1, 1), (1, 0), (1, -2)):
    try:
        TTLCache(size, ttl)
    except ValueError:
        continue
    raise AssertionError(f'TTLCache({size}, {ttl}) did not raise ValueError')
cache = TTLCache(2, 10, clock=clock)
cache.set('a', 1)
assert cache.get('a') == 1 and cache.get('x') is None and cache.get('x', 5) == 5
cache.set('none', None)
assert cache.get('none', 7) is None, 'a stored None is a value'
cache.delete('none')
now[0] = 9.5
assert cache.get('a') == 1 and len(cache) == 1
now[0] = 10.0
assert cache.get('a', 'gone') == 'gone' and len(cache) == 0, 'expires at exactly ttl, reads do not extend'
assert cache.delete('a') is False, 'deleting an expired entry'
cache.set('a', 1)
cache.set('b', 2)
assert cache.get('a') == 1
cache.set('c', 3)
assert cache.get('b') is None and cache.get('a') == 1 and cache.get('c') == 3, 'evicts the least recently used'
cache.set('a', 4)
cache.set('d', 5)
assert cache.get('c') is None and cache.get('a') == 4, 'set counts as a use'
assert cache.delete('d') is True and cache.delete('d') is False and len(cache) == 1
cache = TTLCache(2, 10, clock=clock)
now[0] = 100.0
cache.set('old', 1)
now[0] = 105.0
cache.set('new', 2)
assert cache.get('old') == 1
now[0] = 111.0
cache.set('more', 3)
assert cache.get('new') == 2 and cache.get('more') == 3, 'drops expired entries before live ones'
now[0] = 112.0
cache.set('new', 6)
now[0] = 120.0
assert cache.get('new') == 6, 'set starts the lifetime again'
assert Path('test_ttl_cache.py').exists(), 'test_ttl_cache.py is missing'
tests = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'test_ttl_cache'], capture_output=True, text=True, timeout=60)
assert tests.returncode == 0 and 'Ran 0 tests' not in tests.stderr, tests.stderr

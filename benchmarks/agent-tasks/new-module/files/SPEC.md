# ttl_cache

`ttl_cache.py` provides one class, using only the standard library:

```python
TTLCache(maxsize, ttl, clock=time.monotonic)
```

- `maxsize` is the largest number of entries and `ttl` the lifetime of an
  entry in seconds. Either one below or equal to zero raises `ValueError`.
- `clock` is a function without arguments that returns the time in seconds.
  Tests pass their own, so never call `time` directly anywhere else.
- `set(key, value)` stores a value and starts its lifetime again, also for a
  key that is already present.
- `get(key, default=None)` returns the value, or the default when the key is
  missing or expired. An entry has expired once `ttl` seconds have passed,
  so it is already gone at exactly `ttl`. Reading does not extend a lifetime.
- When a new key would exceed `maxsize`, drop expired entries first. If the
  cache is still full, drop the least recently used entry. Both `get` (when it
  finds the key) and `set` count as a use.
- `delete(key)` returns whether a live entry was removed.
- `len(cache)` counts live entries only.

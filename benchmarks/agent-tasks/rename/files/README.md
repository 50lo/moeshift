# app

`app.load_cfg(path)` reads a JSON file and fills in defaults. Without a path
it reads the file named by the `APP_LOAD_CFG` environment variable.

```python
from app import load_cfg

print(load_cfg('settings.json')['port'])
```

Run the tests with `python3 -m unittest discover tests`.

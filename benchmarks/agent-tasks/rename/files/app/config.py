"""Settings file handling."""

import json
import os

DEFAULTS = {'host': '127.0.0.1', 'port': 8000, 'debug': False}


class ConfigError(ValueError):
    """Raised by load_cfg when the settings are not usable."""


def load_cfg(path=None):
    """Read settings from path, or from the file named by APP_LOAD_CFG."""
    path = path or os.environ.get('APP_LOAD_CFG')
    if not path:
        return dict(DEFAULTS)
    with open(path, encoding='utf-8') as source:
        values = json.load(source)
    if not isinstance(values, dict):
        raise ConfigError('load_cfg: expected a JSON object')
    unknown = sorted(set(values) - set(DEFAULTS))
    if unknown:
        raise ConfigError('load_cfg: unknown keys: ' + ', '.join(unknown))
    return {**DEFAULTS, **values}

import json
import os
import tempfile
import unittest
from unittest import mock

from app import ConfigError, load_cfg
from app.server import address


class ConfigTest(unittest.TestCase):
    def write(self, value):
        handle = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
        self.addCleanup(os.unlink, handle.name)
        with handle:
            json.dump(value, handle)
        return handle.name

    def test_defaults(self):
        with mock.patch.dict(os.environ, clear=True):
            self.assertEqual(load_cfg()['port'], 8000)

    def test_environment(self):
        with mock.patch.dict(os.environ, {'APP_LOAD_CFG': self.write({'port': 9})}):
            self.assertEqual(load_cfg()['port'], 9)

    def test_unknown_key(self):
        with self.assertRaisesRegex(ConfigError, 'load_cfg: unknown keys: prt'):
            load_cfg(self.write({'prt': 9}))

    def test_address(self):
        with mock.patch('app.config.load_cfg'):
            self.assertEqual(address(self.write({'port': 9})), 'http://127.0.0.1:9')


if __name__ == '__main__':
    unittest.main()

"""Print the effective settings."""

import sys

from . import config


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    settings = config.load_cfg(argv[0] if argv else None)
    for key in sorted(settings):
        print(f'{key}={settings[key]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

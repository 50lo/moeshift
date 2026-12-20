#!/usr/bin/env python3
"""Count lines, words and characters in text files."""

import argparse
import sys


def count(text):
    return len(text.splitlines()), len(text.split()), len(text)


def format_row(name, counts):
    return '{:>7} {:>7} {:>7}  {}'.format(*counts, name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', help='text files to read')
    args = parser.parse_args(argv)
    failed = False
    total = [0, 0, 0]
    for name in args.files:
        try:
            with open(name, encoding='utf-8') as source:
                counts = count(source.read())
        except OSError as error:
            print(f'count.py: {name}: {error.strerror}', file=sys.stderr)
            failed = True
            continue
        total = [a + b for a, b in zip(total, counts)]
        print(format_row(name, counts))
    if len(args.files) > 1:
        print(format_row('total', total))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())

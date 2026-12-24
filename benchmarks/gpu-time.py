#!/usr/bin/env python3
"""Summarise the GPU time per decode pass that a worker logs with env.LLAMA_GPU_TIME set to 1."""

import argparse
import re
import statistics
import sys

PASS = re.compile(r'gpu-time: rows=(\d+) buffers=\d+ busy=([\d.]+) idle=([\d.]+) read=([\d.]+) ms')


def requests(lines):
    """Yield the passes of each request: the server prints its total time when a request ends."""
    passes = []
    for line in lines:
        found = PASS.search(line)
        if found:
            passes.append((int(found[1]), float(found[2]), float(found[3]), float(found[4])))
        elif 'print_timing' in line and 'total time' in line:
            yield passes
            passes = []
    if passes:
        yield passes


def describe(passes):
    columns = list(zip(*passes))[1:]
    means = [statistics.fmean(c) for c in columns]
    # The standard error of mean busy time says how small a difference between two requests can be read.
    error = statistics.stdev(columns[0]) / len(passes) ** 0.5 if len(passes) > 1 else 0.0
    return (f'{len(passes):5d} passes  busy {means[0]:7.3f} ms (standard error {error:.3f})  '
            f'idle {means[1]:7.3f} ms  of which read {means[2]:7.3f} ms')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', help='server log of a run with env.LLAMA_GPU_TIME set to 1')
    parser.add_argument('--skip', type=int, default=0, help='passes to leave out at the start of each request')
    parser.add_argument('--rows', type=int, default=1, help='rows per pass to report (1 is a plain decode step)')
    args = parser.parse_args()
    with open(args.log, errors='replace') as log:
        groups = [[p for p in passes if p[0] == args.rows][args.skip:] for passes in requests(log)]
    if not any(groups):
        sys.exit('No gpu-time lines found. Set env.LLAMA_GPU_TIME to 1 in the model configuration.')
    for number, passes in enumerate(groups, 1):
        if passes:
            print(f'request {number:3d}: {describe(passes)}')
    print(f'all requests: {describe([p for passes in groups for p in passes])}')


if __name__ == '__main__':
    main()

"""Half-open integer intervals, stored as (start, end) tuples."""


def merge(intervals):
    """Return the sorted union, joining intervals that overlap or touch."""
    merged = []
    for start, end in sorted(intervals):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def total_length(intervals):
    """Count the integers covered by at least one interval."""
    return sum(end - start for start, end in merge(intervals))


def subtract(interval, holes):
    """Return the parts of interval that no hole covers."""
    start, end = interval
    parts = []
    for hole_start, hole_end in merge(holes):
        if hole_end <= start:
            continue
        if hole_start >= end:
            break
        if hole_start > start:
            parts.append((start, hole_start))
        start = hole_end
    if start < end:
        parts.append((start, end))
    return parts

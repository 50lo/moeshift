"""Read macOS process memory counters for the Qwen4 benchmark scripts."""

import ctypes


def _libproc():
    return ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)


def child_pids(pid):
    children = (ctypes.c_int * 8)()
    _libproc().proc_listchildpids(pid, children, ctypes.sizeof(children))
    return [child for child in children if child > 0]


def memory(pid):
    # sys/resource.h, rusage_info_v4 contains a 16-byte UUID and 35 uint64_t
    # fields. ri_resident_size, ri_phys_footprint and
    # ri_lifetime_max_phys_footprint are at byte offsets 64, 72 and 240.
    usage = (ctypes.c_uint64 * 37)()
    if _libproc().proc_pid_rusage(pid, 4, ctypes.byref(usage)) != 0:
        raise OSError(ctypes.get_errno(), 'proc_pid_rusage failed')
    return {'rss': usage[8], 'physical': usage[9], 'peak': usage[30]}

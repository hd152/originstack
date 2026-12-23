"""The part of psutil the engine uses, read from /proc: psutil has no Android wheels.

Only ``virtual_memory``, ``cpu_count`` and ``Process().memory_info().rss``. The engine treats
psutil as optional and falls back where a call is missing.
"""
import os
from collections import namedtuple

svmem = namedtuple('svmem', 'total available percent used free')
pmem = namedtuple('pmem', 'rss vms')


def _meminfo():
    out = {}
    with open('/proc/meminfo', encoding='ascii') as f:
        for line in f:
            key, _, rest = line.partition(':')
            out[key] = int(rest.split()[0]) * 1024
    return out


def virtual_memory():
    m = _meminfo()
    total, available = m['MemTotal'], m['MemAvailable']
    return svmem(total, available, round(100 * (total - available) / total, 1),
                 total - available, m['MemFree'])


def cpu_count(logical=True):
    # phones have no hyper-threading: a logical processor is a core
    return os.cpu_count()


class Process:
    def memory_info(self):
        with open('/proc/self/statm', encoding='ascii') as f:
            vms, rss = f.read().split()[:2]
        page = os.sysconf('SC_PAGE_SIZE')
        return pmem(int(rss) * page, int(vms) * page)

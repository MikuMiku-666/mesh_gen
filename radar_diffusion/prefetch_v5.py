"""Tune the V5 reader against training step time and available host memory."""
import ctypes
import sys
from pathlib import Path
from time import monotonic


def available_ram_gib():
    if sys.platform == 'win32':
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                        ('total', ctypes.c_uint64), ('available', ctypes.c_uint64),
                        ('page_total', ctypes.c_uint64), ('page_available', ctypes.c_uint64),
                        ('virtual_total', ctypes.c_uint64), ('virtual_available', ctypes.c_uint64),
                        ('extended_available', ctypes.c_uint64)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status.available / 2**30
    if sys.platform.startswith('linux'):
        for line in Path('/proc/meminfo').read_text(encoding='ascii').splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2**20
    raise ValueError('adaptive prefetch requires an available-memory reading on Windows or Linux')


class AdaptivePrefetch:
    warmup_steps = 16
    window_steps = 96
    ram_check_steps = 8
    retry_seconds = 600

    def __init__(self, max_workers, max_prefetch, reserve_gib, previous_settings):
        self.levels = [(0, None)] + [
            (workers, min(max_prefetch, (workers + 2) // 2))
            for workers in range(1, max_workers + 1)
        ]
        previous = (previous_settings.get('num_workers'), previous_settings.get('prefetch_factor'))
        self.level = self.levels.index(previous) if previous in self.levels else min(2, max_workers)
        self.reserve_gib = reserve_gib
        self.available_gib = available_ram_gib()
        if self.available_gib < self.reserve_gib:
            self.level = 0
        self.warmup_remaining = self.warmup_steps
        self.timings = []
        self.reference_seconds = None
        self.retry_at = 0.
        self.reprobe_if_waiting = False
        self.steps_since_ram_check = 0
        self.low_ram_checks = 0

    @property
    def settings(self):
        workers, factor = self.levels[self.level]
        return dict(num_workers=workers, prefetch_factor=factor)

    def observe(self, wait_seconds, step_seconds):
        self.steps_since_ram_check += 1
        if self.steps_since_ram_check == self.ram_check_steps:
            self.steps_since_ram_check = 0
            self.available_gib = available_ram_gib()
            self.low_ram_checks = self.low_ram_checks + 1 if self.available_gib < self.reserve_gib else 0
            if self.level and self.low_ram_checks >= 2:
                self.low_ram_checks = 0
                self.reference_seconds = None
                self.retry_at = monotonic() + self.retry_seconds
                self.reprobe_if_waiting = False
                return self._update(self.level - 1, 'low_ram')
        if self.warmup_remaining:
            self.warmup_remaining -= 1
            return None
        self.timings.append((wait_seconds, step_seconds))
        if len(self.timings) < self.window_steps:
            return None
        waited, elapsed = map(sum, zip(*self.timings))
        self.timings.clear()
        seconds_per_step = elapsed / self.window_steps
        stats = dict(seconds_per_step=seconds_per_step, data_wait_fraction=waited / elapsed)
        if self.reference_seconds is not None:
            stats['reference_seconds_per_step'] = self.reference_seconds
            self.reference_seconds = None
            if seconds_per_step > stats['reference_seconds_per_step'] * .95:
                self.retry_at = monotonic() + self.retry_seconds
                self.reprobe_if_waiting = True
                return self._update(self.level - 1, 'no_speedup', stats)
            return self._update(self.level, 'accepted', stats)
        if (self.level + 1 < len(self.levels) and monotonic() >= self.retry_at
                and self.available_gib >= self.reserve_gib + 1.
                and (not self.reprobe_if_waiting or stats['data_wait_fraction'] >= .04)):
            self.reference_seconds = seconds_per_step
            return self._update(self.level + 1, 'probe', stats)
        return None

    def _update(self, level, reason, stats=None):
        previous = self.settings
        if level != self.level:
            self.level = level
            self.timings.clear()
            self.warmup_remaining = self.warmup_steps
        return dict(event='adaptive_prefetch', reason=reason, previous=previous, current=self.settings,
                    available_ram_gib=self.available_gib, **(stats or {}))

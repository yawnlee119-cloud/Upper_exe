"""A time-faithful 6.4 kS/s view of 102.4 kS/s circular DMA, separate from raw groups."""
from collections import deque
from dataclasses import replace
import math
import struct
import numpy as np

from sensor_waveform_viewer import SampleTime
from tmr_current import ADC_MAX, ADC_REFERENCE_MV
from tmr_live import group_values

RATE = 6400
START, STOP = 0x5354, 0x5355
OFFSETS = np.arange(128, dtype=np.int32) * 10
OCTET = OFFSETS >> 3
SHIFT = OFFSETS & 7


def decode(frame, now):
    from tmr_wireless import Snapshot
    p = frame.payload
    if frame.flags or len(p) != 200 or p[27] != 0xd4 or frame.seq not in range(4):
        raise ValueError("连续流分片格式错误")
    stamp = SampleTime(*struct.unpack_from("<QIIIIB", p))
    sens = int.from_bytes(p[25:27], "little")
    total = int.from_bytes(p[28:32], "little")
    squares = int.from_bytes(p[32:37], "little")
    if (stamp.state > 2 or bool(stamp.utc_ms) != bool(stamp.state) or sens > 1023
            or total > 4096*16380 or squares > 16380*total or squares*4096 < total*total):
        raise ValueError("连续流采样信息错误")
    if p[39] == 1 and frame.seq % 2 == 0:
        base = int.from_bytes(p[37:39], "little")
        buf = np.frombuffer(p, dtype=np.uint8, offset=40).astype(np.int32)
        delta = ((buf[OCTET] | buf[OCTET+1] << 8) >> SHIFT) & 1023
        if delta[0]:
            raise ValueError("连续流差分起点错误")
        codes = np.cumsum((delta ^ 512)-512, dtype=np.int32) + base
    elif p[39] == 0 and not any(p[37:39]) and not any(p[168:]):
        codes = np.frombuffer(p, dtype="<u2", count=64, offset=40)
    else:
        raise ValueError("连续流编码错误")
    if codes.min() < 0 or codes.max() > 16380:
        raise ValueError("连续流码值越界")
    dt = 10*frame.seq
    stamp = replace(stamp, mono_ms=(stamp.mono_ms+dt)&0xffffffff,
                    utc_ms=stamp.utc_ms+dt if stamp.utc_ms else 0)
    scale = ADC_REFERENCE_MV/(4*ADC_MAX*4096)
    samples = codes.astype("<u2", copy=False)
    samples.setflags(write=False)
    return Snapshot(stamp, sens, total*scale, math.sqrt(squares*4096-total*total)*scale, samples, now, 4)


class RollingHistory:
    def __init__(self):
        self.latest = self.signature = self.unit = None
        self.recent = deque(maxlen=1)  # latest frame for the readouts
        self.blocks = deque()
        self.missing_ms = self.max_gap = self.covered_ms = self.end = 0
        self.received = self.rejected = 0

    def append(self, frame, node, field):
        signature = node, field, frame.sens
        if self.signature != signature:
            self.__init__()
            self.signature = signature
        gap = 0
        if self.latest:
            delta = (frame.stamp.mono_ms - self.latest.stamp.mono_ms) & 0xffffffff
            gap = delta - len(self.latest.codes)*1000//RATE
            if gap < 0 or delta >= 0x80000000:
                self.rejected += 1
                return False
            self.max_gap = max(self.max_gap, gap)
            self.missing_ms += gap
            self.end += gap
        self.latest = frame
        y, self.unit = group_values(frame, node, field)
        start = self.end
        self.received += 1
        ms = len(y)*1000//RATE
        self.end += ms
        self.covered_ms += ms
        self.recent.append((start, self.end, y))
        # Each accepted value is stored once at its actual time. A NaN is
        # solely a pen lift at a real gap, never a replacement for a sample.
        if not self.blocks or self.blocks[-1].remaining < len(y) + int(gap > 0):
            self.blocks.append(SampleBlock())
        self.blocks[-1].add(start, y, gap > 0, frame)
        cutoff = self.end / 1000 - 3600
        while self.blocks[0].last < cutoff:
            self.blocks.popleft()
        return True

    @property
    def quality(self):
        return (f"覆盖 {100*self.covered_ms/max(self.end,1):.2f}% · 累计缺口 {self.missing_ms} ms"
                f" · 最长 {self.max_gap} ms")

    def window(self, seconds):
        end = self.end / 1000
        left = max(0., end - min(seconds, 3600))
        parts = []
        for block in reversed(self.blocks):
            if block.last < left - 1e-10:
                break
            i = 0 if block.x[0] >= left else int(block.x[:block.n].searchsorted(left - 1e-10))
            if i < block.n:
                parts.append((block, i, block.n))
        parts.reverse()
        # No discontinuity marker is needed before the first visible sample.
        if parts:
            b, i, n = parts[0]
            if np.isnan(b.y[i]):
                parts[0] = b, i+1, n
        return parts, left, max(seconds, end)

    def render(self, seconds):
        parts, left, right = self.window(seconds)
        return samples(parts, 'x'), samples(parts, 'y'), left, right


def samples(parts, axis):
    if not parts:
        return np.empty(0)
    return np.concatenate([getattr(b, axis)[i:n] for b, i, n in parts])


class SampleBlock:
    """Append-only arrays. A paused view owns fixed slices, even after eviction."""
    capacity = RATE * 5
    offsets = np.arange(128) / RATE

    def __init__(self):
        self.x = np.empty(self.capacity)
        self.y = np.empty(self.capacity)
        self.codes = np.empty(self.capacity, dtype="<u2")
        self.stamps = []
        self.n = 0
        self.cached_stats = None

    @property
    def remaining(self):
        return self.capacity - self.n

    def add(self, start_ms, values, gap, frame):
        start = start_ms / 1000
        if gap:
            self.x[self.n] = start
            self.y[self.n] = np.nan
            self.n += 1
        end = self.n + len(values)
        self.codes[self.n:end] = frame.codes
        self.stamps.append((self.n, end, frame.stamp.mono_ms, frame.stamp.utc_ms))
        self.x[self.n:end] = start + self.offsets[:len(values)]
        self.y[self.n:end] = values
        self.n = end
        self.last = self.x[end-1]
        self.cached_stats = None

    def statistics(self, i, n):
        # Only for axis limits and numeric readouts. Never used as plot points.
        if i == 0 and n == self.n and self.cached_stats is not None:
            return self.cached_stats
        y = self.y[i:n]
        y = y[np.isfinite(y)]
        if not y.size:
            return None
        avg = y.mean()
        stats = len(y), avg, np.sum((y-avg)**2), y.min(), y.max()
        if i == 0 and n == self.n:
            self.cached_stats = stats
        return stats

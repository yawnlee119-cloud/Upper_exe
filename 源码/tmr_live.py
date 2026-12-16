"""Display timing and bounded histories independent of BLE and Qt paint timers."""
from collections import deque
import numpy as np
from PyQt5 import QtWidgets

from tmr_current import PREVIEW_RATE, snapshot_voltages, current_calibration, current_rms_ma
from magnetic_view import MAGNETIC_CALIBRATIONS


def display_controls(duration, update):
    duration.insertItem(0, "80 ms", .08)
    duration.insertItem(duration.findData(300), "2 min", 120)
    while duration.itemData(duration.count()-1) > 3600:
        duration.removeItem(duration.count()-1)
    refresh = QtWidgets.QComboBox()
    for text, ms in (("滚动 · 25 Hz", 40), ("10 Hz", 100), ("5 Hz", 200),
                     ("2 Hz", 500), ("每秒", 1000), ("每 2 秒", 2000), ("每 5 秒", 5000)):
        refresh.addItem(text, ms)
    refresh.setToolTip("刷新只控制绘图。采样、蓝牙传输和记录独立运行，未收到新数据时不补画。")
    refresh.currentIndexChanged.connect(lambda: update(refresh.currentData()))
    return refresh


def magnetic_calibration(node, sens):
    return MAGNETIC_CALIBRATIONS.get(node) if sens == 512 else None


def group_values(frame, node, field):
    mv = snapshot_voltages(frame)
    if field:
        cal = magnetic_calibration(node, frame.sens)
        if cal:
            return mv * cal.gauss_per_mv + cal.offset_gauss, "G"
        return mv, "mV"
    cal = current_calibration(node, frame.sens)
    ac = mv - frame.mean_mv
    if cal:
        return ac * cal.slope_ma_per_mv / (1000 if cal.display_unit == "A" else 1), cal.display_unit
    if node in MAGNETIC_CALIBRATIONS or frame.sens not in (32, 512):
        return ac, "mV"
    scale = current_rms_ma(frame.rms_mv or 1, frame.sens) / (frame.rms_mv or 1)
    return ac * scale, "mA"


def axis_name(unit, field=False):
    if unit == "G":
        return "磁感应强度（G）"
    if unit == "mV":
        return "电压（mV）" if field else "交流电压（mV）"
    return f"交流电流（{unit}）"


class Envelope:
    """Keep 10 ms extrema and coverage for 1 h. Replayed samples repair their original bins."""
    size = 360002
    width = 80

    def __init__(self):
        self.tag = np.full(self.size, -1, dtype=np.int64)
        self.low = np.empty(self.size, dtype=np.uint16)
        self.high = np.empty(self.size, dtype=np.uint16)
        self.count = np.zeros(self.size, dtype=np.uint8)

    def add(self, first, codes):
        offset = 0
        while offset < len(codes):
            key, skip = divmod(first + offset, self.width)
            slot = key % self.size
            samples = codes[offset:offset + self.width - skip]
            if self.tag[slot] != key:
                self.tag[slot] = key
                self.low[slot], self.high[slot], self.count[slot] = 65535, 0, 0
            self.low[slot] = min(self.low[slot], samples.min())
            self.high[slot] = max(self.high[slot], samples.max())
            self.count[slot] += len(samples)
            offset += len(samples)

    def window(self, origin, first, end, seconds):
        # Render at most 4000 pairs. Any incomplete bin breaks the envelope.
        left = max(origin, end - round(seconds * PREVIEW_RATE))
        start = (max(first, left) + self.width - 1) // self.width
        stop = end // self.width
        stride = max(1, (stop - start + 3999) // 4000)
        start += (stop - start) % stride
        if start >= stop:
            return None
        keys = np.arange(start, stop).reshape(-1, stride)
        slots = keys % self.size
        valid = (self.tag[slots] == keys) & (self.count[slots] == self.width)
        lo = np.where(valid, self.low[slots], 65535).min(axis=1)
        hi = np.where(valid, self.high[slots], 0).max(axis=1)
        y = np.column_stack((lo, hi)).astype(float)
        y[~valid.any(axis=1)] = np.nan
        x = np.repeat((keys[:, 0] * self.width - origin) / PREVIEW_RATE, 2)
        # An incomplete column can still contain real peaks. Isolate it on both sides.
        splits = np.flatnonzero(~valid.all(axis=1))
        positions = np.unique(np.r_[2*splits, 2*splits+2])
        y = np.insert(y.ravel(), positions, np.nan)
        x = np.insert(x, positions, x[np.minimum(positions, len(x)-1)])
        return x, y, (left-origin)/PREVIEW_RATE, (end-origin)/PREVIEW_RATE


class GroupBlock:
    """Store the received ADC codes. Recreate all coordinates only on demand."""
    grouped = True

    def __init__(self, node, field):
        self.node, self.field = node, field
        self.frames = []
        self.n = 0
        self.cached_stats = None

    def append(self, start, frame):
        self.frames.append((start, frame))
        self.n += len(frame.codes) + 1  # a pen lift before each group
        self.last = start + .08 - .08 / len(frame.codes)
        self.cached_stats = None

    @property
    def x(self):
        return np.concatenate([np.r_[t, t + np.arange(len(f.codes)) * (.08/len(f.codes))]
                               for t, f in self.frames])

    @property
    def y(self):
        return np.concatenate([np.r_[np.nan, group_values(f, self.node, self.field)[0]]
                               for _, f in self.frames])

    def statistics(self, i, n):
        from tmr_rolling import SampleBlock
        return SampleBlock.statistics(self, i, n)


class GroupHistory:
    """Retain separate acquisitions for an hour without joining their endpoints."""
    def __init__(self):
        self.recent = deque(maxlen=160)
        self.blocks = deque()
        self.last = self.signature = None
        self.elapsed = 0

    def append(self, frame, node, field):
        signature = node, field, frame.sens
        if self.signature != signature:
            self.__init__()
            self.signature = signature
        if self.last is not None:
            delta = (frame.stamp.mono_ms - self.last) & 0xffffffff
            if delta == 0:
                return
            if delta >= 0x80000000:
                self.__init__()
                self.signature = signature
            else:
                self.elapsed += delta
        self.last = frame.stamp.mono_ms
        values, self.unit = group_values(frame, node, field)
        start = self.elapsed / 1000
        self.recent.append((start, values))
        if not self.blocks or len(self.blocks[-1].frames) >= 16:
            self.blocks.append(GroupBlock(node, field))
        self.blocks[-1].append(start, frame)
        while self.blocks[0].last < start + .08 - 3600:
            self.blocks.popleft()

    def window(self, seconds):
        if seconds <= .08:
            latest = self.blocks[-1]
            one = GroupBlock(latest.node, latest.field)
            one.append(0., latest.frames[-1][1])
            return [(one, 1, one.n)], 0., .08
        right = self.elapsed / 1000 + .08
        left = max(0., right - min(seconds, 3600))
        parts = []
        for block in reversed(self.blocks):
            if block.last < left - 1e-10:
                break
            parts.append((block, 0, block.n))
        parts.reverse()
        if parts:
            b, _, n = parts[0]
            x = b.x
            i = int(x.searchsorted(left - 1e-10))
            if i+1 < n and x[i] == x[i+1]:
                i += 1
            parts[0] = b, i, n
        return parts, left, max(seconds, right)

    def render(self, seconds):
        from tmr_rolling import samples
        parts, left, right = self.window(seconds)
        return samples(parts, "x"), samples(parts, "y"), left, right

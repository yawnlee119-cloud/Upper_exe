"""Seven-mode acquisition records and node/channel waveform display."""
import csv
import struct
from collections import deque
from dataclasses import dataclass

import numpy as np
from magnetic_view import MAGNETIC_CALIBRATIONS
from time_windows import TimeWindowSelector
from sensor_waveform_viewer import QtCore, QtWidgets, SampleTime, TimeAxisItem, pg, MULTI_NODE_COLORS

RAW, LOCKIN, LOCKIN_GROUP = 0x98, 0x99, 0x9A
MODE_CATEGORY = {1: "交流", 2: "交流", 3: "直流", 4: "直流", 5: "直流", 6: "磁场", 7: "磁场", 9: "交流"}
MODE_NAMES = {1: "原始波形", 2: "多通道原始波形", 3: "原始波形", 4: "锁相幅值",
              5: "多通道锁相幅值", 6: "原始波形", 7: "多节点锁相幅值", 9: "单路一对多波形（自动量程）"}
RAW_MODES = {1, 2, 3, 6, 9}
MULTI_ADC = {2, 5}
LOCKIN_MAX_NODE_SLOTS = 8
LOCKIN_SLOT_S = 0.5
DEFAULT_WINDOW_S = 2.0
HEADER = struct.Struct("<QIIIIBBBBBII")


def validate_mode(mode, channels):
    if mode not in MODE_CATEGORY or not (1 <= channels <= 255):
        raise ValueError("模式或通道数无效")
    if (mode in MULTI_ADC) != (channels > 1):
        raise ValueError("ADC 通道数与模式不符")


def decode_info(payload):
    if len(payload) not in (10, 11):
        raise ValueError("设备信息长度错误")
    version, sensor, protocol, encoding, rate, mode, channels = struct.unpack_from("<BBBBIBB", payload)
    validate_mode(mode, channels)
    if mode == 9 and (rate != 8000 or len(payload) != 10):
        raise ValueError("交流自动量程设备信息无效")
    if (version != 2 or protocol != 2 or rate == 0 or
            sensor != (2 if mode in (6, 7) else 1) or encoding != (1 if mode in RAW_MODES else 2)):
        raise ValueError("设备信息与模式不符")
    return mode, channels, rate


@dataclass
class Measurement:
    node: int
    mode: int
    channel: int
    channels: int
    rate: int
    first: int
    stamp: SampleTime
    values: np.ndarray
    burst: bool
    start: float = 0.0
    epoch: int = 0
    legacy_adc: int = None
    legacy_dac: int = None

    @property
    def key(self):
        return self.node, self.mode, self.channel

    @property
    def duration(self):
        return len(self.values) / self.rate if self.mode in RAW_MODES else 0.0


def decode_measurement(frame):
    """Decode the original single-channel formats (0x98 / 0x99)."""
    measurements = decode_measurements(frame)
    if len(measurements) != 1:
        raise ValueError("多通道合帧应按通道展开")
    return measurements[0]


def decode_measurements(frame):
    """Validate a whole wire frame before exposing any of its channel readings."""
    p = frame.payload
    if frame.node_id in (0, 65535) or len(p) < HEADER.size or not (frame.flags & 0x10):
        raise ValueError("测量帧头无效")
    utc, mono, block, sync, uncertainty, state, mode, channel, channels, n, rate, first = HEADER.unpack_from(p)
    validate_mode(mode, channels)
    if mode == 9 and (rate != 8000 or frame.flags != 0x10):
        raise ValueError("交流自动量程波形参数无效")
    if not rate or channel >= channels or state > 2 or (state == 0) != (utc == 0):
        raise ValueError("采样或时间字段无效")
    if frame.kind == RAW and frame.flags in (0x10, 0x30) and mode in RAW_MODES and 1 <= n <= 96:
        dtype = "<u2"
    elif frame.kind == LOCKIN and frame.flags in (0x19, 0x1B) and mode not in RAW_MODES and n == 1:
        dtype = "<u4"
    elif (frame.kind == LOCKIN_GROUP and frame.flags in (0x19, 0x1B)
          and mode == 5 and channel == 0 and channels == 4 and n == 4):
        dtype = "<u4"
    else:
        raise ValueError("测量类型、数值格式或数量与模式不符")
    if len(p) != HEADER.size + n * np.dtype(dtype).itemsize:
        raise ValueError("测量载荷长度错误")
    stamp = SampleTime(utc, mono, block, sync, uncertainty, state)
    values = np.frombuffer(p, dtype=dtype, offset=HEADER.size)
    if frame.kind == LOCKIN_GROUP:
        return [Measurement(frame.node_id, mode, ch, channels, rate, first,
                            stamp, values[ch:ch+1], False) for ch in range(4)]
    return [Measurement(frame.node_id, mode, channel, channels, rate, first,
                        stamp, values, bool(frame.flags & 0x20))]


def four_channel_legacy(frame):
    """The early four-channel board reused bit 4, so also match its exact record layout."""
    if frame.kind not in (0x91, 0x93) or frame.flags not in (0x19, 0x1B, 0x49, 0x4B):
        return None
    if not frame.payload:
        return None
    count = frame.payload[0]
    record = struct.Struct("<HHIH" if frame.kind == 0x93 else "<BHIIII")
    if len(frame.payload) != 1 + count * record.size:
        if frame.flags & 0x40:
            raise ValueError("四路采集记录长度错误")
        return None
    if not (count == 4 if frame.kind == 0x93 else 1 <= count <= 2):
        raise ValueError("四路采集记录数错误")
    rows = list(record.iter_unpack(frame.payload[1:]))
    if frame.kind == 0x93 and len({r[0] for r in rows}) != 1:
        raise ValueError("四路读数的组号不一致")
    return rows


def legacy_lockin_blocks(node, rows):
    for channel, (seq, dac, centi, adc) in enumerate(rows):
        yield Measurement(node, 5, channel, 4, 0, seq, SampleTime(0, 0, 0, 0, 0, 0),
                          np.asarray([centi], dtype="<u4"), False, legacy_adc=adc, legacy_dac=dac)


def magnetic_values_gauss(measurement):
    calibration = MAGNETIC_CALIBRATIONS.get(measurement.node)
    if calibration is not None:
        if measurement.mode == 6:
            return calibration.adc4_to_gauss(measurement.values)
        if measurement.mode == 7:
            return calibration.lockin_to_gauss(measurement.values)
    return None


from plot_tools import PlotTools
from sensor_waveform_viewer import SelectionViewBox


class ModePanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QtWidgets.QHBoxLayout()
        # The second-row selector owns navigation; this model tracks the plotted mode.
        self.mode_box = QtWidgets.QComboBox(self)
        self.mode_box.hide()
        self.channel_box = QtWidgets.QComboBox()
        self.duration = TimeWindowSelector()
        self.hold = QtWidgets.QCheckBox("保留全部")
        self.pause = QtWidgets.QCheckBox("暂停显示")
        self.export = QtWidgets.QPushButton("导出 CSV")
        self.clear = QtWidgets.QPushButton("清空")
        self.scan_button = QtWidgets.QPushButton("DAC 扫描")
        for widget in (self.channel_box, QtWidgets.QLabel("时窗"), self.duration,
                       self.hold, self.pause, self.export, self.scan_button, self.clear):
            controls.addWidget(widget)
        controls.addStretch(1)
        self.clock = QtWidgets.QLabel()
        controls.addWidget(self.clock)
        layout.addLayout(controls)
        self.plot = pg.PlotWidget(viewBox=SelectionViewBox(), axisItems={"bottom": TimeAxisItem("采样相对时间")})
        self.plot.showGrid(x=True, y=True, alpha=.18)
        self.plot.addLegend(offset=(12, 12))
        self.plot.setDownsampling(auto=True, mode="peak")
        self.analysis = PlotTools(self.plot, self, pause=self.pause)
        self.mask_button = QtWidgets.QPushButton("屏蔽选中通道")
        self.analysis.layout().insertWidget(self.analysis.layout().indexOf(self.analysis.track) + 1,
                                            self.mask_button)
        layout.addWidget(self.analysis)
        layout.addWidget(self.plot, 1)
        self.category = "交流"
        self.requested_mode = None
        self.curves = {}
        self.mode_windows = {}
        self.reset()
        self.mode_box.currentIndexChanged.connect(self.update_channels)
        self.channel_box.currentIndexChanged.connect(self.channel_changed)
        self.analysis.track.currentIndexChanged.connect(self.update_mask_button)
        self.mask_button.clicked.connect(self.toggle_channel_mask)
        self.duration.valueChanged.connect(self.remember_window)
        self.pause.toggled.connect(self.on_pause)
        self.clear.clicked.connect(self.clear_display)
        self.export.clicked.connect(self.export_csv)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(50)

    def invalidate(self, *_):
        self.dirty = True

    def window_for_mode(self, mode):
        category = MODE_CATEGORY.get(mode, self.category)
        return self.mode_windows.get(self.window_key(mode),
                                     self.mode_windows.get(category, DEFAULT_WINDOW_S))

    def window_key(self, mode):
        category = MODE_CATEGORY.get(mode, self.category)
        return "直流" if category == "直流" else (mode if mode is not None else category)

    def remember_window(self, seconds):
        mode = self.mode_box.currentData()
        self.mode_windows[self.window_key(mode)] = seconds
        self.invalidate()

    def reset(self):
        self.masked_keys = set()
        self.frozen_view = None
        self.analysis.reset()
        for curve in self.curves.values():
            self.plot.removeItem(curve)
        self.curves.clear()
        self.streams = {}
        self.origins = {}
        self.sessions = {}
        self.utc_anchor = None
        self.utc_offsets = {}
        self.scan_button.hide()
        self.latest = {}
        self.stream_origin = None
        self.clock.clear()
        self.populate_modes()
        self.invalidate()

    def end_session(self, node):
        self.origins.pop(node, None)
        self.sessions[node] = self.sessions.get(node, 0) + 1
        for key in [key for key in self.latest if key[0] == node]:
            del self.latest[key]

    def set_category(self, category, mode=None):
        if (category, mode) != (self.category, self.requested_mode):
            self.category = category
            self.requested_mode = mode
            self.populate_modes()

    def populate_modes(self):
        old = self.mode_box.currentData()
        self.mode_box.blockSignals(True)
        self.mode_box.clear()
        modes = {k[1] for k in self.streams if MODE_CATEGORY[k[1]] == self.category}
        if self.requested_mode is not None:
            modes.add(self.requested_mode)
        for mode in sorted(modes):
            self.mode_box.addItem(MODE_NAMES[mode], mode)
        self.mode_box.setCurrentIndex(max(0, self.mode_box.findData(self.requested_mode or old)))
        self.mode_box.blockSignals(False)
        self.update_channels()

    def update_channels(self, *_):
        self.duration.blockSignals(True)
        self.duration.setValue(self.window_for_mode(self.mode_box.currentData()))
        self.duration.blockSignals(False)
        selected = self.channel_box.currentData()
        self.channel_box.blockSignals(True)
        self.channel_box.clear()
        mode = self.mode_box.currentData()
        hidden = sum(key[1] == mode for key in self.masked_keys)
        self.channel_box.addItem(f"全部节点与通道（已屏蔽 {hidden}）" if hidden else "全部节点与通道", None)
        for key in sorted(self.masked_keys.union(self.streams)):
            if key[1] == mode:
                suffix = "（已屏蔽）" if key in self.masked_keys else ""
                self.channel_box.addItem(self.name(key) + suffix, key)
        self.channel_box.setCurrentIndex(max(0, self.channel_box.findData(selected)))
        self.channel_box.blockSignals(False)
        self.channel_changed()

    def mask_target(self):
        key = self.channel_box.currentData() or self.analysis.track.currentData()
        if key and key[1] in MULTI_ADC and key[1] == self.mode_box.currentData() and (
                key in self.streams or key in self.masked_keys):
            return key
        return None

    def update_mask_button(self, *_):
        key = self.mask_target()
        self.mask_button.setVisible(self.mode_box.currentData() in MULTI_ADC)
        self.mask_button.setEnabled(key is not None)
        action = "取消屏蔽" if key in self.masked_keys else "屏蔽选中通道"
        self.mask_button.setText(action)
        self.mask_button.setToolTip(f"{self.name(key)} · {action}（实时波形与 CSV）" if key else
                                    "在通道列表中选择要屏蔽或恢复的节点与 ADC")

    def toggle_channel_mask(self):
        key = self.mask_target()
        if key is None:
            return
        if key in self.masked_keys:
            self.masked_keys.remove(key)
        else:
            self.masked_keys.add(key)
        # Return to the overlay so the remaining channels and the next CSV agree.
        self.channel_box.setCurrentIndex(0)
        self.update_channels()
        self.refresh()

    def channel_changed(self, *_):
        self.update_mask_button()
        self.invalidate()
        if self.pause.isChecked() and self.mode_box.currentData() in MULTI_ADC:
            self.refresh(filter_frozen=True)

    @staticmethod
    def name(key):
        return f"0x{key[0]:04X} · ADC {key[2]}"

    def append(self, m, received):
        key = m.key
        previous = self.latest.get(key)
        if previous is not None:
            modulus = 65536 if m.legacy_adc is not None else 2**32
            step = (m.first - previous.first) % modulus
            if step < len(previous.values) or step >= modulus // 2:
                return False
        if self.stream_origin is None:
            self.stream_origin = received
        mono = m.stamp.mono_ms
        last_mono, t = self.origins.get(m.node, (mono, received - self.stream_origin))
        ticks = ((mono - last_mono + 0x80000000) & 0xffffffff) - 0x80000000
        m.start = received - self.stream_origin if m.legacy_adc is not None else t + ticks / 1000
        # Contiguous raw samples use their ADC cadence even with millisecond tick quantization.
        if (previous is not None and m.mode in RAW_MODES and step == len(previous.values)
                and previous.rate == m.rate and (not m.burst or m.stamp.block_seq == previous.stamp.block_seq)):
            scheduled = previous.start + len(previous.values) / m.rate
            if abs(m.start - scheduled) <= .002:
                m.start = scheduled
        if m.legacy_adc is None:
            self.origins[m.node] = (mono, t + ticks / 1000)
        m.epoch = self.sessions.get(m.node, 0)
        if m.stamp.valid:
            if self.utc_anchor is None:
                self.utc_anchor = (m.stamp.utc_ms, m.start)
            anchor_ms, anchor_time = self.utc_anchor
            # Place independently clocked nodes on one sampling timeline even if their
            # BLE transfer slots differ. Unsynchronized nodes retain a local timeline.
            self.utc_offsets[(m.node, m.epoch)] = anchor_time + (m.stamp.utc_ms - anchor_ms) / 1000 - m.start
        new_key = key not in self.streams
        stream = self.streams.setdefault(key, deque())
        stream.append(m)
        self.latest[key] = m
        if not self.hold.isChecked():
            cutoff = m.start - self.window_for_mode(m.mode)
            # One preceding lock-in result can anchor the visible part of a trend.
            if m.mode not in RAW_MODES:
                while len(stream) > 1 and stream[1].start < cutoff:
                    stream.popleft()
            else:
                while len(stream) > 1 and stream[0].start + stream[0].duration < cutoff:
                    stream.popleft()
        if new_key and MODE_CATEGORY[m.mode] == self.category:
            self.populate_modes()
        self.invalidate()
        return True

    def scoped_keys(self):
        mode, track = self.mode_box.currentData(), self.channel_box.currentData()
        return [k for k in self.streams if k[1] == mode and (track is None or track == k)]

    def selected_keys(self):
        return [key for key in self.scoped_keys() if key not in self.masked_keys]

    def plot_time(self, m):
        return m.start + self.utc_offsets.get((m.node, m.epoch), 0.0)

    def window_blocks(self, stream, left, right):
        window = []
        for item in reversed(stream):
            start = self.plot_time(item)
            if start > right:
                continue
            if start + item.duration < left:
                if item.mode not in RAW_MODES and window:
                    window.append((start, item))
                break
            window.append((start, item))
        return window

    def on_pause(self, checked):
        self.frozen_view = None
        mode = self.mode_box.currentData()
        if checked and mode in MULTI_ADC:
            # Retain just this viewport, including channels that may be restored
            # while live buffers advance. Store their original plotted times too.
            left, right = self.plot.viewRange()[0]
            blocks = {k: self.window_blocks(stream, left, right)
                      for k, stream in self.streams.items() if k[1] == mode}
            self.frozen_view = mode, left, right, blocks
        self.invalidate()

    def refresh(self, *, filter_frozen=False):
        if not self.dirty or not self.isVisible():
            return
        frozen = self.frozen_view if self.pause.isChecked() else None
        if self.pause.isChecked() and not filter_frozen:
            return
        self.dirty = False
        keys = self.selected_keys()
        if self.pause.isChecked():
            if frozen and frozen[0] == self.mode_box.currentData():
                keys = [k for k in keys if frozen[3].get(k)]
            else:
                keys = []
        for k in list(self.curves):
            if k not in keys:
                self.plot.removeItem(self.curves.pop(k))
        if not keys:
            self.clock.clear()
            self.analysis.set_traces({})
            self.update_mask_button()
            return
        mode = keys[0][1]
        raw = mode in RAW_MODES
        magnetic = mode in (6, 7)
        calibrated_count = sum(k[0] in MAGNETIC_CALIBRATIONS for k in keys) if magnetic else 0
        calibrated = calibrated_count == len(keys)
        axis = self.plot.getAxis("left")
        if mode == 9:
            title, unit = "折算波形码", ""
        elif calibrated:
            title, unit = ("磁感应强度", "G") if raw else ("锁相磁场幅值", "G RMS")
        else:
            title, unit = ("ADC 码" if raw else "锁相幅值 (ADC count RMS)"), ""
        if (axis.labelText, axis.labelUnits) != (title, unit):
            axis.enableAutoSIPrefix(not calibrated)
            axis.setLabel(title, units=unit)
            self.analysis.clear_cursor()
        self.analysis.magnetic_waveform = calibrated and raw
        if frozen:
            _, left, end, blocks = frozen
            _, latest = max((blocks[k][0] for k in keys), key=lambda entry: entry[0])
        else:
            latest = max((self.streams[k][-1] for k in keys), key=self.plot_time)
            end = self.plot_time(latest) + ((len(latest.values)-1)/latest.rate if raw else 0)
            left = end - self.duration.value()
        color_index = {k: i for i, k in enumerate(k for k in self.streams if k[1] == mode)}
        for k in keys:
            if k not in self.curves:
                color = MULTI_NODE_COLORS[color_index[k] % len(MULTI_NODE_COLORS)]
                self.curves[k] = self.plot.plot(pen=pg.mkPen(color, width=1.4), name=self.name(k),
                                                symbol=None if raw else "o", symbolSize=4, symbolBrush=color)
            window = blocks[k] if frozen else self.window_blocks(self.streams[k], left, end)
            xs, ys, prev = [], [], None
            for x, item in reversed(window):
                if prev:
                    dt = item.start - prev.start
                    if raw:
                        # ADC waveforms require consecutive samples within one acquisition burst.
                        gap = (item.first != (prev.first + len(prev.values)) & 0xffffffff or
                               (item.burst and prev.stamp.block_seq != item.stamp.block_seq) or
                               abs(dt - len(prev.values)/prev.rate) > .002)
                    else:
                        # Slot-scheduled lock-in reports may legitimately skip ADC windows.
                        gap = dt < 0 or dt > 2 * LOCKIN_MAX_NODE_SLOTS * item.channels * LOCKIN_SLOT_S
                if prev and (item.epoch != prev.epoch or gap):
                    xs.append(np.array([x])); ys.append(np.array([np.nan]))
                xs.append(x + np.arange(len(item.values)) / item.rate if raw else np.array([x]))
                if calibrated:
                    values = magnetic_values_gauss(item)
                else:
                    values = item.values if raw else item.values.astype(float) / 100
                ys.append(values)
                prev = item
            self.curves[k].setData(np.concatenate(xs) if xs else [], np.concatenate(ys) if ys else [],
                                   connect="finite")
        if not frozen:
            self.plot.setXRange(left, max(end, left+.001), padding=0)
        self.analysis.set_traces({k:(self.name(k), self.curves[k]) for k in keys}, self.channel_box.currentData())
        self.update_mask_button()
        rate = f" · {latest.rate} Hz" if latest.rate else ""
        note = ""
        if 0 < calibrated_count < len(keys):
            note = " · 混合节点，单选已标定节点可查看 G"
        self.clock.setText(f"{self.name(latest.key)}{rate} · {latest.stamp.state_text}{note}")

    def clear_display(self):
        for key in self.scoped_keys():
            del self.streams[key]
            self.latest.pop(key, None)
            if self.frozen_view:
                self.frozen_view[3].pop(key, None)
        self.populate_modes()

    def write_csv(self, path):
        mode = self.mode_box.currentData()
        magnetic_column = {6: "magnetic_field_g", 7: "magnetic_lockin_rms_g"}.get(mode)
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            w = csv.writer(handle)
            header = ["node_id","mode_id","adc_channel","channel_count","session","adc_rate_hz",
                        "sample_index","sampled_at_utc_us","sample_mono_us","sample_block_seq",
                        "time_sync_id","sample_time_state","sample_time_uncertainty_ms","adc_raw","lockin_centi","lockin","dac"]
            if magnetic_column is not None:
                header.append(magnetic_column)
            w.writerow(header)
            for key in self.selected_keys():
                for m in self.streams[key]:
                    gauss = magnetic_values_gauss(m) if magnetic_column is not None else None
                    raw = m.mode in RAW_MODES
                    legacy = m.legacy_adc is not None
                    for j,value in enumerate(m.values):
                        us = j * 1000000 // m.rate if m.rate else 0
                        value = int(value)
                        row = [f"0x{m.node:04X}", m.mode, m.channel, m.channels, m.epoch, m.rate or "",
                                    (m.first+j) & 0xffffffff, m.stamp.utc_ms*1000+us if m.stamp.valid else "",
                                    "" if legacy else m.stamp.mono_ms*1000+us, "" if legacy else m.stamp.block_seq,
                                    "" if legacy else m.stamp.sync_id, "" if legacy else m.stamp.state,
                                    "" if legacy else m.stamp.uncertainty_ms, value if raw else m.legacy_adc,
                                    "" if raw else value, "" if raw else f"{value/100:.2f}", m.legacy_dac]
                        if magnetic_column is not None:
                            row.append("" if gauss is None else f"{gauss[j]:.10g}")
                        w.writerow(row)

    def export_csv(self):
        if not self.selected_keys():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出 CSV", "传感器波形.csv","CSV (*.csv)")
        if path:
            try:
                self.write_csv(path)
            except OSError as exc:
                QtWidgets.QMessageBox.warning(self, "导出失败", str(exc))

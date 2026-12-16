"""TMR current measurements with calibration selected by node and gain."""

from dataclasses import dataclass
import re

import numpy as np


SENS_LOW = 32
SENS_WIDE = 512
ADC_REFERENCE_MV = 3000.0
ADC_MAX = 4095
PREVIEW_RATE = 8000
FULL_RATE = 102400
FULL_WINDOW = 8192
PREVIEW_WINDOW = 640
FRAME_SECONDS = FULL_WINDOW / FULL_RATE
FRAME_INTERVAL_MS = 1000
AVERAGE_WINDOWS = 5
RAW_TIME_S = np.arange(FULL_WINDOW) / FULL_RATE
PREVIEW_TIME_S = np.arange(PREVIEW_WINDOW) / PREVIEW_RATE

# From mcu_study/tools/tmr_calibration.py, profile fixed-enclosure-20261129.
LOW_SLOPE = 0.4107013788812754
WIDE_MIN_MV = 23.128
WIDE_OFFSET_MA = 8.053953362146206
WIDE_SLOPE = 3.173405099235895
WIDE_KNOT_MV = 114.6567
WIDE_SLOPE_CHANGE = -0.6058022297574273


@dataclass(frozen=True)
class LinearCalibration:
    name: str
    slope_ma_per_mv: float
    rms_offset_ma: float
    min_rms_mv: float
    max_rms_mv: float
    display_unit: str = "mA"


# DC80-2103-标定1204.xlsx, 18 points from 15.23 to 3000 mA at 50 Hz.
# The endpoint readings came from the previous 0032 display, so undo its scale.
_DC80_TMR2103 = LinearCalibration("TMR2103", 3.344325193112923, -0.8281115076791841,
                                   1.930 / LOW_SLOPE, 367.700 / LOW_SLOPE)
# E9F9-2103-标定1204.xlsx, 18 points from 15.25 to 3000 mA at 50 Hz.
# Recovered ADC RMS from the DC80-calibrated readings before fitting E9F9.
_E9F9_TMR2103 = LinearCalibration("TMR2103", 3.452620342341631, -1.2352550671158327,
                                   4.567172934956701, 866.1921147719759)
# E9F9-2103-0512大电流标定.xlsx, five voltage RMS readings at 1, 2, 3, 4 and 5 A.
# The sheet recorded voltage to 0.001 mV, so include the full rounding intervals at both ends.
_E9F9_TMR2103_WIDE = LinearCalibration(
    "TMR2103 大电流", 30.80943701555132, 131.0991677606985, 29.2335, 158.7855, "A")
NODE_CURRENT_CALIBRATIONS = {
    0xDC80: {SENS_LOW: _DC80_TMR2103},
    0xE9F9: {SENS_LOW: _E9F9_TMR2103, SENS_WIDE: _E9F9_TMR2103_WIDE},
}


def fixed_calibration_sens(node):
    return SENS_LOW if node in NODE_CURRENT_CALIBRATIONS else None


def current_calibration(node, sens):
    return NODE_CURRENT_CALIBRATIONS.get(node, {}).get(sens)


def supports_current_sens(node, sens):
    if node == 0xDC7A:  # Only the field calibration has been measured on this board.
        return False
    if node in NODE_CURRENT_CALIBRATIONS:
        return current_calibration(node, sens) is not None
    return sens in (SENS_LOW, SENS_WIDE)


def supports_voltage_preview(node, sens):
    return sens in (SENS_LOW, SENS_WIDE) and not supports_current_sens(node, sens)


@dataclass(frozen=True)
class CurrentWindow:
    time_s: np.ndarray
    wave_ma: np.ndarray
    rms_ma: float
    peak_to_peak_ma: float
    mean_mv: float
    sens: int
    average_ma: float | None = None
    analysis_ma: np.ndarray | None = None
    analysis_rate: int = PREVIEW_RATE
    last_utc_us: int = 0
    calibration_name: str = ""
    rms_in_range: bool = True
    display_unit: str = "mA"

    @property
    def display_scale(self):
        return 0.001 if self.display_unit == "A" else 1.0

    @property
    def calibration_status(self):
        name = self.calibration_name or "已标定"
        return name if self.rms_in_range or not self.calibration_name else f"{name} · 超出标定范围"


def current_rms_ma(rms_mv, sens, *, node=None):
    calibration = current_calibration(node, sens)
    if calibration is not None:
        return max(0.0, calibration.slope_ma_per_mv * rms_mv + calibration.rms_offset_ma)
    if node in NODE_CURRENT_CALIBRATIONS:
        raise ValueError("该节点的当前 SENS 档位没有电流标定")
    if sens == SENS_LOW:
        return rms_mv * LOW_SLOPE
    if sens != SENS_WIDE:
        raise ValueError("SENS 必须为 0032 或 0512")
    if rms_mv < WIDE_MIN_MV:
        return rms_mv * (WIDE_SLOPE + WIDE_OFFSET_MA / WIDE_MIN_MV)
    return WIDE_OFFSET_MA + WIDE_SLOPE * rms_mv + WIDE_SLOPE_CHANGE * max(0, rms_mv - WIDE_KNOT_MV)


def _current_window(raw_voltages, rate, sens, last_utc_us=0, statistics=None, *, node=None):
    mean_mv, rms_mv = statistics or (float(raw_voltages.mean()), float(raw_voltages.std()))
    rms_ma = current_rms_ma(rms_mv, sens, node=node)
    calibration = current_calibration(node, sens)
    if calibration is None:
        slope = rms_ma / rms_mv if rms_mv else current_rms_ma(1.0, sens)
        rms_in_range = 1.0 <= rms_ma <= 1000.0
    else:
        # The fitted offset corrects the scalar RMS, not the AC samples.
        slope = calibration.slope_ma_per_mv
        rms_in_range = calibration.min_rms_mv <= rms_mv <= calibration.max_rms_mv
    analysis_ma = (raw_voltages - mean_mv) * slope
    time_s = RAW_TIME_S if rate == FULL_RATE else PREVIEW_TIME_S
    wave_ma = analysis_ma
    peak_to_peak = float(np.ptp(raw_voltages))
    return CurrentWindow(time_s, wave_ma, rms_ma, peak_to_peak * slope, mean_mv, sens,
                         analysis_ma=analysis_ma, analysis_rate=rate,
                         last_utc_us=last_utc_us, rms_in_range=rms_in_range,
                         calibration_name=calibration.name if calibration else "",
                         display_unit=calibration.display_unit if calibration else "mA")


def latest_preview(blocks, first_allowed=0, last_allowed=None, search_points=2 * PREVIEW_RATE):
    """Find the most recent complete window within the permitted sample indices."""
    if not blocks:
        return None
    newest = blocks[-1][0] + len(blocks[-1][1].samples)
    right = min(newest, last_allowed) if last_allowed is not None else newest
    left = max(first_allowed, newest - search_points)
    if right - left < PREVIEW_WINDOW:
        return None
    chunks, size, tail, cursor, tail_block, tail_index = [], 0, None, None, None, None
    for index, block in reversed(blocks):
        end = min(right, index + len(block.samples))
        start = max(left, index)
        if end <= left:
            break
        if end <= start:
            continue
        if block.burst or block.rate != PREVIEW_RATE or end != cursor:
            chunks, size, tail, tail_block, tail_index = [], 0, None, None, None
        if block.burst or block.rate != PREVIEW_RATE:
            cursor = None
            continue
        if tail is None:
            tail, tail_block, tail_index = end, block, index
        start = max(start, tail - PREVIEW_WINDOW)
        chunks.append(block.samples[start - index:end - index])
        size += end - start
        cursor = start
        if size == PREVIEW_WINDOW:
            return tail, tail_block, tail_index, np.concatenate(chunks[::-1])
    return None


def preview_range(payload):
    match = re.fullmatch(rb"TMR range start=(\d{1,10}) count=(\d{1,7}) sens=(0|32|512)", payload)
    if not match:
        raise ValueError("TMR 档位回报格式错误")
    start, count, sens = map(int, match.groups())
    if start > 0xffffffff or not 0 < count <= 8 * PREVIEW_RATE:
        raise ValueError("TMR 档位回报索引越界")
    return start, count, sens or None


def harmonic_rms(reading):
    values = reading.analysis_ma
    return wave_harmonic_rms(values, reading.analysis_rate)


def wave_harmonic_rms(values, rate):
    if values is None or len(values) * 50 % rate:
        return np.empty(0)
    bin_step = len(values) * 50 // rate
    harmonic_bins = bin_step * np.arange(1, 21)
    return np.abs(np.fft.rfft(values)[harmonic_bins]) * (np.sqrt(2) / len(values))


def contiguous_preview(blocks, first_allowed):
    """Read only the newest contiguous 8 kHz samples, after range confirmation."""
    if not blocks:
        return np.empty(0)
    end = blocks[-1][0] + len(blocks[-1][1].samples)
    start = max(first_allowed, end - PREVIEW_WINDOW)
    chunks = []
    for index, block in reversed(blocks):
        if block.burst or block.rate != PREVIEW_RATE or index + len(block.samples) != end or end <= start:
            break
        chunks.append(block.samples[max(0, start - index):])
        end = index
    return np.concatenate(chunks[::-1]) if chunks else np.empty(0)


def preview_adc_trace(codes):
    return np.asarray(codes).copy()


def preview_voltages(codes):
    return np.asarray(codes) * (ADC_REFERENCE_MV / (ADC_MAX * 16))


def measure_preview(codes, sens, *, node=None):
    """Retain every incoming point in its original order."""
    if len(codes) != PREVIEW_WINDOW:
        return None
    voltages = preview_voltages(codes)
    return _current_window(voltages, PREVIEW_RATE, sens, node=node)


def snapshot_voltages(snapshot):
    adc_scale = getattr(snapshot, "adc_sum", None) or 16
    return snapshot.codes * (ADC_REFERENCE_MV / (ADC_MAX * adc_scale))


def voltage_preview(snapshot):
    time_s = RAW_TIME_S if snapshot.adc_sum is not None else PREVIEW_TIME_S
    return time_s, snapshot_voltages(snapshot) - snapshot.mean_mv


def measure_snapshot(snapshot, *, node=None):
    statistics = (snapshot.mean_mv, snapshot.rms_mv)
    voltages = snapshot_voltages(snapshot)
    if getattr(snapshot, "adc_sum", None) is not None:
        elapsed_us = (FULL_WINDOW - 1) * 1_000_000 // FULL_RATE
        end_utc_us = snapshot.stamp.utc_ms * 1000 + elapsed_us if snapshot.stamp.valid else 0
        return _current_window(voltages, FULL_RATE, snapshot.sens, end_utc_us,
                               statistics, node=node)
    end_utc_us = snapshot.stamp.utc_ms * 1000 + 79875 if snapshot.stamp.valid else 0
    return _current_window(voltages, PREVIEW_RATE, snapshot.sens,
                           end_utc_us, statistics, node=node)


def read_uart_wave(text):
    """Open the last full WAVE record written by the original serial monitor."""
    starts = list(re.finditer(r"\bBEGIN WAVE[ \t]*\r?$", text, re.MULTILINE))
    if not starts:
        raise ValueError("文件中没有 BEGIN WAVE 原始波形记录")
    lines = text[starts[-1].end():].splitlines()
    header = next((line.split("META ", 1)[1] for line in lines if "META " in line), "")
    fields = dict(item.split("=", 1) for item in header.split() if "=" in item)
    seq = int(fields.get("seq", -1))
    rate = int(fields.get("fs", 0))
    samples = int(fields.get("samples", 0))
    adc_sum = int(fields.get("adc_sum", 1))
    # The original record format emits the optional sens field for 0512.
    sens = int(fields.get("sens", SENS_LOW))
    if seq < 0 or rate != FULL_RATE or samples != FULL_WINDOW or adc_sum not in (1, 4):
        raise ValueError("请打开原监视器保存的 102.4 kHz、8192 点 WAVE 记录")
    if sens not in (SENS_LOW, SENS_WIDE):
        raise ValueError("该记录的 SENS 没有对应的标定")
    full_scale = ADC_MAX * adc_sum
    codes = []
    for line in lines:
        end = re.search(r"\bEND WAVE seq=(\d+) count=(\d+)\s*$", line)
        if end:
            if (int(end[1]), int(end[2]), len(codes)) != (seq, samples, samples):
                raise ValueError("波形记录的序号或点数不一致")
            break
        point = re.search(r"(?<![\w-])(-?\d+),(-?\d+)\s*$", line)
        if point:
            index, code = map(int, point.groups())
            if index != len(codes) or index >= samples or not 0 <= code <= full_scale:
                raise ValueError("波形记录缺点、乱序或 ADC 数据超出范围")
            codes.append(code)
    else:
        raise ValueError("波形记录缺少 END WAVE")

    raw = np.asarray(codes, dtype=np.int64)
    raw_mv = raw * (ADC_REFERENCE_MV / full_scale)
    utc = fields.get("utc_ms", "")
    last_utc_us = (int(utc) * 1000 + (samples - 1) * 1_000_000 // rate
                   if fields.get("time_valid") == "1" and utc.isdecimal() and int(utc) else 0)
    return seq, _current_window(raw_mv, FULL_RATE, sens, last_utc_us)

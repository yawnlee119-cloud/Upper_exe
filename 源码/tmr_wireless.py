"""Request one complete ADC window at a time and retry only missing fragments."""

from dataclasses import dataclass, field
import math
import re
import secrets
import struct
import time
import zlib

import numpy as np

from sensor_waveform_viewer import MULTI_STATUS_NAMES, SampleTime
import tmr_rolling as rolling
from tmr_current import ADC_MAX, ADC_REFERENCE_MV, FULL_WINDOW, SENS_LOW, SENS_WIDE, fixed_calibration_sens


COMMAND, REPLY, WAVE, RAW_WAVE = 0x1B, 0xB0, 0xB1, 0xB2
STATUS, CAPTURE, SET_SENS, RELEASE, SET_MODE, POT, RAW_CAPTURE = range(1, 8)
POT_ENTER, POT_EXIT, POT_SAVE, POT_WRITE = 0x10, 0x11, 2, 0xB
POT_ACTIONS = {"UPTIME": 4, "DNTIME": 0xC, "UPSTEP": 6, "DNSTEP": 0xE,
               "SAVE": POT_SAVE, "RSET": 1}
PARTS = 8
POINTS = 80
ALL_PARTS = (1 << PARTS) - 1
META = struct.Struct("<QIIIIBHBIQ")
WAVE_SIZE = META.size + 2 * POINTS
RAW_POINTS = 116
RAW_PARTS = 1 + (FULL_WINDOW + RAW_POINTS - 1) // RAW_POINTS
RAW_IDLE_SECONDS = 0.35
PACK_TAG, PIPE_TAG = 0x4C50, 0x4C51
PACK_HEADER = struct.Struct("<BBHI")
PACK_BYTES = RAW_POINTS * 2


def packed_parts(bits):
    return 1 + (PACK_HEADER.size + FULL_WINDOW * bits // 8 + PACK_BYTES - 1) // PACK_BYTES


def decode_packed(data, bits):
    """Decode the whole group before publication. Padding is never a sample."""
    if not 1 <= bits <= 14 or len(data) != (packed_parts(bits) - 1) * PACK_BYTES:
        raise ValueError("无损分片长度错误")
    magic, flags, base, checksum = PACK_HEADER.unpack_from(data)
    end = PACK_HEADER.size + FULL_WINDOW * bits // 8
    if magic != 0x4c or flags & 0xfc != 0x10 or any(data[end:]):
        raise ValueError("无损波形头或填充错误")
    stream = np.frombuffer(data[PACK_HEADER.size:end] + b"\x00\x00", dtype=np.uint8)
    offsets = np.arange(FULL_WINDOW, dtype=np.int32) * bits
    pos = offsets >> 3
    octets = stream.astype(np.int32)
    words = octets[pos] | (octets[pos + 1] << 8) | (octets[pos + 2] << 16)
    residuals = (words >> (offsets & 7)) & ((1 << bits) - 1)
    if flags & 1:
        if residuals[0]:
            raise ValueError("差分起点错误")
        residuals = np.cumsum((residuals >> 1) ^ -(residuals & 1), dtype=np.int32)
    values = residuals + base
    if np.any(values < 0) or np.any(values > 4 * ADC_MAX):
        raise ValueError("无损解码超出 ADC 范围")
    codes = values.astype("<u2")
    if zlib.crc32(codes) != checksum:
        raise ValueError("原始采样点 CRC32 校验失败")
    codes.setflags(write=False)
    return codes, bool(flags & 2)

# The sensor releases the ADC buffer 3.5 s after its last range request.
RAW_LEASE_SECONDS = 3.2
RANGE_UP_MV = 80.0 / 0.42355594248018963
RANGE_DOWN_MV = 19.502330114008956
RANGE_RETRY_SECONDS = 5.0
CONTROL_REPLY_SECONDS = 0.55
STATUS_RETRY_SECONDS = 2.0


def pot_payload(command):
    if command in ("CMD+OK", "CMD+EXIT"):
        return bytes([POT, POT_ENTER if command == "CMD+OK" else POT_EXIT, 0, 0, 0])
    match = re.fullmatch(r"CMD\+(ZERO|SENS)\+(W\+([0-9]{1,4})|UPTIME|DNTIME|UPSTEP|DNSTEP|SAVE|RSET)", command)
    if match is None:
        return None
    channel, action, digits = match.groups()
    value = int(digits) if digits is not None else 0
    if value > 1023:
        return None
    op = POT_WRITE if digits is not None else POT_ACTIONS[action]
    return struct.pack("<BBBH", POT, op, int(channel == "SENS"), value)


@dataclass
class Request:
    ident: int
    payload: bytes
    deadline: float
    retries: int = 0
    meta: bytes | None = None
    parts: dict = field(default_factory=dict)
    manual_gain: bool = False
    manual_status: bool = False
    manual_record: bool = False
    record_discarded: bool = False
    raw_end: int = RAW_PARTS
    raw_total: int = RAW_PARTS
    pack_tag: int = 0
    bits: int = 0
    batch_started: float = 0.0
    batch_first: int = 0
    raw_started: float = 0.0
    retried: bool = False
    raw_lease_deadline: float = math.inf
    trigger_step: int = 0
    display_only: bool = False


@dataclass(frozen=True)
class Snapshot:
    stamp: SampleTime
    sens: int
    mean_mv: float
    rms_mv: float
    codes: np.ndarray
    received_at: float
    adc_sum: int | None = None
    trigger_step: int = 0
    packed_bits: int = 0
    prefetched: bool = False

    @property
    def transport_note(self):
        if not self.packed_bits:
            return ""
        return f"无损 {packed_parts(self.packed_bits)} 片" + (" · 双缓冲" if self.prefetched else "")


class TmrWirelessLink:
    def __init__(self, write, *, capture_reply_seconds=CONTROL_REPLY_SECONDS,
                 capture_retries=1, fragment_idle_seconds=0.0, capture_period_seconds=1.0,
                 automatic_capture=True, raw_chunk_size=RAW_PARTS, preview_only=False, adaptive_raw=False):
        self.write = write
        self.capture_reply_seconds = capture_reply_seconds
        self.capture_retries = capture_retries
        self.fragment_idle_seconds = fragment_idle_seconds
        self.capture_period_seconds = capture_period_seconds
        self.automatic_capture = automatic_capture
        self.preview_only = preview_only
        self.want_raw = False
        self.field = False
        self.retries = self.timeouts = 0
        self.adaptive_raw = adaptive_raw
        self.initial_chunk = raw_chunk_size
        self.ident = secrets.randbelow(65535) + 1
        self.node = None
        self.reset()

    def reset(self):
        self.supported = None
        self.completed_id = None
        self.raw_chunk_size = self.initial_chunk
        self.raw_supported = None
        self.peak_capable = None
        self.pack_disabled = False
        self.roll = rolling.RollingHistory()
        self.roll_id = self.roll_due = self.roll_since = 0
        # Display choice is owned by the panel and survives a link reset.
        self.strategy = getattr(self, "strategy", "auto")
        if hasattr(self, "history"):
            self.history.__init__()
        self.arm_step = 0
        self.pending = None
        self.actual_sens = None
        self.auto_target = None
        self.range_retry_at = 0.0
        self.range_error = ""
        self.below_count = 0
        self.next_capture = 0.0
        self.latest = None
        self.fixed = fixed_calibration_sens(self.node)
        self.query_status = False
        self.message = ""
        self.adjusting = False
        self.pot_message = ""

    def bind(self, node, release=True):
        if node == self.node:
            return
        if self.supported and release:
            self.send(bytes([RELEASE]), time.monotonic())
        self.node = node
        self.reset()

    @property
    def streaming(self):
        return self.strategy == "stream"

    def stop_stream(self):
        if self.roll_id:
            self.write(self.node, self.roll_id, bytes([CAPTURE, 0]), rolling.STOP)
            self.roll_id = 0
        self.roll_due = 0

    def stream_tick(self, now):
        if not self.roll_id:
            self.roll_id = self.next_id()
            self.roll_since = now
        if now >= self.roll_due:
            self.write(self.node, self.roll_id, bytes([CAPTURE, 0]), rolling.START)
            self.roll_due = now + 1.
        last = self.roll.latest
        if now - max(self.roll_since, last.received_at if last else 0) > 2:
            self.message = "未收到连续流，请核对采集板固件或切换完整波形"

    def accept_stream(self, frame, now):
        if not self.streaming or not self.roll_id or frame.kind != WAVE or (
                frame.node_id, frame.scan_id) != (self.node, self.roll_id):
            return None
        try:
            sample = rolling.decode(frame, now)
        except ValueError:
            self.roll.rejected += 1
            return None
        if not self.roll.append(sample, self.node, self.field):
            return None
        self.actual_sens = sample.sens
        self.message = ""
        return sample

    @property
    def grouped(self):
        return self.strategy in ("stream", "full", "trigger") or (self.strategy == "auto" and self.peak_capable is False)

    def change_strategy(self, strategy):
        if self.strategy == strategy:
            return
        self.release_completed()
        self.stop_stream()
        self.roll = rolling.RollingHistory()
        self.strategy = strategy
        if self.pending and self.pending.payload[0] in (RAW_CAPTURE, CAPTURE):
            self.release_raw_request(self.pending)
            self.pending = None
        self.latest = None
        self.arm_step = 0
        self.next_capture = 0.
        self.message = ""
        if hasattr(self, "history"):
            self.history.__init__()

    def arm(self, step):
        if not self.peak_capable or self.strategy != "trigger" or self.adjusting or self.pending:
            return False
        if not 1 <= step <= 4095:
            return False
        self.arm_step = step
        self.latest = None
        if hasattr(self, "history"):
            self.history.__init__()
        self.next_capture = 0.
        self.message = "正在请求板端触发"
        return True

    def disarm(self):
        self.arm_step = 0
        if self.pending and self.pending.trigger_step:
            self.release_raw_request(self.pending)
            self.pending = None
        self.message = "已取消触发"

    def transmit_part(self, payload):
        pending = self.pending
        if pending.trigger_step:
            self.write(self.node, pending.ident, payload, 0x8000 | pending.trigger_step)
        elif pending.pack_tag:
            self.write(self.node, pending.ident, payload, pending.pack_tag)
        else:
            self.write(self.node, pending.ident, payload)

    def next_id(self):
        self.ident = self.ident % 65535 + 1
        return self.ident

    def reply_seconds(self, payload):
        return self.capture_reply_seconds if payload[0] in (CAPTURE, RAW_CAPTURE) else CONTROL_REPLY_SECONDS

    def release_completed(self):
        if self.completed_id is not None:
            self.write(self.node, self.completed_id, bytes([RAW_CAPTURE, 0, 0]))
            self.completed_id = None

    def release_raw_request(self, pending):
        if pending is not None and pending.payload[0] == RAW_CAPTURE:
            self.write(self.node, pending.ident, bytes([RAW_CAPTURE, 0, 0]))

    def send(self, payload, now, *, trigger_step=0, pipeline=False):
        if payload[0] in (RAW_CAPTURE, RELEASE, CAPTURE, SET_SENS, POT):
            self.stop_stream()
        if payload[0] == RAW_CAPTURE and not trigger_step:
            # A new scan id replaces the previous snapshot atomically on the board.
            self.completed_id = None
        else:
            self.release_completed()
        self.release_raw_request(self.pending)
        ident = self.next_id()
        self.pending = Request(ident, payload, now + self.reply_seconds(payload))
        if payload[0] == RAW_CAPTURE:
            if not trigger_step and self.peak_capable and not self.pack_disabled:
                self.pending.pack_tag = PIPE_TAG if pipeline else PACK_TAG
            self.pending.raw_started = self.pending.batch_started = now
            self.pending.raw_end = payload[1] + payload[2]
            if self.adaptive_raw or self.raw_chunk_size < RAW_PARTS:
                self.pending.raw_lease_deadline = now + RAW_LEASE_SECONDS
        self.pending.trigger_step = trigger_step
        self.transmit_part(payload)
        if payload[0] in (CAPTURE, RAW_CAPTURE):
            self.next_capture = now + self.capture_period_seconds

    def request_status(self):
        if self.supported is False:
            self.supported = None
        self.query_status = True
        self.next_capture = 0.0

    def request_raw(self, now, *, manual):
        if not self.supported or self.pending or self.raw_supported is False or self.actual_sens is None:
            return False
        self.send(bytes([RAW_CAPTURE, 0, self.raw_chunk_size]), now)
        self.pending.manual_record = manual
        return True

    def request_gain(self, sens, now):
        if self.arm_step or not self.supported or self.adjusting or sens not in (SENS_LOW, SENS_WIDE):
            return False
        if self.pending and (not self.automatic_capture or self.pending.payload[0] not in (CAPTURE, RAW_CAPTURE)):
            return False
        self.latest = None
        self.pot_message = ""
        self.send(struct.pack("<BH", SET_SENS, sens), now)
        self.pending.manual_gain = True
        self.message = f"正在写入 SENS {sens:04d}，等待采集板回读"
        return True

    def set_fixed(self, sens):
        calibration_sens = fixed_calibration_sens(self.node)
        if calibration_sens is not None and sens not in (None, calibration_sens):
            return False
        self.fixed = calibration_sens or sens
        self.auto_target = None
        self.below_count = 0
        self.range_retry_at = 0.0
        self.range_error = ""
        return True

    def send_pot(self, command, now):
        payload = pot_payload(command)
        if payload is None:
            self.pot_message = "指令格式有误。SENS/ZERO 的写入范围为 0–1023。"
        elif self.arm_step:
            self.pot_message = "请先取消触发等待。"
        elif not self.supported:
            self.pot_message = "请等待采集板完成蓝牙连接和档位回读。"
        elif self.pending and (not self.automatic_capture or self.pending.payload[0] not in (CAPTURE, RAW_CAPTURE)):
            self.pot_message = "正在等待上一条指令，请收到回执后再发。"
        elif not self.adjusting and payload[1] not in (POT_ENTER, POT_EXIT):
            self.pot_message = "请先发 CMD+OK 进入调节模式。"
        else:
            self.send(payload, now)
            self.pot_message = f"已发送 {command}，等待采集板回执。"
            return True
        return False

    def tick(self, now):
        if self.node is None or self.supported is False:
            return
        pending = self.pending
        if pending is not None:
            if now >= pending.raw_lease_deadline:
                self.fail(f"原始波形缓存超时（{len(pending.parts)}/{pending.raw_total} 片）", now)
                return
            if now < pending.deadline:
                return
            if pending.trigger_step and not pending.parts and self.message == "板端等待触发":
                self.transmit_part(pending.payload)
                self.message = "正在确认板端状态"
                pending.deadline = now + self.capture_reply_seconds
                return
            op = pending.payload[0]
            retry_limit = self.capture_retries if op in (CAPTURE, RAW_CAPTURE) else 1
            if pending.retries < retry_limit:
                payload = pending.payload
                if op == CAPTURE:
                    payload = bytes([CAPTURE, ALL_PARTS ^ sum(1 << part for part in pending.parts)])
                elif op == RAW_CAPTURE:
                    pending.retried = True
                    missing = [part for part in range(pending.raw_end) if part not in pending.parts]
                    payload = bytes([RAW_CAPTURE, missing[0], missing[-1] - missing[0] + 1])
                    if self.adaptive_raw or self.raw_chunk_size < RAW_PARTS:
                        pending.raw_lease_deadline = now + RAW_LEASE_SECONDS
                self.transmit_part(payload)
                pending.deadline = now + self.reply_seconds(payload)
                pending.retries += 1
                self.retries += 1
            else:
                self.timeouts += 1
                if op == STATUS:
                    message = "STATUS 超时 · 采集板未回读档位" if pending.manual_status else "档位回读超时 · 自动重试"
                elif op == CAPTURE:
                    message = f"波形接收超时（{len(pending.parts)}/{PARTS} 片）· 自动重试"
                elif op == RAW_CAPTURE:
                    message = f"原始波形接收超时（{len(pending.parts)}/{pending.raw_total} 片）"
                else:
                    message = "采集板回执超时"
                if op == RAW_CAPTURE and not self.grouped and self.raw_supported is None and self.automatic_capture:
                    self.use_legacy_preview(now, message)
                else:
                    self.fail(message, now)
            return
        if now < self.next_capture:
            return
        if self.supported is None or self.query_status:
            manual_status = self.query_status
            self.query_status = False
            self.send(bytes([STATUS]), now)
            self.pending.manual_status = manual_status
        else:
            desired = self.fixed or self.auto_target
            if desired is None and not (self.field or self.preview_only) and self.actual_sens not in (SENS_LOW, SENS_WIDE):
                desired = SENS_LOW
            if (not self.field and not self.preview_only and not self.adjusting and desired is not None and self.actual_sens != desired
                    and now >= self.range_retry_at):
                self.send(struct.pack("<BH", SET_SENS, desired), now)
                self.message = f"正在无线切换 SENS {desired:04d}"
            elif self.streaming and (not self.want_raw or self.raw_supported is False):
                if not self.adjusting:
                    self.stream_tick(now)
            elif self.strategy == "trigger":
                if not self.peak_capable:
                    self.message = "需新版采集板固件，触发未开启"
                elif self.arm_step:
                    self.send(bytes([RAW_CAPTURE, 0, self.raw_chunk_size]), now, trigger_step=self.arm_step)
                return
            elif self.grouped:
                if self.raw_supported is False:
                    self.message = "当前设备不支持原始组，未回退到平均预览"
                    return
                if not self.adjusting:
                    self.send(bytes([RAW_CAPTURE, 0, self.raw_chunk_size]), now,
                              pipeline=self.adaptive_raw and not self.want_raw)
                    self.pending.display_only = True
            elif not self.automatic_capture:
                return
            elif self.raw_supported is False or (self.preview_only and not self.want_raw):
                self.send(bytes([CAPTURE, ALL_PARTS]), now)
            else:
                self.send(bytes([RAW_CAPTURE, 0, self.raw_chunk_size]), now)

    def use_legacy_preview(self, now, message):
        self.release_raw_request(self.pending)
        self.pending = None
        self.raw_supported = False
        self.next_capture = now
        self.message = message

    def fail(self, message, now, unsupported=False):
        pending = self.pending
        if pending is None:
            return
        self.release_raw_request(pending)
        self.pending = None
        self.message = message
        if self.adaptive_raw and pending.payload[0] == RAW_CAPTURE:
            self.raw_chunk_size = 12
        if pending.trigger_step:
            self.arm_step = 0
        self.below_count = 0
        self.auto_target = None
        self.next_capture = now + (STATUS_RETRY_SECONDS if self.supported is None else 0.6)
        if pending.payload[0] == POT:
            self.pot_message = message
        if self.supported is None and unsupported:
            self.supported = False
        elif pending.payload[0] == SET_SENS:
            self.range_retry_at = now + RANGE_RETRY_SECONDS
            self.range_error = message
            self.next_capture = now
            self.actual_sens = None

    def accept(self, frame, now):
        pending = self.pending
        if pending is None or (frame.node_id, frame.scan_id) != (self.node, pending.ident):
            return None
        if frame.kind == 0x81:
            status = frame.payload[1] if len(frame.payload) == 2 else None
            if pending.payload[0] == RAW_CAPTURE and status in (0x03, 0x04, 0x07):
                if self.automatic_capture and not self.grouped:
                    self.use_legacy_preview(now, "当前链路只支持 640 点兼容预览")
                elif status in (0x04, 0x07):
                    self.raw_supported = False
                    self.fail("当前链路不支持 8192 点原始波形", now)
                else:
                    self.fail("接收器暂未受理原始波形请求", now)
                return None
            unsupported = status in (0x04, 0x07)
            reason = MULTI_STATUS_NAMES.get(status, "暂未受理")
            self.fail(f"接收器回报 · {reason}", now, unsupported)
            return None
        if frame.flags:
            return None
        op = pending.payload[0]
        if frame.kind == REPLY and frame.seq == 0 and len(frame.payload) == 4 and op != CAPTURE:
            kind, result, sens = struct.unpack("<BBH", frame.payload)
            if kind != op or sens > 1023:
                return None
            if op == RAW_CAPTURE:
                if result == 0x62 and pending.trigger_step and not pending.parts:
                    # Poll with the same scan id before the 3.5 s board lease expires.
                    pending.deadline = now + 1.0
                    pending.raw_lease_deadline = now + RAW_LEASE_SECONDS
                    pending.retries = 0
                    self.message = "板端等待触发"
                    return None
                if result:
                    self.fail("采集板未能完成原始波形采样", now)
                return None
            if op == POT:
                self.accept_pot_reply(pending.payload, result, sens)
                return None
            if op == STATUS and result in (0, 0x61):
                self.peak_capable = result == 0x61
                result = 0
            if result or (op == SET_SENS and sens != int.from_bytes(pending.payload[1:], "little")):
                self.fail(f"SENS 回读未确认 · 采集板回报 {sens:04d}", now)
                return None
            if (op == STATUS and self.supported is None and fixed_calibration_sens(self.node) is not None
                    and sens in (SENS_LOW, SENS_WIDE)):
                self.fixed = sens
            self.actual_sens = sens
            self.supported = True
            self.auto_target = None
            if op == SET_SENS:
                if pending.manual_gain:
                    self.fixed = sens
                self.range_error = ""
                self.range_retry_at = 0.0
            self.below_count = 0
            self.pending = None
            self.message = (f"STATUS 回读 · 采集板 SENS {sens:04d}" if pending.manual_status else
                            f"采集板确认 SENS {sens:04d}")
        elif frame.kind == WAVE and op == CAPTURE:
            return self.accept_wave(frame, now)
        elif frame.kind == RAW_WAVE and op == RAW_CAPTURE:
            return self.accept_raw_wave(frame, now)
        return None

    def accept_pot_reply(self, payload, result, value):
        self.pending = None
        action, address = payload[1:3]
        if result:
            self.pot_message = "请先发 CMD+OK。" if result == 2 else "采集板未能确认调节结果。"
            return
        if action == POT_WRITE and value != int.from_bytes(payload[3:], "little"):
            self.pot_message = f"调节值与板端回读不符 · {value:04d}"
            return
        if action in (POT_ENTER, POT_EXIT):
            self.adjusting = action == POT_ENTER
            self.pot_message = "已进入调节模式 · 自动量程暂停" if self.adjusting else "已退出调节模式"
            self.below_count = 0
            self.auto_target = None
            return
        label = "SENS" if address else "ZERO"
        suffix = " · 已回读保存值" if action == POT_SAVE else " · 已回读"
        self.pot_message = f"{label} {value:04d}{suffix}"
        if action != POT_SAVE:
            self.latest = None
            if address:
                self.actual_sens = value
        if address and self.actual_sens == value and value in (SENS_LOW, SENS_WIDE):
            self.fixed = value
            self.below_count = 0
            self.auto_target = None
            self.range_retry_at = 0.0
            self.range_error = ""

    def accept_wave(self, frame, now):
        pending = self.pending
        if not 0 <= frame.seq < PARTS or len(frame.payload) != WAVE_SIZE:
            return None
        meta = frame.payload[:META.size]
        if pending.meta is not None and meta != pending.meta:
            return None
        fields = META.unpack(meta)
        stamp = SampleTime(*fields[:6])
        sens, factor, total, squares = fields[6:]
        if (sens > 1023 or stamp.state > 2 or bool(stamp.utc_ms) != bool(stamp.state)
                or factor not in (1, 4) or total > FULL_WINDOW * ADC_MAX * factor
                or not total * total <= squares * FULL_WINDOW <= FULL_WINDOW**2 * (ADC_MAX * factor)**2):
            return None
        pending.meta = meta
        if self.fragment_idle_seconds and frame.seq not in pending.parts:
            pending.deadline = max(pending.deadline, now + self.fragment_idle_seconds)
        part = frame.payload[META.size:]
        if frame.seq in pending.parts and part != pending.parts[frame.seq]:
            self.fail("同组重复分片数据不一致", now)
            return None
        pending.parts[frame.seq] = part
        if len(pending.parts) != PARTS:
            return None

        codes = np.frombuffer(b"".join(pending.parts[i] for i in range(PARTS)), dtype="<u2")
        if np.any(codes > ADC_MAX * 16):
            self.fail("采集板波形超出 ADC 范围", now)
            return None
        return self.complete_snapshot(stamp, sens, factor, total, squares, codes, now)

    def accept_raw_wave(self, frame, now):
        pending = self.pending
        part = frame.seq
        if now >= pending.raw_lease_deadline:
            self.fail(f"原始波形缓存超时（{len(pending.parts)}/{pending.raw_total} 片）", now)
            return None
        if not 0 <= part < pending.raw_end:
            return None
        if part == 0:
            expected = META.size
        else:
            expected = 2 * min(RAW_POINTS, FULL_WINDOW - (part - 1) * RAW_POINTS)
        if len(frame.payload) != expected:
            return None
        if part in pending.parts:
            if frame.payload != pending.parts[part]:
                self.fail("同组原始分片不一致，已拒绝该组", now)
            return None
        if part == 0 and frame.payload[27] & 0x80:
            bits = (frame.payload[27] >> 3) & 15
            if (not pending.pack_tag or not 1 <= bits <= 14 or (frame.payload[27] & 7) not in (1, 4)
                    or any(seq >= packed_parts(bits) for seq in pending.parts)):
                self.pack_disabled = True
                self.fail("无损波形格式无效，下一组改用原始传输", now)
                return None
            pending.bits = bits
            pending.raw_total = packed_parts(bits)
            pending.raw_end = min(pending.raw_end, pending.raw_total)
        self.raw_supported = True
        pending.parts[part] = frame.payload
        pending.deadline = now + RAW_IDLE_SECONDS
        budget = self.raw_chunk_size
        if len(pending.parts) == pending.raw_end and self.adaptive_raw:
            # Limit each range separately. A request refreshes the board's 3.5 s
            # snapshot lease. Probe with a short batch before using a full request.
            elapsed = max(0.001, now - pending.batch_started)
            size = pending.raw_end - pending.batch_first
            budget = int(2.35 * size / elapsed)
            if pending.retried or elapsed > 2.65:
                self.raw_chunk_size = budget = 12
            elif not pending.trigger_step and size >= 12:
                self.raw_chunk_size = 24 if budget >= 22 else 12
            budget = max(12, budget)
        if len(pending.parts) != pending.raw_total:
            if len(pending.parts) == pending.raw_end:
                first = pending.raw_end
                count = min(budget, pending.raw_total - first)
                pending.batch_first = first
                pending.batch_started = now
                pending.raw_end += count
                pending.raw_lease_deadline = now + RAW_LEASE_SECONDS
                pending.deadline = now + self.capture_reply_seconds
                pending.retries = 0
                self.transmit_part(bytes([RAW_CAPTURE, first, count]))
            return None
        fields = META.unpack(pending.parts[0])
        stamp = SampleTime(*fields[:6])
        sens, factor, total, squares = fields[6:]
        data = b"".join(pending.parts[i] for i in range(1, pending.raw_total))
        prefetched = False
        if pending.bits:
            factor &= 7
            try:
                codes, prefetched = decode_packed(data, pending.bits)
                if prefetched and pending.pack_tag != PIPE_TAG:
                    raise ValueError("本次请求不允许预采集")
            except ValueError as exc:
                self.pack_disabled = True
                self.fail(f"{exc}，下一组改用原始传输", now)
                return None
        else:
            codes = np.frombuffer(data, dtype="<u2")
        if (sens > 1023 or stamp.state > 2 or bool(stamp.utc_ms) != bool(stamp.state)
                or factor not in (1, 4) or np.any(codes > ADC_MAX * factor)):
            self.fail("原始波形的采样信息或 ADC 范围无效", now)
            return None
        samples = codes.astype(np.int64)
        if int(samples.sum()) != total or int(samples @ samples) != squares:
            self.fail("原始波形与采集板统计不一致", now)
            return None
        if pending.trigger_step:
            if abs(int(codes[4096])-int(codes[4095])) < pending.trigger_step * factor:
                self.fail("中心点未达到触发阈值，已拒绝该组", now)
                return None
            self.arm_step = 0
        if (self.adaptive_raw and pending.display_only and not pending.trigger_step
                and self.strategy == "full" and now >= self.next_capture):
            self.completed_id = pending.ident
            if not pending.retried and now - pending.raw_started < 1.65:
                self.raw_chunk_size = RAW_PARTS
        else:
            self.release_raw_request(pending)
        return self.complete_snapshot(stamp, sens, factor, total, squares, codes, now,
                                      adc_sum=factor, trigger_step=pending.trigger_step,
                                      packed_bits=pending.bits, prefetched=prefetched)

    def complete_snapshot(self, stamp, sens, factor, total, squares, codes, now, *, adc_sum=None, trigger_step=0,
                          packed_bits=0, prefetched=False):
        scale = ADC_REFERENCE_MV / (ADC_MAX * factor)
        mean_mv = scale * total / FULL_WINDOW
        rms_mv = scale * math.sqrt(squares * FULL_WINDOW - total * total) / FULL_WINDOW
        previous = self.latest
        self.latest = Snapshot(stamp, sens, mean_mv, rms_mv, codes, now, adc_sum, trigger_step,
                               packed_bits, prefetched)
        self.actual_sens = sens
        if self.streaming:
            self.next_capture = now
        if sens in (SENS_LOW, SENS_WIDE) and sens == self.fixed:
            self.range_error = ""
            self.range_retry_at = 0.0
        self.pending = None
        self.message = "已触发 · 第 4097 点 · 40 ms" if trigger_step else ""
        if previous is None or previous.sens != sens or now - previous.received_at > 1.75:
            self.below_count = 0
        if self.fixed is None and not self.adjusting and not self.preview_only and not self.field and not self.grouped:
            if sens == SENS_LOW and rms_mv > RANGE_UP_MV:
                self.auto_target = SENS_WIDE
            elif sens == SENS_WIDE:
                self.below_count = self.below_count + 1 if rms_mv < RANGE_DOWN_MV else 0
                if self.below_count >= 2:
                    self.auto_target = SENS_LOW
        return stamp

"""Request one complete ADC window at a time and retry only missing fragments."""

from dataclasses import dataclass, field
import math
import re
import secrets
import struct
import time

import numpy as np

from sensor_waveform_viewer import MULTI_STATUS_NAMES, SampleTime
from tmr_current import ADC_MAX, ADC_REFERENCE_MV, FULL_WINDOW, SENS_LOW, SENS_WIDE, fixed_calibration_sens


COMMAND, REPLY, WAVE = 0x1B, 0xB0, 0xB1
STATUS, CAPTURE, SET_SENS, RELEASE, SET_MODE, POT = 1, 2, 3, 4, 5, 6
POT_ENTER, POT_EXIT, POT_SAVE, POT_WRITE = 0x10, 0x11, 2, 0xB
POT_ACTIONS = {"UPTIME": 4, "DNTIME": 0xC, "UPSTEP": 6, "DNSTEP": 0xE,
               "SAVE": POT_SAVE, "RSET": 1}
PARTS = 8
POINTS = 80
ALL_PARTS = (1 << PARTS) - 1
META = struct.Struct("<QIIIIBHBIQ")
WAVE_SIZE = META.size + 2 * POINTS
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


@dataclass(frozen=True)
class Snapshot:
    stamp: SampleTime
    sens: int
    mean_mv: float
    rms_mv: float
    codes: np.ndarray
    received_at: float


class TmrWirelessLink:
    def __init__(self, write, *, capture_reply_seconds=CONTROL_REPLY_SECONDS,
                 capture_retries=1, fragment_idle_seconds=0.0, capture_period_seconds=1.0):
        self.write = write
        self.capture_reply_seconds = capture_reply_seconds
        self.capture_retries = capture_retries
        self.fragment_idle_seconds = fragment_idle_seconds
        self.capture_period_seconds = capture_period_seconds
        self.ident = secrets.randbelow(65535) + 1
        self.node = None
        self.reset()

    def reset(self):
        self.supported = None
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

    def next_id(self):
        self.ident = self.ident % 65535 + 1
        return self.ident

    def reply_seconds(self, payload):
        return self.capture_reply_seconds if payload[0] == CAPTURE else CONTROL_REPLY_SECONDS

    def send(self, payload, now):
        ident = self.next_id()
        self.pending = Request(ident, payload, now + self.reply_seconds(payload))
        self.write(self.node, ident, payload)
        if payload[0] == CAPTURE:
            self.next_capture = now + self.capture_period_seconds

    def request_status(self):
        if self.supported is False:
            self.supported = None
        self.query_status = True
        self.next_capture = 0.0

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
        elif not self.supported:
            self.pot_message = "请等待采集板完成蓝牙连接和档位回读。"
        elif self.pending and self.pending.payload[0] != CAPTURE:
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
            if now < pending.deadline:
                return
            retry_limit = self.capture_retries if pending.payload[0] == CAPTURE else 1
            if pending.retries < retry_limit:
                payload = pending.payload
                if payload[0] == CAPTURE:
                    payload = bytes([CAPTURE, ALL_PARTS ^ sum(1 << part for part in pending.parts)])
                self.write(self.node, pending.ident, payload)
                pending.deadline = now + self.reply_seconds(payload)
                pending.retries += 1
            else:
                op = pending.payload[0]
                if op == STATUS:
                    message = "档位回读超时 · 自动重试"
                elif op == CAPTURE:
                    message = f"波形接收超时（{len(pending.parts)}/{PARTS} 片）· 自动重试"
                else:
                    message = "采集板回执超时"
                self.fail(message, now)
            return
        if now < self.next_capture:
            return
        if self.supported is None or self.query_status:
            self.query_status = False
            self.send(bytes([STATUS]), now)
        else:
            desired = self.fixed or self.auto_target
            if desired is None and self.actual_sens not in (SENS_LOW, SENS_WIDE):
                desired = SENS_LOW
            if (not self.adjusting and desired is not None and self.actual_sens != desired
                    and now >= self.range_retry_at):
                self.send(struct.pack("<BH", SET_SENS, desired), now)
                self.message = f"正在无线切换 SENS {desired:04d}"
            else:
                self.send(bytes([CAPTURE, ALL_PARTS]), now)

    def fail(self, message, now, unsupported=False):
        pending = self.pending
        if pending is None:
            return
        self.pending = None
        self.message = message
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
            if op == POT:
                self.accept_pot_reply(pending.payload, result, sens)
                return None
            if result or (op == SET_SENS and sens != int.from_bytes(pending.payload[1:], "little")):
                self.fail(f"换档未确认 · 采集板回报 SENS {sens:04d}", now)
                return None
            self.actual_sens = sens
            self.supported = True
            self.auto_target = None
            if op == SET_SENS:
                self.range_error = ""
                self.range_retry_at = 0.0
            self.below_count = 0
            self.pending = None
            self.message = f"采集板确认 SENS {sens:04d}"
        elif frame.kind == WAVE and op == CAPTURE:
            return self.accept_wave(frame, now)
        return None

    def accept_pot_reply(self, payload, result, value):
        self.pending = None
        action, address = payload[1:3]
        if result:
            self.pot_message = "请先发 CMD+OK。" if result == 2 else "采集板未能确认调节结果。"
            return
        if action in (POT_ENTER, POT_EXIT):
            self.adjusting = action == POT_ENTER
            self.pot_message = "已进入调节模式 · 自动量程暂停" if self.adjusting else "已退出调节模式"
            self.below_count = 0
            self.auto_target = None
            self.fixed = fixed_calibration_sens(self.node)
            return
        label = "SENS" if address else "ZERO"
        suffix = " · 已回读保存值" if action == POT_SAVE else " · 已回读"
        self.pot_message = f"{label} {value:04d}{suffix}"
        if action != POT_SAVE:
            self.latest = None
            if address:
                self.actual_sens = value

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
        pending.parts[frame.seq] = frame.payload[META.size:]
        if len(pending.parts) != PARTS:
            return None

        codes = np.frombuffer(b"".join(pending.parts[i] for i in range(PARTS)), dtype="<u2")
        if np.any(codes > ADC_MAX * 16):
            self.fail("采集板波形超出 ADC 范围", now)
            return None
        scale = ADC_REFERENCE_MV / (ADC_MAX * factor)
        mean_mv = scale * total / FULL_WINDOW
        rms_mv = scale * math.sqrt(squares * FULL_WINDOW - total * total) / FULL_WINDOW
        previous = self.latest
        self.latest = Snapshot(stamp, sens, mean_mv, rms_mv, codes, now)
        self.actual_sens = sens
        if sens in (SENS_LOW, SENS_WIDE) and sens == self.fixed:
            self.range_error = ""
            self.range_retry_at = 0.0
        self.pending = None
        self.message = ""
        if previous is None or previous.sens != sens or now - previous.received_at > 1.75:
            self.below_count = 0
        if self.fixed is None and not self.adjusting:
            if sens == SENS_LOW and rms_mv > RANGE_UP_MV:
                self.auto_target = SENS_WIDE
            elif sens == SENS_WIDE:
                self.below_count = self.below_count + 1 if rms_mv < RANGE_DOWN_MV else 0
                if self.below_count >= 2:
                    self.auto_target = SENS_LOW
        return stamp

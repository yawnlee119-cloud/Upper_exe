"""Read-only Air780EGG telemetry received over the relay's USB port."""
import struct
import time
from typing import NamedTuple

from PyQt5 import QtWidgets


AIR_STATUS = 0xA4
WIRE = struct.Struct("<6B6I")
TIMEOUT = 15


class Snapshot(NamedTuple):
    schema: int
    mqtt: int
    gnss: int
    major: int
    minor: int
    patch: int
    baud: int
    rx: int
    frames: int
    discarded: int
    sent: int
    acknowledged: int


class AirStatusButton(QtWidgets.QPushButton):
    def __init__(self, parent):
        super().__init__(parent)
        self.dialog = QtWidgets.QDialog(parent)
        self.dialog.setWindowTitle("Air780EGG 工作状态")
        self.dialog.setMinimumWidth(345)
        form = QtWidgets.QFormLayout(self.dialog)
        self.fields = {}
        for key in ("状态", "Air 固件", "业务串口", "UART 接收", "有效帧", "丢弃字节",
                    "GNSS 授时", "MQTT 连接", "提交上传", "MQTT 已确认", "最近状态报文"):
            label = QtWidgets.QLabel()
            form.addRow(key, label)
            self.fields[key] = label
        self.clicked.connect(self.open_details)
        self.begin("disconnected")

    def open_details(self):
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def begin(self, source):
        self.source = source
        self.opened = time.monotonic()
        self.received = None
        self.trace = None
        self.snapshot = None
        self.bad_input = False
        self.refresh()

    def observe(self, frame):
        if self.source == "live" and frame.node_id == 0 and frame.scan_id == 0:
            if (frame.kind == 0xA3 and frame.flags == 0 and len(frame.payload) == 9
                    and frame.payload[:3] == b"\x00\x18\x00" and frame.payload[5] == 34):
                # A relay trace of an inbound UTC command. PC UTC uses scan_id 0x5043.
                self.trace = time.monotonic()
            if frame.kind == AIR_STATUS and frame.flags == 0 and len(frame.payload) == WIRE.size:
                item = Snapshot(*WIRE.unpack(frame.payload))
                if item.schema == 1 and item.mqtt <= 2 and item.gnss <= 2 and item.baud:
                    now = time.monotonic()
                    old = self.snapshot
                    self.bad_input = item.rx > 0 and item.frames == 0
                    if old and now - self.received < TIMEOUT and item.rx >= old.rx and item.frames >= old.frames:
                        self.bad_input |= item.rx > old.rx and item.frames == old.frames and item.discarded > old.discarded
                    self.snapshot, self.received = item, now
                    self.refresh()
        return frame.kind == AIR_STATUS

    def refresh(self):
        now = time.monotonic()
        values = {}
        live = self.received is not None and now - self.received < TIMEOUT
        if self.source == "replay":
            state = "日志回放"
        elif self.source != "live":
            state = "串口未连接"
        elif live:
            s = self.snapshot
            mqtt = ("连接中", "已连接", "未连接")[s.mqtt]
            state = "串口无有效帧" if self.bad_input else ("等待串口数据" if not s.rx else "MQTT " + mqtt)
            values.update({
                "Air 固件": f"{s.major:03}.{s.minor:03}.{s.patch:03}",
                "业务串口": f"UART1 · {s.baud:,} baud",
                "UART 接收": f"{s.rx:,} B", "有效帧": f"{s.frames:,} 帧", "丢弃字节": f"{s.discarded:,} B",
                "GNSS 授时": ("未授时", "有效", "保持")[s.gnss], "MQTT 连接": mqtt,
                "提交上传": f"{s.sent:,} 条", "MQTT 已确认": f"{s.acknowledged:,} 批",
            })
        elif self.received is not None:
            state = "状态超时"
        elif self.trace is not None and now - self.trace < 4:
            state = "仅见授时报文"
        else:
            state = "等待状态" if now - self.opened < TIMEOUT else "未收到状态"
        values["状态"] = state
        if self.received is not None:
            values["最近状态报文"] = f"{int(now - self.received)} s 前"
        for key, label in self.fields.items():
            label.setText(values.get(key, "—"))
        self.setText("Air780EGG · " + state)
        self.setToolTip("查看串口收帧、GNSS 授时和 MQTT 上传状态")

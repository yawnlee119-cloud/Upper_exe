"""TMR command entry with wireless dispatch and optional acquisition-board UART."""

import re
import time

from sensor_waveform_viewer import QtCore, QtGui, QtWidgets, SerialWorker, list_ports


class TmrSerialCommands(QtWidgets.QWidget):
    open_port = QtCore.pyqtSignal(str, int)
    close_port = QtCore.pyqtSignal()
    write = QtCore.pyqtSignal(bytes)
    wave_received = QtCore.pyqtSignal(str)
    gain_changed = QtCore.pyqtSignal()
    direct_closed = QtCore.pyqtSignal()

    def __init__(self, receiver_port, wireless_send, parent=None):
        super().__init__(parent)
        self.receiver_port = receiver_port
        self.wireless_send = wireless_send
        self.thread = None
        self.worker = None
        self.connected = False
        self.opening = False
        self.clock_ready = False
        self.partial_line = b""
        self.wave_lines = None
        self.sens_target = None
        self.waiting_sens_status = False
        self.rdac_reply = None
        self.sens_timeout = QtCore.QTimer(self)
        self.sens_timeout.setSingleShot(True)
        self.sens_timeout.timeout.connect(self.on_sens_timeout)

        self.setObjectName("tmrCommandBar")
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QtWidgets.QLabel("指令"))
        self.command = QtWidgets.QLineEdit()
        self.command.setFont(QtGui.QFont("Consolas", 10))
        self.command.setPlaceholderText("STATUS / SET SENS / CMD+…")
        self.command.setFixedWidth(168)
        self.command.setToolTip(
            "STATUS　回读采集板实际档位\n"
            "SET SENS 0032 / SET SENS 0512　直接写入并回读档位\n"
            "CMD+OK　进入调节模式；CMD+EXIT　退出调节模式\n"
            "CMD+SENS+W+0032 / CMD+ZERO+W+0256　调节当前值\n"
            "CMD+SENS+SAVE / CMD+ZERO+SAVE　保存对应设置\n"
            "SET BLE 06 / SET BLE 07　切换波形与多节点锁相模式"
        )
        self.command.returnPressed.connect(self.send_entry)
        layout.addWidget(self.command)
        self.send_button = QtWidgets.QPushButton("发送")
        self.send_button.clicked.connect(self.send_entry)
        layout.addWidget(self.send_button)
        self.route = QtWidgets.QLabel("蓝牙")
        self.route.setToolTip("电脑通过顶部接收器串口发送，接收器再经蓝牙转发。")
        layout.addWidget(self.route)
        self.feedback = QtWidgets.QLabel(self)
        self.feedback.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.feedback.hide()
        self.tools_button = QtWidgets.QPushButton("采集板直连…")
        self.tools_button.clicked.connect(self.show_direct_tools)
        layout.addWidget(self.tools_button)

        self.direct_dialog = QtWidgets.QDialog(self)
        self.direct_dialog.setWindowTitle("采集板直连调试")
        self.direct_dialog.resize(670, 310)
        self.direct_dialog.finished.connect(self.close_direct_port)
        direct = QtWidgets.QVBoxLayout(self.direct_dialog)
        port_bar = QtWidgets.QHBoxLayout()
        port_bar.addWidget(QtWidgets.QLabel("USB 转 TTL"))
        self.ports = QtWidgets.QComboBox()
        port_bar.addWidget(self.ports, 1)
        self.refresh_button = QtWidgets.QPushButton("刷新")
        self.refresh_button.clicked.connect(self.refresh_ports)
        port_bar.addWidget(self.refresh_button)
        self.connect_button = QtWidgets.QPushButton("连接采集板")
        self.connect_button.clicked.connect(self.toggle_connection)
        port_bar.addWidget(self.connect_button)
        direct.addLayout(port_bar)
        direct.addWidget(QtWidgets.QLabel("115200 baud / 8N1 · TTL 的 TX 接采集板 RX，RX 接 TX，并共地"))
        controls = QtWidgets.QHBoxLayout()
        self.direct_sens = QtWidgets.QComboBox()
        for value in (32, 512):
            self.direct_sens.addItem(f"SENS {value:04d}", value)
        controls.addWidget(self.direct_sens)
        self.direct_apply = QtWidgets.QPushButton("写入并回读")
        self.direct_apply.clicked.connect(self.write_direct_sens)
        controls.addWidget(self.direct_apply)
        self.direct_status = QtWidgets.QPushButton("读取档位")
        self.direct_status.clicked.connect(lambda: self.send_direct("STATUS"))
        controls.addWidget(self.direct_status)
        self.direct_entry = QtWidgets.QLineEdit()
        self.direct_entry.setPlaceholderText("STATUS / CMD+SENS+W+0512 / CMD+SENS+SAVE")
        self.direct_entry.returnPressed.connect(self.send_direct_entry)
        controls.addWidget(self.direct_entry, 1)
        self.direct_send = QtWidgets.QPushButton("发送")
        self.direct_send.clicked.connect(self.send_direct_entry)
        controls.addWidget(self.direct_send)
        direct.addLayout(controls)
        self.direct_feedback = QtWidgets.QLabel("请选择采集板的 USB 转 TTL 串口")
        self.direct_feedback.setWordWrap(True)
        direct.addWidget(self.direct_feedback)
        self.direct_controls = (self.direct_sens, self.direct_apply, self.direct_status,
                                self.direct_entry, self.direct_send)
        self.update_direct_controls()

        logs = QtWidgets.QTabWidget()
        self.log = self.add_log(logs, "操作记录")
        self.raw = self.add_log(logs, "原始回执")
        direct.addWidget(logs, 1)

    @staticmethod
    def add_log(tabs, title):
        log = QtWidgets.QPlainTextEdit()
        log.setReadOnly(True)
        log.setMaximumBlockCount(500)
        tabs.addTab(log, title)
        return log

    def show_direct_tools(self):
        self.refresh_ports()
        self.direct_dialog.show()
        self.direct_dialog.raise_()
        self.direct_dialog.activateWindow()

    def hideEvent(self, event):
        super().hideEvent(event)
        if self.direct_dialog.isVisible():
            self.direct_dialog.close()
        else:
            self.close_direct_port()

    def close_direct_port(self):
        if self.connected or self.opening:
            self.close_port.emit()

    def refresh_ports(self):
        if self.connected or self.opening:
            return
        selected = self.ports.currentData()
        excluded = self.receiver_port()
        self.ports.clear()
        self.ports.addItem("选择 USB 转 TTL 串口")
        for port in sorted(list_ports.comports(), key=lambda item: item.device):
            if port.device != excluded:
                self.ports.addItem(f"{port.device} · {port.description}", port.device)
        self.ports.setCurrentIndex(max(0, self.ports.findData(selected)) if selected else 0)

    def toggle_connection(self):
        if self.connected:
            self.close_port.emit()
            return
        port = self.ports.currentData()
        if not port or port == self.receiver_port():
            self.note("请选择直连采集板的 USB 转 TTL 串口。")
            return
        if self.thread is None:
            self.thread = QtCore.QThread(self)
            self.worker = SerialWorker()
            self.worker.moveToThread(self.thread)
            self.thread.finished.connect(self.worker.deleteLater)
            self.open_port.connect(self.worker.open_port)
            self.close_port.connect(self.worker.close_port)
            self.write.connect(self.worker.write)
            self.worker.state_changed.connect(self.on_serial_state)
            self.worker.error.connect(self.note)
            self.worker.bytes_received.connect(self.on_bytes)
            self.thread.start()
        self.opening = True
        self.connect_button.setEnabled(False)
        self.open_port.emit(port, 115200)

    def on_serial_state(self, connected, description):
        was_connected = self.connected
        self.opening = False
        self.connected = connected
        self.clock_ready = False
        self.partial_line = b""
        self.wave_lines = None
        self.rdac_reply = None
        self.finish_direct_sens()
        self.ports.setEnabled(not connected)
        self.refresh_button.setEnabled(not connected)
        self.connect_button.setEnabled(True)
        self.connect_button.setText("断开采集板" if connected else "连接采集板")
        self.route.setText("采集板直连" if connected else "蓝牙")
        self.route.setToolTip("当前指令直接送到采集板 USB 转 TTL 串口。" if connected else
                              "电脑通过顶部接收器串口发送，接收器再经蓝牙转发。")
        if connected:
            self.note(f"{description} 已连接，正在查询采集板。")
            self.send("STATUS")
        elif was_connected:
            self.note("采集板串口已断开。")
            self.direct_closed.emit()

    def shutdown(self):
        if self.thread is not None and self.thread.isRunning():
            QtCore.QMetaObject.invokeMethod(self.worker, "close_port", QtCore.Qt.BlockingQueuedConnection)
            self.thread.quit()
            self.thread.wait()

    def note(self, text):
        self.feedback.setText(text)
        self.feedback.setToolTip(text)
        self.feedback.show()
        self.log.appendPlainText(text)
        self.direct_feedback.setText(text)

    def update_direct_controls(self):
        for control in self.direct_controls:
            control.setEnabled(self.connected and self.sens_target is None)

    def finish_direct_sens(self):
        self.sens_timeout.stop()
        self.sens_target = None
        self.waiting_sens_status = False
        self.update_direct_controls()

    def on_sens_timeout(self):
        self.finish_direct_sens()
        self.note("采集板回读超时。请检查直连串口及 TX、RX、GND 后读取档位。")

    def write_direct_sens(self):
        self.send_direct(f"SET SENS {self.direct_sens.currentData():04d}")

    def send_direct_entry(self):
        if self.send_direct(self.direct_entry.text()):
            self.direct_entry.clear()

    def send_direct(self, command):
        if not self.connected:
            self.note("请先连接采集板串口。")
            return False
        return self.send(command)

    def send_entry(self):
        if self.send(self.command.text()):
            self.command.clear()

    def send(self, command):
        command = command.strip()
        if not command:
            return False
        if len(command) > 95 or any(not 32 <= ord(char) <= 126 for char in command):
            self.note("请输入一行不超过 95 字符的串口指令。")
            return False
        parts = command.split()
        if not self.connected:
            if command.startswith("CMD+") or parts in (["SET", "BLE", "06"], ["SET", "BLE", "07"]):
                return self.wireless_send(parts)
            if self.wireless_send(parts):
                if parts[:2] != ["SET", "SENS"]:
                    self.note("等待采集板蓝牙回执。")
                return True
            self.note("蓝牙支持 STATUS、SET SENS、SET BLE 06/07 和 CMD+ 调节指令。")
            return False
        if self.sens_target is not None:
            self.note("正在等待本次 SENS 回读。")
            return False
        if parts[0] in ("CAPTURE", "START") and not self.clock_ready:
            self.note("请等到采集板串口已对时后再启动采集。")
            return False
        if parts[:2] == ["SET", "SENS"] or command.startswith("CMD+SENS+"):
            self.gain_changed.emit()
        target = re.fullmatch(r"(?:SET SENS\s+|CMD\+SENS\+W\+)([0-9]{1,4})", command)
        if target and int(target[1]) <= 1023:
            self.sens_target = int(target[1])
            self.rdac_reply = None
            self.update_direct_controls()
            self.sens_timeout.start(2500)
        self.note(f"已发送 {command}，等待采集板回执。")
        self.write_line(command)
        return True

    def write_line(self, command):
        self.raw.appendPlainText("发送  " + command)
        self.write.emit((command + "\r\n").encode("ascii"))

    def on_bytes(self, chunk):
        if not self.connected:
            return
        *lines, self.partial_line = (self.partial_line + chunk).replace(b"\r", b"\n").split(b"\n")
        for line in lines:
            if line and len(line) < 65536:
                self.on_line(line.decode("ascii", errors="replace"))
        if len(self.partial_line) >= 65536:
            self.partial_line = b""
            self.wave_lines = None
            self.note("收到超长回执，已清空不完整的数据。")

    def on_line(self, line):
        if line == "BEGIN WAVE":
            self.wave_lines = [line]
            self.raw.appendPlainText(line)
        elif self.wave_lines is not None:
            self.wave_lines.append(line)
            if line.startswith("END WAVE "):
                self.raw.appendPlainText(line)
                self.wave_received.emit("\n".join(self.wave_lines))
                self.wave_lines = None
            elif line.startswith(("META ", "ERR ")):
                self.raw.appendPlainText(line)
            elif len(self.wave_lines) > 8200:
                self.wave_lines = None
                self.note("WAVE 缺少结束行，请重发 WAVE。")
        else:
            self.raw.appendPlainText(line)
            sens = re.search(r"\bsens=(\d+)\b", line) if line.startswith("STATUS ") else None
            rdac = re.fullmatch(r"SENS_RDAC value=(\d+)", line)
            if rdac:
                self.rdac_reply = int(rdac[1])
            elif line == "SENS_RDAC error=SPI":
                self.rdac_reply = -1
            elif sens:
                value = int(sens[1])
                rdac_value, self.rdac_reply = self.rdac_reply, None
                if self.waiting_sens_status:
                    expected = self.sens_target
                    self.finish_direct_sens()
                    if value != expected or (rdac_value is not None and rdac_value != expected):
                        self.note(f"SENS 写入未确认 · 目标 {expected:04d}，板端 STATUS {value:04d}")
                    elif rdac_value is None:
                        self.note(f"旧固件 STATUS 报告 SENS {value:04d}，仅提供状态回报")
                    else:
                        self.note(f"写入 SENS {value:04d}，采集板 RDAC 回读一致")
                elif self.sens_target is None:
                    detail = "RDAC 回读一致" if rdac_value == value else (
                        "RDAC 回读失败" if rdac_value is not None else "STATUS 回报")
                    self.note(f"采集板 SENS {value:04d} · {detail}")
            elif line.startswith("CLOCK ") and not self.clock_ready and self.sens_target is None:
                self.send(f"TIME {int(time.time())}")
            elif line.startswith("OK TIME"):
                self.clock_ready = True
                self.note("采集板串口已对时")
            elif line.startswith(("OK ", "ERR ")):
                if self.sens_target is not None:
                    if line.startswith("ERR "):
                        self.finish_direct_sens()
                        self.note("采集板拒绝写入 · " + line)
                    elif not self.waiting_sens_status and (line == "OK POT" or line.startswith("OK SENS ")):
                        self.waiting_sens_status = True
                        self.rdac_reply = None
                        self.write_line("STATUS")
                    return
                self.note(line)
                action = line[3:].split(" ", 1)[0].rstrip(";")
                if line.startswith("OK ") and action in ("START", "STOP", "SET", "SENS", "POT", "CMD_MODE", "CMD_EXIT"):
                    self.send("STATUS")

"""TMR monitor workspace on top of the receiver's magnetic waveform stream."""

import csv
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from plot_tools import PlotTools
from sensor_waveform_viewer import QtCore, QtWidgets, SelectionViewBox, TimeAxisItem, pg
from tmr_serial_commands import TmrSerialCommands
from tmr_wireless import TmrWirelessLink
from tmr_current import (AVERAGE_WINDOWS, FRAME_INTERVAL_MS, FRAME_SECONDS, PREVIEW_RATE,
                         SENS_LOW, SENS_WIDE, SINGLE_RANGE_CALIBRATIONS, fixed_calibration_sens,
                         harmonic_rms, latest_preview, measure_preview, measure_snapshot,
                         preview_range, read_uart_wave, supports_current_sens)


TMR_CURRENT_VIEW = "tmr_current"
CURRENT_AXIS = "交流电流（mA）"


@dataclass(frozen=True)
class RecordedWindow:
    source: str
    clock: str
    reading: object


def readout_bar():
    frame = QtWidgets.QFrame()
    frame.setObjectName("tmrReadouts")
    row = QtWidgets.QHBoxLayout(frame)
    row.setContentsMargins(8, 3, 8, 3)
    row.setSpacing(8)
    return frame, row


def add_readout(row, caption, hint=None):
    label = QtWidgets.QLabel(caption)
    label.setStyleSheet("color:#475569;")
    value = QtWidgets.QLabel("—")
    value.setStyleSheet("font-weight:600; color:#172554;")
    if hint:
        label.setToolTip(hint)
        value.setToolTip(hint)
    row.addWidget(label)
    row.addWidget(value, 1)
    return value


class CompactText(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.full_text = ""
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)

    def setText(self, text):
        if text != self.full_text:
            self.full_text = text
            self.setToolTip(text)
            self.fit_text()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_text()

    def fit_text(self):
        super().setText(self.fontMetrics().elidedText(
            self.full_text, QtCore.Qt.ElideRight, self.contentsRect().width()))


def format_utc(utc_us):
    if utc_us:
        try:
            return datetime.fromtimestamp(utc_us / 1_000_000, timezone.utc).isoformat(timespec="milliseconds")
        except (OverflowError, OSError, ValueError):
            pass
    return ""


def show_acquisition_help(parent):
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("TMR 电流采集说明")
    dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
    layout = QtWidgets.QVBoxLayout(dialog)
    content = QtWidgets.QLabel(
        "<p><b>信号采集</b><br>"
        "TMR 传感器检测被测电流产生的磁场，其差分输出经 AD8422 放大后由 STM32 ADC 采样。"
        "ADC 采用 4 倍过采样，输出采样率为 102.4 kS/s。每个采样窗长度为 80 ms，包含 8192 点。</p>"
        "<p><b>数据传输与处理</b><br>"
        "采集板将每个采样窗降采样为 640 个预览点，经蓝牙分 8 帧发送至接收器，再由 USB 串口转发至上位机。"
        "上位机在收齐分片后绘制 256 点波形。交流有效值由原始采样点的均值和均方值计算，"
        "并按对应节点及 SENS 档位的标定关系换算为电流。</p>"
        "<p><b>数据记录与导出</b><br>"
        "在「磁场 → TMR 电流」中选择采集模式。"
        "「采集一组」记录当前显示的完整采样组，一对多模式按节点分别记录。"
        "启用「周期记录」可随预览更新记录后续完整组。"
        "在「采集记录与频谱」查看记录，使用「导出本组 CSV」或「导出记录 CSV」保存数据。</p>")
    content.setTextFormat(QtCore.Qt.RichText)
    content.setWordWrap(True)
    content.setMinimumWidth(500)
    content.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
    layout.addWidget(content)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
    buttons.button(QtWidgets.QDialogButtonBox.Close).setText("关闭")
    buttons.rejected.connect(dialog.close)
    layout.addWidget(buttons)
    dialog.open()


def acquisition_help_button(parent):
    button = QtWidgets.QPushButton("采集说明", parent)
    button.clicked.connect(lambda: show_acquisition_help(parent))
    return button


class TmrCurrentPanel(QtWidgets.QWidget):
    def __init__(self, magnetic_panel, receiver_port, wireless_write, parent=None, *, wireless_mode):
        super().__init__(parent)
        self.magnetic = magnetic_panel
        self.legacy_wireless = TmrWirelessLink(wireless_write)
        self.wireless = self.legacy_wireless
        self.preview_node = None
        self.preview_online = False
        self.wireless_mode = wireless_mode
        self.wireless_drawn = None
        self.record = None
        self.displayed = None
        self.live_connected = False
        self.live_blocks = self.magnetic.blocks
        self.range_report = None
        self.relay_losses = None
        self.range_start = 0
        self.last_key = None
        self.reading = None
        self.frame_rms = deque(maxlen=AVERAGE_WINDOWS)
        self.last_frame_end = None
        self.fit_y_on_next_frame = True
        self.record_windows = deque(maxlen=1000)

        self.setStyleSheet("""
            QFrame#tmrReadouts {
                background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 5px;
            }
            QWidget#tmrActionBar QPushButton, QWidget#tmrChartTools QPushButton,
            QWidget#tmrCommandBar QPushButton { padding: 4px 10px; }
            QWidget#tmrChartTools QComboBox { padding: 2px 4px; min-height: 20px; }
        """)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)
        status_bar, status = readout_bar()
        self.link_state = add_readout(status, "状态")
        self.range_state = add_readout(status, "档位")
        self.clock_state = add_readout(status, "采集时钟")
        self.title = CompactText()
        self.title.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        status.addWidget(self.title, 1)
        layout.addWidget(status_bar)
        self.serial_commands = TmrSerialCommands(receiver_port, self.send_wireless_entry, self)
        self.serial_commands.wave_received.connect(self.load_serial_wave)
        self.serial_commands.gain_changed.connect(self.clear_fixed_range)
        self.serial_commands.tools_button.setToolTip("USB 转 TTL 直连采集板，可发送传统串口指令。")
        status.addWidget(self.serial_commands)

        action_bar = QtWidgets.QWidget()
        action_bar.setObjectName("tmrActionBar")
        actions = QtWidgets.QHBoxLayout(action_bar)
        actions.setContentsMargins(0, 0, 2, 1)
        actions.setSpacing(6)
        self.capture = QtWidgets.QPushButton("采集一组")
        self.capture.setToolTip("保存一组已收到的完整 80 ms 波形到本次记录")
        self.capture.clicked.connect(self.capture_window)
        self.periodic = QtWidgets.QCheckBox("周期记录（每秒）")
        self.periodic.setToolTip("每秒记录一组新收到的完整波形，保留最近 1000 组")
        self.open_record = QtWidgets.QPushButton("读取存档波形")
        self.open_record.clicked.connect(self.choose_record)
        self.return_live = QtWidgets.QPushButton("返回实时")
        self.return_live.clicked.connect(self.show_live)
        self.return_live.hide()
        self.export = QtWidgets.QPushButton("导出本组 CSV")
        self.export.clicked.connect(self.choose_export)
        actions.addWidget(acquisition_help_button(self))
        for widget in (self.capture, self.periodic, self.open_record, self.return_live, self.export):
            actions.addWidget(widget)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setCornerWidget(action_bar, QtCore.Qt.TopRightCorner)
        layout.addWidget(self.tabs, 1)
        waveform = QtWidgets.QWidget()
        wave_layout = QtWidgets.QVBoxLayout(waveform)
        wave_layout.setContentsMargins(5, 4, 5, 4)
        wave_layout.setSpacing(4)
        self.tabs.addTab(waveform, "交流电流波形")

        self.gain = QtWidgets.QComboBox()
        self.gain.addItem("自动读取档位", None)
        self.gain.addItem("固定 SENS 0032", SENS_LOW)
        self.gain.addItem("固定 SENS 0512", SENS_WIDE)
        self.gain.setToolTip("有采集板档位回报时自动读取。旧固件可选择已在采集板上确认的实际固定档位。")
        self.gain.currentIndexChanged.connect(self.confirm_range)
        self.pause = QtWidgets.QCheckBox("暂停显示")
        self.refit_y_button = QtWidgets.QPushButton("重设纵轴")
        self.refit_y_button.clicked.connect(self.refit_y)
        meter_bar, meters = readout_bar()
        self.peak_value = add_readout(meters, "峰峰值", "四段平均峰峰值")
        self.rms_value = add_readout(meters, "交流有效值")
        self.average_value = add_readout(meters, "5 帧平均 RMS")
        self.mean_value = add_readout(meters, "平均电压")
        self.metrics = CompactText()
        self.metrics.setStyleSheet("color:#475569;")
        meters.addWidget(self.metrics, 3)
        meters.addWidget(self.serial_commands.feedback, 2)
        wave_layout.addWidget(meter_bar)

        self.plot = pg.PlotWidget(viewBox=SelectionViewBox(),
                                  axisItems={"bottom": TimeAxisItem("组内时间")})
        self.plot.setLabel("left", CURRENT_AXIS)
        self.plot.setXRange(0, FRAME_SECONDS, padding=0)
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.curve = self.plot.plot(pen=pg.mkPen("#22d3ee", width=1.4))
        self.curve.setData([], [])
        self.analysis = PlotTools(self.plot, self, pause=self.pause)
        self.analysis.setObjectName("tmrChartTools")
        self.analysis.auto_y.setChecked(False)
        self.analysis.summary.setWordWrap(False)
        self.analysis.summary.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.analysis.summary.setToolTip("区间统计使用绘图点，交流有效值在平滑前计算。")
        for widget in (self.gain, self.pause, self.refit_y_button):
            self.analysis.layout().addWidget(widget)
        wave_layout.addWidget(self.analysis)
        wave_layout.addWidget(self.plot, 1)

        history = QtWidgets.QWidget()
        history_layout = QtWidgets.QHBoxLayout(history)
        self.tabs.addTab(history, "采集记录与谐波")
        self.records = self.make_table(("来源", "时间", "档位", "有效值 (mA)"))
        self.records.itemSelectionChanged.connect(self.show_harmonics)
        self.records.cellDoubleClicked.connect(self.show_record_row)
        history_layout.addWidget(self.records, 3)
        spectrum_layout = QtWidgets.QVBoxLayout()
        spectrum = pg.PlotWidget()
        spectrum.setLabel("bottom", "谐波次数")
        spectrum.setLabel("left", "有效值（mA）")
        spectrum.setXRange(0.5, 20.5, padding=0)
        spectrum.showGrid(y=True, alpha=0.2)
        self.harmonic_bars = pg.BarGraphItem(x=[], height=[], width=0.65, brush="#22d3ee")
        spectrum.addItem(self.harmonic_bars)
        self.harmonics = self.make_table(("次序", "频率 (Hz)", "有效值 (mA)"))
        spectrum_layout.addWidget(spectrum, 1)
        spectrum_layout.addWidget(self.harmonics, 1)
        history_layout.addLayout(spectrum_layout, 2)
        self.analysis.summary.installEventFilter(self)

        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.timer.setInterval(FRAME_INTERVAL_MS)
        self.timer.timeout.connect(self.refresh)
        self.refresh()

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.ToolTip and watched is self.analysis.summary:
            text = watched.text()
            if text and watched.fontMetrics().horizontalAdvance(text) > watched.width():
                QtWidgets.QToolTip.showText(event.globalPos(), text, watched)
                return True
        return super().eventFilter(watched, event)

    @staticmethod
    def make_table(labels):
        table = QtWidgets.QTableWidget(0, len(labels))
        table.setHorizontalHeaderLabels(labels)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        table.verticalHeader().hide()
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        return table

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def set_clock(self, text):
        if self.record is not None:
            text = self.record.clock or "记录无 UTC"
        self.clock_state.setText(text or "等待节点授时状态")

    def set_live_connected(self, connected):
        self.live_connected = connected
        self.reset_range()
        self.refresh()

    def select_preview_node(self, node, online, link=None):
        link = link or self.legacy_wireless
        changed = self.preview_node != node or self.wireless is not link
        went_offline = self.preview_online and not online
        self.preview_online = online
        if not changed and not went_offline:
            return
        self.preview_node, self.wireless = node, link
        self.serial_commands.note("")
        self.wireless_changed(bool(link.supported))

    def reset_range(self):
        self.live_blocks = self.magnetic.blocks
        self.range_report = None
        self.relay_losses = None
        self.range_start = self.magnetic.expected or 0
        fixed_sens = fixed_calibration_sens(self.wireless.node)
        with QtCore.QSignalBlocker(self.gain):
            self.gain.setCurrentIndex(self.gain.findData(fixed_sens) if fixed_sens else 0)
        self.gain.setEnabled(self.record is None and fixed_sens is None)
        self.reset_live_frame()

    def confirm_range(self, _index):
        if self.wireless.supported:
            self.wireless.set_fixed(self.gain.currentData())
            return
        self.range_start = self.magnetic.expected or 0
        self.reset_live_frame()
        self.refresh(force=True)

    def clear_fixed_range(self):
        if self.gain.currentData() is not None and fixed_calibration_sens(self.wireless.node) is None:
            self.gain.setCurrentIndex(0)

    def send_wireless_entry(self, parts):
        if len(parts) == 3 and parts[:2] == ["SET", "BLE"] and parts[2] in ("06", "07"):
            return self.wireless_mode(int(parts[2]))
        if self.preview_node is not None and (not self.preview_online or self.wireless.node != self.preview_node):
            return False
        if len(parts) == 1 and parts[0].startswith("CMD+"):
            sent = self.wireless.send_pot(parts[0], time.monotonic())
            self.serial_commands.note(self.wireless.pot_message)
            return sent
        if not self.wireless.supported or self.record is not None:
            return False
        if parts == ["STATUS"]:
            self.wireless.request_status()
            return True
        if len(parts) == 3 and parts[:2] == ["SET", "SENS"] and parts[2].isdigit():
            sens = int(parts[2])
            index = self.gain.findData(sens)
            if index > 0:
                if self.wireless.set_fixed(sens):
                    with QtCore.QSignalBlocker(self.gain):
                        self.gain.setCurrentIndex(index)
                else:
                    self.serial_commands.note("当前节点的电流标定固定使用 SENS 0032。")
                return True
        return False

    def finish_wireless_pot(self):
        self.serial_commands.note(self.wireless.pot_message)
        if self.wireless.fixed is None:
            with QtCore.QSignalBlocker(self.gain):
                self.gain.setCurrentIndex(0)
        if self.wireless.latest is None:
            self.frame_rms.clear()
            self.wireless_drawn = None
            self.fit_y_on_next_frame = True
            self.clear_wave()
        self.refresh()

    def accept_range(self, node, payload):
        start, count, sens = preview_range(payload)
        if self.wireless.supported:
            return
        if self.magnetic.node_id not in (None, node):
            return
        self.range_report = node, start, count, sens
        if self.gain.currentData() is not None:
            with QtCore.QSignalBlocker(self.gain):
                self.gain.setCurrentIndex(0)
            self.reset_live_frame()
        self.gain.setEnabled(False)

    def reset_live_frame(self):
        self.last_key = None
        self.last_frame_end = None
        self.frame_rms.clear()
        self.fit_y_on_next_frame = True
        if self.record is None:
            self.clear_wave()

    def choose_record(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "打开原监视器 WAVE 记录", "", "文本记录 (*.txt *.log);;所有文件 (*)")
        if path:
            try:
                self.load_record(path)
            except (OSError, ValueError) as exc:
                QtWidgets.QMessageBox.warning(self, "无法打开波形记录", str(exc))

    def load_record(self, path):
        path = Path(path)
        seq, reading = read_uart_wave(path.read_text(encoding="utf-8-sig"))
        record = RecordedWindow(f"{path.name} · 第 {seq} 组", format_utc(reading.last_utc_us), reading)
        self.add_record(record)
        self.show_record(record)

    def load_serial_wave(self, text):
        try:
            seq, reading = read_uart_wave(text)
        except (OSError, ValueError) as exc:
            self.serial_commands.note(str(exc))
            return
        record = RecordedWindow(f"串口采集板 · 第 {seq} 组", format_utc(reading.last_utc_us), reading)
        self.add_record(record)
        self.show_record(record)
        self.serial_commands.note(f"已读取采集板第 {seq} 组存档波形。")

    def show_record(self, record):
        self.record = record
        self.return_live.show()
        self.gain.setEnabled(False)
        self.periodic.setChecked(False)
        self.analysis.reset()
        self.fit_y_on_next_frame = True
        self.tabs.setCurrentIndex(0)
        self.refresh(force=True)

    def show_live(self):
        self.record = None
        self.gain.setEnabled(self.range_report is None and fixed_calibration_sens(self.wireless.node) is None)
        self.return_live.hide()
        self.reset_live_frame()
        self.analysis.reset()
        self.refresh(force=True)

    def refresh(self, force=False):
        if self.record is not None:
            self.link_state.setText("存档回放")
            reading = self.record.reading
            calibration = f"{reading.calibration_name} · " if reading.calibration_name else ""
            self.range_state.setText(f"{calibration}SENS {reading.sens:04d} · 记录")
            self.set_clock(None)
            self.title.setText(f"{self.record.source} · {self.record.reading.analysis_rate / 1000:g} kHz")
            self.capture.setEnabled(False)
            if force or self.displayed is not self.record:
                self.draw_current(self.record)
                self.metrics.setText("存档有效值按完整采样计算" if reading.analysis_rate > PREVIEW_RATE
                                     else "蓝牙预览记录 · 80 ms")
            return

        legacy_preview = (self.wireless is self.legacy_wireless and not self.wireless.supported
                          and self.magnetic.node_id == self.preview_node)
        if self.preview_node is not None and (
                not self.preview_online or (self.wireless.node != self.preview_node and not legacy_preview)
                or (self.wireless is not self.legacy_wireless and not self.wireless.supported)):
            self.title.setText(f"0x{self.preview_node:04X} · 蓝牙预览")
            self.link_state.setText("等待完整波形" if self.preview_online else "节点离线")
            self.range_state.setText("待确认")
            self.metrics.setText((self.wireless.message or "正在请求所选节点的波形") if self.preview_online else
                                 "等待所选节点上线")
            return

        if self.wireless.supported:
            self.refresh_wireless(force)
            return

        if self.magnetic.blocks is not self.live_blocks or self.magnetic.session_pending:
            self.reset_range()
        panel = self.magnetic
        self.capture.setEnabled(bool(self.displayed and self.live_connected))
        self.link_state.setText("蓝牙预览" if self.live_connected else "等待连接接收器")
        self.title.setText(f"0x{panel.node_id:04X} · 8 kHz · 每秒更新" if panel.node_id is not None
                           else "等待磁场节点的连续波形")
        loss = f"未补缺点 {panel.gaps} · 补回 {panel.recovered_samples} 点 · 重复 {panel.duplicates} 帧"
        if self.relay_losses is not None:
            missing, dropped = self.relay_losses
            loss += f" · 中继输入缺点 {missing} · USB 队列丢帧 {dropped}"
        if self.pause.isChecked() and not force:
            self.metrics.setText(f"显示已暂停 · {loss}")
            return
        if not self.live_connected or not panel.blocks or panel.session_pending:
            self.range_state.setText("等待采集板")
            self.metrics.setText(loss)
            return

        sens, bounds = self.current_range()
        if not supports_current_sens(panel.node_id, sens):
            self.link_state.setText("蓝牙已接收 · 等待确认档位")
            self.range_state.setText("待确认")
            message = ("当前档位没有对应的电流标定" if self.range_report or sens is not None else
                       "等待采集板确认电流量程")
            self.metrics.setText(f"{message} · {loss}")
            self.clear_wave()
            return
        source = "板卡回报" if self.gain.currentData() is None else "固定"
        self.range_state.setText(f"SENS {sens:04d} · {source}")
        window = latest_preview(panel.blocks, *bounds)
        if window is None:
            if self.displayed:
                self.metrics.setText(f"保留上一组电流波形 · {loss}")
            else:
                self.metrics.setText(f"等待第一组完整电流波形（80 ms） · {loss}")
            return
        end, block, block_start, codes = window
        key = sens, end
        delay_ms = (panel.expected - end) * 1000 / PREVIEW_RATE
        if key == self.last_key and not force:
            notice = "等待新波形 · " if delay_ms < 150 else f"显示上一组（落后 {delay_ms:.0f} ms） · "
            self.metrics.setText(notice + loss)
            return
        if self.last_key is not None and self.last_key[0] != sens:
            self.reset_live_frame()
        if self.last_frame_end is not None and end - self.last_frame_end > 2.5 * PREVIEW_RATE:
            self.frame_rms.clear()
        reading = measure_preview(codes, sens, node=panel.node_id)
        if end != self.last_frame_end:
            self.frame_rms.append(reading.rms_ma)
            self.last_frame_end = end
        if len(self.frame_rms) == AVERAGE_WINDOWS:
            reading = replace(reading, average_ma=sum(self.frame_rms) / AVERAGE_WINDOWS)
        utc_us = block.stamp.utc_ms * 1000 + (end - block_start - 1) * 125
        clock = format_utc(utc_us) if block.stamp.valid else ""
        self.draw_current(RecordedWindow(f"0x{panel.node_id:04X} · 蓝牙预览", clock, reading))
        self.capture.setEnabled(True)
        self.last_key = key
        self.metrics.setText((f"显示上一组（落后 {delay_ms:.0f} ms） · " if delay_ms >= 150 else "") + loss)
        if self.periodic.isChecked():
            self.add_record(self.displayed)

    def current_range(self):
        fixed = self.gain.currentData()
        if fixed is not None:
            return fixed, (self.range_start, None)
        if self.range_report is None or self.magnetic.expected is None:
            return None, ()
        node, start, count, sens = self.range_report
        if node != self.magnetic.node_id:
            return None, ()
        latest = self.magnetic.expected
        start += ((latest - start + (1 << 31)) // (1 << 32)) * (1 << 32)
        return sens, (start, start + count)

    def wireless_changed(self, active):
        self.wireless_drawn = None
        self.reset_range()
        self.gain.setItemText(0, "自动量程（蓝牙）" if active else "自动读取档位")
        if active:
            self.gain.setToolTip("当前节点的电流标定固定使用 SENS 0032。"
                                 if fixed_calibration_sens(self.wireless.node) else
                                 "自动按原监视器的电压阈值换档。固定档位会经蓝牙设置采集板。")
            if self.wireless.fixed is not None:
                with QtCore.QSignalBlocker(self.gain):
                    self.gain.setCurrentIndex(self.gain.findData(self.wireless.fixed))
        else:
            self.gain.setToolTip("支持档位回报时自动读取。旧固件可选择已确认的实际固定档位。")
        self.refresh(force=True)

    def refresh_wireless(self, force):
        link = self.wireless
        frame = link.latest
        calibration = SINGLE_RANGE_CALIBRATIONS.get(link.node)
        self.link_state.setText("蓝牙整组预览")
        self.title.setText(f"0x{link.node:04X} · 实时更新 · 80 ms")
        if link.actual_sens in (SENS_LOW, SENS_WIDE):
            range_mode = "调节中" if link.adjusting else "自动" if link.fixed is None else "固定"
            name = f"{calibration.name} · " if calibration else ""
            self.range_state.setText(f"{name}SENS {link.actual_sens:04d} · {range_mode}")
        else:
            self.range_state.setText("待确认" if link.actual_sens is None else f"SENS {link.actual_sens:04d} · 待确认")
        self.capture.setEnabled(self.displayed is not None and self.live_connected)
        if self.pause.isChecked() and not force:
            self.metrics.setText("显示已暂停")
            return
        if frame is None:
            self.metrics.setText(link.pot_message or link.message or "等待第一组完整电流波形（80 ms）")
            return
        if not supports_current_sens(link.node, frame.sens):
            detail = link.pot_message or link.range_error or link.message
            if calibration:
                self.wireless_drawn = None
                self.reset_live_frame()
                notice = f"{calibration.name} · SENS {frame.sens:04d} 尚未标定"
            else:
                notice = "保留上一组电流波形" if self.displayed else "等待采集板确认电流量程"
            self.metrics.setText(f"{notice} · {detail}" if detail else notice)
            return
        delay = time.monotonic() - frame.received_at
        notice = f"保留上一组 SENS {frame.sens:04d}（{delay:.1f} 秒前）" if delay >= 1.4 or (
            link.actual_sens != frame.sens) else "完整 640 点 · RMS 由板上原始采样计算"
        status = link.pot_message or link.message or link.range_error
        self.metrics.setText(f"{notice} · {status}" if status else notice)
        if frame is self.wireless_drawn and not force:
            return
        prior = self.wireless_drawn
        self.wireless_drawn = frame
        if prior is None or prior.sens != frame.sens or frame.received_at - prior.received_at > 1.75:
            self.frame_rms.clear()
            self.fit_y_on_next_frame = True
        reading = measure_snapshot(frame, node=link.node)
        if frame is not prior:
            self.frame_rms.append(reading.rms_ma)
        if len(self.frame_rms) == AVERAGE_WINDOWS:
            reading = replace(reading, average_ma=sum(self.frame_rms) / AVERAGE_WINDOWS)
        clock = format_utc(reading.last_utc_us)
        self.draw_current(RecordedWindow(f"0x{link.node:04X} · 蓝牙整组", clock, reading))
        self.capture.setEnabled(True)
        if self.periodic.isChecked() and frame is not prior:
            self.add_record(self.displayed)

    def clear_wave(self):
        self.reading = self.displayed = None
        self.curve.setData([], [])
        self.capture.setEnabled(False)
        self.export.setEnabled(False)
        for value in (self.peak_value, self.rms_value, self.average_value, self.mean_value):
            value.setText("—")

    def refit_y(self):
        values = self.curve.yData
        if values is None or not len(values):
            self.fit_y_on_next_frame = True
            return
        self.analysis.auto_y.setChecked(False)
        span = max(float(np.max(np.abs(values))), 0.5) * 1.18
        self.plot.setYRange(-span, span, padding=0)

    def draw_current(self, record):
        self.displayed = record
        self.reading = reading = record.reading
        self.curve.setData(reading.time_s, reading.wave_ma)
        self.analysis.set_traces({0: ("电流", self.curve)})
        if self.fit_y_on_next_frame:
            self.fit_y_on_next_frame = False
            self.plot.setXRange(0, FRAME_SECONDS, padding=0)
            if not self.analysis.auto_y.isChecked():
                self.refit_y()
        rms = f"{reading.rms_ma:.3f} mA"
        if not reading.rms_in_range:
            rms += " · 超出标定范围"
        self.rms_value.setText(rms)
        self.peak_value.setText(f"{reading.peak_to_peak_ma:.3f} mA")
        self.average_value.setText("—" if reading.average_ma is None else f"{reading.average_ma:.3f} mA")
        self.mean_value.setText(f"{reading.mean_mv:.3f} mV")
        self.export.setEnabled(True)

    def capture_window(self):
        if self.displayed is not None:
            self.add_record(self.displayed)
            self.tabs.setCurrentIndex(1)
            self.records.selectRow(self.records.rowCount() - 1)

    def add_record(self, record):
        if self.record_windows and self.record_windows[-1] is record:
            return
        if len(self.record_windows) == self.record_windows.maxlen:
            self.records.removeRow(0)
        self.record_windows.append(record)
        row = self.records.rowCount()
        self.records.insertRow(row)
        for column, value in enumerate((record.source, record.clock or "—",
                                        f"{record.reading.sens:04d}", f"{record.reading.rms_ma:.3f}")):
            self.records.setItem(row, column, QtWidgets.QTableWidgetItem(value))

    def show_record_row(self, row, _column):
        self.show_record(self.record_windows[row])

    def show_harmonics(self):
        row = self.records.currentRow()
        values = harmonic_rms(self.record_windows[row].reading) if 0 <= row < len(self.record_windows) else []
        self.harmonic_bars.setOpts(x=np.arange(1, len(values) + 1), height=values)
        self.harmonics.setRowCount(len(values))
        for order, value in enumerate(values, 1):
            for column, text in enumerate((str(order), str(50 * order), f"{value:.4f}")):
                self.harmonics.setItem(order - 1, column, QtWidgets.QTableWidgetItem(text))

    def choose_export(self):
        if self.displayed is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出本组电流波形", "TMR波形.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            self.write_csv(path)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "导出失败", str(exc))

    def write_csv(self, path):
        record = self.displayed
        reading = record.reading
        with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("source", "window_last_sample_utc", "sens", "sample_rate_hz",
                             "relative_time_ms", "current_ma", "window_rms_ma"))
            for index, current in enumerate(reading.analysis_ma):
                writer.writerow((record.source, record.clock, reading.sens, reading.analysis_rate,
                                 f"{index * 1000 / reading.analysis_rate:.8f}", f"{current:.6f}",
                                 f"{reading.rms_ma:.6f}"))

"""Two live TMR waveforms with node-specific readings and records."""

import csv
from pathlib import Path
import time

import numpy as np

from sensor_waveform_viewer import QtCore, QtWidgets, TimeAxisItem, pg
from tmr_current import (CurrentWindow, FRAME_SECONDS, FULL_RATE, FULL_WINDOW, fixed_calibration_sens, measure_snapshot,
                         supports_current_sens, supports_voltage_preview, voltage_preview)
from tmr_current_view import (CURRENT_AXIS, RAW_VOLTAGE_CSV_FIELDS, VOLTAGE_AXIS, BatchExportButton, CompactText,
                              RecordedWindow, acquisition_help_button, current_axis, format_utc, raw_voltage_csv_rows,
                              record_voltage)
from time_windows import TimeWindowSelector
from tmr_trace import PointCurve
from tmr_acquisition import AcquisitionBar
from tmr_live import GroupHistory, axis_name, display_controls, magnetic_calibration
from tmr_wireless import CAPTURE, POT, RAW_CAPTURE, RELEASE, STATUS, Snapshot, TmrWirelessLink


class TmrMultiView(QtWidgets.QWidget):
    record_added = QtCore.pyqtSignal(object)

    def __init__(self, write, selected_node, parent=None, *, batch_records):
        super().__init__(parent)
        self.write = write
        self.selected_node = selected_node
        self.links = {}
        self.default_field = False
        self.fields = {}
        self.histories = {}
        self.next_paint = 0.
        self.next_record = {}
        self.single_record_node = None
        self.paused = QtWidgets.QCheckBox("暂停显示")
        self.duration = TimeWindowSelector()
        self.refresh_rate = display_controls(self.duration, lambda _: self.invalidate())
        self.duration.setValue(2)
        self.latest = {}
        self.lockin = {}
        self.history = []
        self.manual_nodes = set()
        self.record_messages = {}

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)
        tools = QtWidgets.QHBoxLayout()
        self.status = CompactText()
        self.status.setText("等待两块采集板进入一对多")
        tools.addWidget(self.status, 1)
        self.command = QtWidgets.QLineEdit()
        self.command.setPlaceholderText("STATUS / SET SENS / CMD+...")
        self.command.setToolTip("STATUS 回读所选节点档位。SET SENS 0032 / 0512 写入并回读。"
                                "CMD+OK 进入调节模式，CMD+EXIT 退出。蓝牙模式在节点菜单切换。")
        self.command.setMaximumWidth(225)
        send = QtWidgets.QPushButton("发送给所选节点")
        send.clicked.connect(self.send_command)
        self.command.returnPressed.connect(self.send_command)
        tools.addWidget(self.command)
        tools.addWidget(send)
        self.capture = QtWidgets.QPushButton("采集一组")
        self.capture.clicked.connect(self.capture_windows)
        self.periodic = QtWidgets.QCheckBox("周期记录")
        self.periodic.toggled.connect(self.periodic_changed)
        self.export = QtWidgets.QPushButton("导出记录 CSV")
        self.export.setEnabled(False)
        self.export.clicked.connect(self.export_records)
        self.batch_export = BatchExportButton(batch_records, self)
        self.clear_capture = QtWidgets.QPushButton("清空采集记录")
        tools.addWidget(acquisition_help_button(self))
        tools.addWidget(self.capture)
        tools.addWidget(self.periodic)
        tools.addWidget(self.export)
        tools.addWidget(self.batch_export)
        tools.addWidget(self.clear_capture)
        layout.addLayout(tools)
        self.record_status = CompactText()
        self.record_status.hide()
        layout.addWidget(self.record_status)

        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, 1)
        wave = QtWidgets.QWidget()
        wave_layout = QtWidgets.QVBoxLayout(wave)
        wave_layout.setContentsMargins(4, 4, 4, 4)
        wave_layout.setSpacing(4)
        self.tabs.addTab(wave, "实时波形")
        self.acquisition = AcquisitionBar(self, lambda: list(self.links.values()), self.change_acquisition)
        self.acquisition.zoom.currentIndexChanged.connect(self.invalidate)
        wave_layout.addWidget(self.acquisition)
        options = QtWidgets.QHBoxLayout()
        options.addWidget(QtWidgets.QLabel("按节点选择磁场或电流  ·  07 按板端时间显示，缺失处断线"))
        options.addStretch()
        for widget in (QtWidgets.QLabel("显示时长"), self.duration,
                       QtWidgets.QLabel("刷新"), self.refresh_rate, self.paused):
            options.addWidget(widget)
        wave_layout.addLayout(options)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget()
        scroll.setWidget(body)
        wave_layout.addWidget(scroll, 1)
        self.rows = QtWidgets.QVBoxLayout(body)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.selectors = []
        self.cards = []
        self.plots = []
        self.plot_widgets = []
        self.plotted = []
        self.trigger_lines = []
        self.add_slot()
        self.add_slot()
        self.duration.valueChanged.connect(self.invalidate)
        self.paused.toggled.connect(lambda checked: None if checked else self.invalidate())

        records = QtWidgets.QWidget()
        records_layout = QtWidgets.QVBoxLayout(records)
        self.tabs.addTab(records, "采集记录与频谱")
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["节点", "采样结束（本地）", "SENS", "均值 / RMS"])
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.show_spectrum)
        records_layout.addWidget(self.table, 1)
        spectrum = self.spectrum = pg.PlotWidget()
        spectrum.setBackground("#111827")
        spectrum.setLabel("left", "有效值（mA）")
        spectrum.setLabel("bottom", "频率（Hz）")
        self.bars = pg.BarGraphItem(x=[], height=[], width=32, brush="#38bdf8")
        spectrum.addItem(self.bars)
        spectrum.setXRange(0, 1050, padding=0)
        records_layout.addWidget(spectrum, 1)

    def add_slot(self):
        slot = len(self.plots)
        card = QtWidgets.QWidget()
        card.setMinimumHeight(195)
        row = QtWidgets.QVBoxLayout(card)
        row.setContentsMargins(0, 0, 0, 0)
        line = QtWidgets.QHBoxLayout()
        choice = QtWidgets.QComboBox()
        choice.addItems(["电流", "磁场"])
        choice.setToolTip("只改变本节点的显示与标定，不写采集板档位。")
        choice.activated.connect(lambda i: self.change_field(slot, bool(i)))
        label = CompactText()
        label.setText("等待采集板")
        line.addWidget(choice)
        line.addWidget(label, 1)
        row.addLayout(line)
        plot = pg.PlotWidget(axisItems={"bottom": TimeAxisItem("节点采样时间")})
        plot.setBackground("#111827")
        plot.setLabel("left", CURRENT_AXIS)
        plot.showGrid(x=True, y=True, alpha=.2)
        plot.setXRange(0, FRAME_SECONDS, padding=0)
        plot.enableAutoRange(axis="y")
        row.addWidget(plot, 1)
        self.rows.addWidget(card, 1)
        color = ("#22d3ee", "#fbbf24", "#a7f3d0", "#c4b5fd")[slot % 4]
        self.plots.append((label, PointCurve(plot, pen=pg.mkPen(color, width=1))))
        marker = pg.InfiniteLine(pos=.04, angle=90, movable=False,
                                 pen=pg.mkPen("#fb7185", width=1, style=QtCore.Qt.DashLine))
        plot.addItem(marker, ignoreBounds=True)
        marker.setZValue(-1)
        marker.hide()
        self.trigger_lines.append(marker)
        self.plot_widgets.append(plot)
        self.plotted.append(None)
        self.cards.append(card)
        self.selectors.append(choice)

    def change_field(self, slot, field):
        nodes = sorted(self.links)
        if slot < len(nodes):
            self.set_field(nodes[slot], field)
            self.invalidate()

    def set_field(self, node, field):
        self.fields[node] = field
        link = self.links.get(node)
        if link and field != link.field:
            link.field = field
            link.roll.__init__()
            link.auto_target = None
            link.history = self.histories[node] = GroupHistory()
            if link.latest:
                link.history.append(link.latest, node, field)
            self.latest.pop(node, None)

    def set_default(self, field):
        if self.default_field != field:
            self.default_field = field
            self.fields.clear()
            for node in self.links:
                self.set_field(node, field)
            self.invalidate()

    def change_acquisition(self):
        self.manual_nodes.clear()
        self.record_messages.clear()
        self.latest.clear()
        self.periodic.setChecked(False)
        self.periodic.setEnabled(not self.acquisition.trigger)
        self.duration.setEnabled(not self.acquisition.trigger)
        self.paused.setChecked(False)
        self.update_record_status()
        self.duration.setValue(2 if self.acquisition.mode.currentData()=="stream" else .08)
        self.invalidate()

    def invalidate(self, *_):
        self.plotted[:] = [None] * len(self.plots)
        self.next_paint = 0.
        self.redraw()

    def update_nodes(self, nodes, preferred=None):
        targets = sorted(nodes, key=lambda node: (node != preferred, node))[:8]
        for node in list(self.links):
            if node not in targets:
                if node in self.manual_nodes or (self.periodic.isChecked() and self.isVisible()):
                    self.finish_capture(node, "采集板已离线，本组未保存")
                self.links.pop(node)
                self.histories.pop(node, None)
                self.next_record.pop(node, None)
                self.latest.pop(node, None)
                self.lockin.pop(node, None)
        for node in targets:
            if node not in self.links:
                link = TmrWirelessLink(self.write, capture_reply_seconds=0.85,
                                       capture_retries=3, fragment_idle_seconds=0.25,
                                       capture_period_seconds=0.20, raw_chunk_size=24,
                                       preview_only=True, adaptive_raw=True)
                link.bind(node)
                link.change_strategy(self.acquisition.mode.currentData())
                self.links[node] = link
                link.field = self.fields.get(node, self.default_field)
                link.history = self.histories[node] = GroupHistory()
                while len(self.plots) < len(self.links):
                    self.add_slot()
                self.next_paint = 0

    def stop(self, release=False):
        if release:
            for link in self.links.values():
                if link.supported:
                    link.send(bytes([RELEASE]), time.monotonic())
        self.update_nodes(())
        self.manual_nodes.clear()
        self.record_messages.clear()
        self.single_record_node = None
        self.status.setText("等待两块采集板进入一对多")
        self.update_record_status()
        self.redraw()

    def showEvent(self, event):
        super().showEvent(event)
        self.redraw()

    def tick(self, now, switching=()):
        for node, link in self.links.items():
            if node in switching:
                link.stop_stream()
                link.release_completed()
            else:
                pending = link.pending
                periodic = self.periodic.isChecked() and self.isVisible()
                link.want_raw = (node in self.manual_nodes or self.single_record_node == node or
                                 (periodic and now >= self.next_record.get(node, 0)))
                link.tick(now)
                if pending is None and link.pending and link.pending.payload[0] == RAW_CAPTURE:
                    self.next_record[node] = now + 1.0
                if pending and pending.manual_status and link.pending is None:
                    self.status.setText(f"0x{node:04X} · {link.message}")
                self.report_capture_failure(link, pending)
        if self.isVisible() and now >= self.next_paint:
            self.redraw(now)

    def accept(self, frame, now):
        link = self.links.get(frame.node_id)
        if link is None:
            return
        pending = link.pending
        stamp = link.accept(frame, now)
        if stamp is None:
            self.report_capture_failure(link, pending)
            if pending and pending.payload[0] == POT and link.pending is None:
                self.status.setText(f"0x{frame.node_id:04X} · {link.pot_message}")
            if pending and (pending.manual_gain or pending.manual_status) and link.pending is None:
                self.status.setText(f"0x{frame.node_id:04X} · {link.message}")
            if link.latest is None:
                self.latest.pop(frame.node_id, None)
            return
        source = f"0x{frame.node_id:04X}"
        if link.latest.trigger_step:
            source += f" · 触发 {link.latest.trigger_step} 码"
        link.history.append(link.latest, link.node, link.field)
        if link.field:
            record = record_voltage(source, link.latest, field=True)
        elif supports_current_sens(frame.node_id, link.latest.sens):
            reading = measure_snapshot(link.latest, node=frame.node_id)
            raw = link.latest if link.latest.adc_sum is not None else None
            record = RecordedWindow(source, format_utc(reading.last_utc_us), reading, raw=raw)
        elif link.latest.adc_sum is not None:
            record = record_voltage(source, link.latest)
        else:
            record = None
        if record is None:
            self.latest.pop(frame.node_id, None)
        else:
            self.latest[frame.node_id] = record
        self.update_online_status()
        if self.isVisible():
            node = frame.node_id
            if not pending.record_discarded and (pending.trigger_step or node in self.manual_nodes or
                    (self.periodic.isChecked() and (not pending.display_only or link.want_raw))):
                if self.add_record(record):
                    manual = node in self.manual_nodes
                    self.finish_capture(node, "已保存 8192 点原始波形")
                    if manual:
                        self.tabs.setCurrentIndex(1)
                        self.table.selectRow(self.table.rowCount() - 1)
                elif pending.payload[0] == CAPTURE and link.raw_supported is False:
                    self.finish_capture(node, "当前只有 640 点预览，本组未保存")
            if now >= self.next_paint or self.plotted[sorted(self.links).index(node)] is None:
                self.redraw(now)
        return stamp

    def redraw(self, now=None):
        now = time.monotonic() if now is None else now
        self.acquisition.sync()
        self.next_paint = now + self.refresh_rate.currentData() / 1000.
        nodes = sorted(self.links)
        seconds = self.duration.value()
        for slot, (label, curve) in enumerate(self.plots):
            self.cards[slot].setVisible(slot < max(2, len(nodes)))
            self.trigger_lines[slot].setVisible(bool(slot < len(nodes) and
                self.links[nodes[slot]].latest and self.links[nodes[slot]].latest.trigger_step))
            plot = self.plot_widgets[slot]
            choice = self.selectors[slot]
            choice.setEnabled(slot < len(nodes))
            if slot >= len(nodes):
                choice.setCurrentIndex(int(self.default_field))
                label.setText("等待另一块采集板" if nodes else "等待采集板")
                self.plotted[slot] = None
                if curve.layer.parts or curve.xData is not None:
                    curve.setData([], [])
                continue
            node = nodes[slot]
            link = self.links[node]
            choice.setCurrentIndex(int(link.field))
            choice.setAccessibleName(f"0x{node:04X} 测量类型")
            frame = link.roll.latest if link.streaming else link.latest
            record = self.latest.get(node)
            history = link.roll if link.streaming else link.history
            if frame is None or not history.recent:
                self.plotted[slot] = None
                if curve.layer.parts or curve.xData is not None:
                    curve.setData([], [])
                status = link.pot_message or link.range_error or link.message or "等待完整波形"
                if link.grouped and link.pending and link.pending.parts:
                    status = f"回传原始组 {len(link.pending.parts)}/{link.pending.raw_total} 片"
                if node in self.lockin and not link.grouped:
                    status = f"锁相幅值 {self.lockin[node]:.2f} ADC 码 RMS · " + status
                label.setText(f"0x{node:04X} · {status}")
                continue
            if self.paused.isChecked() and self.plotted[slot] and self.plotted[slot][0] == node:
                continue
            # Intermediate groups can release the last painted object between slow ticks.
            key = (node, frame.stamp.mono_ms, frame.received_at, link.field, seconds)
            if self.plotted[slot] != key:
                left, right = curve.show_stream(history, seconds)
                if not link.streaming:
                    left, right = self.acquisition.limits(frame, left, right)
                quantity = {"G": "磁场", "mV": "电压"}.get(history.unit, "电流")
                plot.setLabel("left", f"{quantity} {history.unit}", color="#dbeafe")
                plot.setXRange(left, right, padding=0)
                self.plotted[slot] = key
            age = max(0., now - frame.received_at)
            cal = magnetic_calibration(node, frame.sens)
            if link.streaming:
                state = "正在采原始组" if link.pending and link.pending.payload[0] == RAW_CAPTURE else (
                    f"已 {age:.1f} 秒无新数据" if age > .5 else "连续")
                unit = history.unit
                reading = ""
                if link.field:
                    reading = f"均值 {history.recent[-1][2].mean():.4f} {unit}"
                    if cal:
                        reading += f" · 需 ZERO {cal.zero:04d}"
                        if not 0 <= history.recent[-1][2].mean() <= 8:
                            reading += " · 超出标定范围"
                elif supports_current_sens(node, frame.sens):
                    current = measure_snapshot(frame, node=node)
                    reading = f"RMS {current.rms_ma*current.display_scale:.4f} {current.display_unit}"
                    if not current.rms_in_range:
                        reading += " · 超出标定范围"
                else:
                    reading = f"RMS {frame.rms_mv:.4f} mV"
                label.setText(f"0x{node:04X} · {state} 6.4 kS/s · {history.quality} · SENS {frame.sens:04d} · {reading} · 逐点显示")
                continue
            if link.field and cal:
                mean = frame.mean_mv * cal.gauss_per_mv + cal.offset_gauss
                detail = f"均值 {mean:.4f} G · 需 ZERO {cal.zero:04d}"
                if not 0 <= mean <= 8 or np.min(history.recent[-1][1]) < 0 or np.max(history.recent[-1][1]) > 8:
                    detail += " · 超出标定范围"
            elif not link.field and record and isinstance(record.reading, CurrentWindow):
                detail = f"{record.reading.calibration_status} · RMS {record.current_rms_text}"
            elif history.unit == "mV":
                detail = f"未标定 · 均值 {frame.mean_mv:.3f} mV"
            else:
                detail = f"预览 · {history.unit}"
            pending = link.pending
            progress = ""
            if pending and pending.payload[0] == RAW_CAPTURE:
                progress = f" · 原始采集 {len(pending.parts)} 片"
            elif age > 1.5:
                progress = " · " + (link.message or "等待下一组")
            trend = (" · 已触发 40 ms" if frame.trigger_step else
                     f" · 原始 ADC ×{frame.adc_sum}" if frame.adc_sum else
                     " · 峰谷预览" if link.peak_capable else " · 旧板平均预览")
            if frame.transport_note:
                trend = " · " + frame.transport_note + trend
            if seconds > 10:
                trend += " · 趋势"
            label.setText(f"0x{node:04X} · {len(frame.codes)} 点{trend} · SENS {frame.sens:04d} · {detail}"
                          f" · {age:.1f} 秒前 · 重试 {link.retries} · 超时 {link.timeouts}{progress}")
        self.update_online_status()
        self.capture.setEnabled(bool(self.links) and not self.manual_nodes and not self.acquisition.trigger)
        self.export.setEnabled(bool(self.history))

    def update_online_status(self):
        if self.status.full_text.startswith(("在线 ", "双节点", "两块采集板在线", "等待两块", "正在接入", "等待采集板重新上线")):
            ready = sum((item.roll.latest if item.streaming else item.latest) is not None for item in self.links.values())
            self.status.setText(f"在线 {len(self.links)} 块 · 已收波形 {ready} 块" if self.links else "等待采集板重新上线")

    def send_command(self):
        link = self.links.get(self.selected_node())
        if link is None:
            self.status.setText("请在上方选择在线节点")
            return
        text = self.command.text().strip()
        parts = text.split()
        if text == "STATUS":
            link.request_status()
            self.status.setText(f"0x{link.node:04X} · 等待采集板回读档位")
        elif len(parts) == 3 and parts[:2] == ["SET", "SENS"] and parts[2] in ("32", "0032", "512", "0512"):
            if not link.request_gain(int(parts[2]), time.monotonic()):
                self.status.setText("请等待上一条指令结束。调节模式用 CMD+SENS+W。")
                return
            self.latest.pop(link.node, None)
            self.status.setText(link.message)
        elif text.startswith("CMD+"):
            sent = link.send_pot(text, time.monotonic())
            self.status.setText(link.pot_message)
            if not sent:
                return
        else:
            self.status.setText("请输入 STATUS、SET SENS 或 CMD+ 调节指令")
            return
        self.command.clear()

    def capture_windows(self):
        if self.manual_nodes:
            return
        self.record_messages.clear()
        for node, link in self.links.items():
            reason = self.capture_unavailable(link)
            if reason:
                self.record_messages[node] = reason
            else:
                self.manual_nodes.add(node)
                self.record_messages[node] = "等待本组 8192 点原始波形"
                link.next_capture = 0.0
        self.update_record_status()

    def periodic_changed(self, checked):
        if checked:
            for node, link in self.links.items():
                self.record_messages[node] = self.capture_unavailable(link) or "等待完整原始波形"
        elif not self.manual_nodes:
            self.record_messages.clear()
        self.update_record_status()

    @staticmethod
    def capture_unavailable(link):
        if link.raw_supported is False:
            return "当前只有 640 点预览，本组未保存"
        if link.supported is False:
            return "采集板不支持蓝牙波形采集，本组未保存"
        if link.adjusting:
            return "采集板在调节模式，本组未保存"
        return ""

    def report_capture_failure(self, link, pending):
        if (not self.isVisible() or
                (link.node not in self.manual_nodes and not self.periodic.isChecked())):
            return
        if pending is not None and link.pending is None and (
                pending.payload[0] == RAW_CAPTURE or
                (pending.payload[0] == STATUS and not link.supported)):
            reason = link.message or self.capture_unavailable(link) or "8192 点原始波形接收未完成"
            self.finish_capture(link.node, f"{reason}，本组未保存")
        elif self.periodic.isChecked() and link.node not in self.record_messages:
            reason = self.capture_unavailable(link)
            if reason:
                self.finish_capture(link.node, reason)

    def finish_capture(self, node, message):
        self.manual_nodes.discard(node)
        self.record_messages[node] = message
        self.update_record_status()

    def update_record_status(self):
        message = " ｜ ".join(f"0x{node:04X} · {result}" for node, result in sorted(self.record_messages.items()))
        self.record_status.setText(message)
        self.record_status.setVisible(bool(message))
        self.capture.setEnabled(bool(self.links) and not self.manual_nodes and not self.acquisition.trigger)

    def add_record(self, record, *, restored=False):
        raw = record.raw_snapshot if record is not None else None
        if raw is None or raw.adc_sum not in (1, 4) or len(raw.codes) != FULL_WINDOW:
            return False
        if any(self.history[-i] is record for i in range(1, min(2, len(self.history)) + 1)):
            return False
        self.history.append(record)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, text in enumerate((record.source, record.local_clock or "—", f"{record.reading.sens:04d}",
                                    record.current_rms_text)):
            item = QtWidgets.QTableWidgetItem(text)
            if col == 1 and record.clock:
                item.setToolTip(f"UTC {record.clock}")
            if col == 3 and isinstance(record.reading, CurrentWindow):
                item.setToolTip(record.reading.calibration_status)
            self.table.setItem(row, col, item)
        if not restored:
            self.record_added.emit(record)
        self.export.setEnabled(True)
        return True

    def show_spectrum(self):
        row = self.table.currentRow()
        values, unit = [], "mA"
        if 0 <= row < len(self.history):
            record = self.history[row]
            if record.field:
                from tmr_current import wave_harmonic_rms
                samples, unit = record.field_values()
                values = wave_harmonic_rms(samples, FULL_RATE)
            elif isinstance(record.reading, CurrentWindow):
                values = record.harmonics() * record.reading.display_scale
                unit = record.reading.display_unit
        self.bars.setOpts(x=np.arange(1, len(values) + 1) * 50, height=values)
        self.spectrum.setLabel("left", f"有效值（{unit}）")

    def clear_records(self):
        self.manual_nodes.clear()
        self.periodic.setChecked(False)
        for link in self.links.values():
            if link.pending is not None and link.pending.payload[0] in (CAPTURE, RAW_CAPTURE):
                link.pending.record_discarded = True
        self.record_messages.clear()
        self.history.clear()
        self.table.setRowCount(0)
        self.show_spectrum()
        self.update_record_status()
        self.export.setEnabled(False)

    def export_records(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出双节点采集记录", "TMR.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            self.write_csv(path)
        except OSError as error:
            self.status.setText(f"导出失败 · {error}")

    def write_csv(self, path):
        empty_harmonics = (None,) * 20
        with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("node", "sample_time", "sens", "rms_ma", "time_ms", "current_ma",
                             *(f"h{n}_rms_ma" for n in range(1, 21)), "sample_rate_hz",
                             *RAW_VOLTAGE_CSV_FIELDS, "magnetic_field_g", "required_zero",
                             "trigger_relative_us", "trigger_step_codes"))
            for record in self.history:
                reading = record.reading
                step = record.raw_snapshot.trigger_step
                def trigger_info(index):
                    return (f"{(index-4096)*1e6 / FULL_RATE:.6f}", step) if step else ("", "")
                if isinstance(reading, Snapshot):
                    cal = record.field_calibration
                    gauss = record.field_values()[0] if cal else None
                    for index, values in enumerate(raw_voltage_csv_rows(reading)):
                        writer.writerow((record.source, record.clock, f"{reading.sens:04d}", "",
                                         index * 1000 / FULL_RATE, "", *empty_harmonics, FULL_RATE, *values, gauss[index] if cal else "", cal.zero if cal else "", *trigger_info(index)))
                    continue
                harmonics = record.harmonics()
                for index, values in enumerate(raw_voltage_csv_rows(record.raw_snapshot,
                                                                   reading.calibration_status)):
                    first_row_harmonics = harmonics if index == 0 and len(harmonics) else empty_harmonics
                    writer.writerow((record.source, record.clock, f"{reading.sens:04d}", reading.rms_ma,
                                     index * 1000 / FULL_RATE, reading.analysis_ma[index],
                                     *first_row_harmonics, FULL_RATE, *values, "", "", *trigger_info(index)))

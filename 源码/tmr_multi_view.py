"""Two live TMR waveforms with node-specific readings and records."""

from collections import deque
import csv
from pathlib import Path
import time

import numpy as np

from sensor_waveform_viewer import QtCore, QtWidgets, TimeAxisItem, pg
from tmr_current import (FRAME_SECONDS, fixed_calibration_sens, harmonic_rms, measure_snapshot,
                         supports_current_sens)
from tmr_current_view import (CURRENT_AXIS, CompactText, RecordedWindow,
                              acquisition_help_button, format_utc)
from tmr_wireless import POT, RELEASE, TmrWirelessLink


class TmrMultiView(QtWidgets.QWidget):
    def __init__(self, write, selected_node, parent=None):
        super().__init__(parent)
        self.write = write
        self.selected_node = selected_node
        self.links = {}
        self.latest = {}
        self.lockin = {}
        self.history = deque(maxlen=1000)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)
        tools = QtWidgets.QHBoxLayout()
        self.status = CompactText()
        self.status.setText("等待两块采集板进入一对多")
        tools.addWidget(self.status, 1)
        self.command = QtWidgets.QLineEdit()
        self.command.setPlaceholderText("STATUS / SET SENS / CMD+...")
        self.command.setMaximumWidth(225)
        send = QtWidgets.QPushButton("发送给所选节点")
        send.clicked.connect(self.send_command)
        self.command.returnPressed.connect(self.send_command)
        tools.addWidget(self.command)
        tools.addWidget(send)
        self.capture = QtWidgets.QPushButton("采集一组")
        self.capture.clicked.connect(self.capture_windows)
        self.periodic = QtWidgets.QCheckBox("周期记录")
        self.export = QtWidgets.QPushButton("导出记录 CSV")
        self.export.clicked.connect(self.export_records)
        tools.addWidget(acquisition_help_button(self))
        tools.addWidget(self.capture)
        tools.addWidget(self.periodic)
        tools.addWidget(self.export)
        layout.addLayout(tools)

        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, 1)
        wave = QtWidgets.QWidget()
        wave_layout = QtWidgets.QVBoxLayout(wave)
        wave_layout.setContentsMargins(4, 4, 4, 4)
        wave_layout.setSpacing(4)
        self.tabs.addTab(wave, "双节点波形")
        self.plots = []
        self.plotted = [None, None]
        for color in ("#22d3ee", "#fbbf24"):
            label = QtWidgets.QLabel("等待采集板")
            plot = pg.PlotWidget(axisItems={"bottom": TimeAxisItem("组内时间")})
            plot.setBackground("#111827")
            plot.setLabel("left", CURRENT_AXIS)
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.setXRange(0, FRAME_SECONDS, padding=0)
            plot.enableAutoRange(axis="y")
            wave_layout.addWidget(label)
            wave_layout.addWidget(plot, 1)
            self.plots.append((label, plot.plot([], [], pen=pg.mkPen(color, width=1.2))))

        records = QtWidgets.QWidget()
        records_layout = QtWidgets.QVBoxLayout(records)
        self.tabs.addTab(records, "采集记录与频谱")
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["节点", "采样时间", "SENS", "电流 RMS（mA）"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.show_spectrum)
        records_layout.addWidget(self.table, 1)
        spectrum = pg.PlotWidget()
        spectrum.setBackground("#111827")
        spectrum.setLabel("left", "有效值（mA）")
        spectrum.setLabel("bottom", "频率（Hz）")
        self.bars = pg.BarGraphItem(x=[], height=[], width=32, brush="#38bdf8")
        spectrum.addItem(self.bars)
        spectrum.setXRange(0, 1050, padding=0)
        records_layout.addWidget(spectrum, 1)

    def update_nodes(self, nodes, preferred=None):
        targets = sorted(nodes, key=lambda node: (node != preferred, node))[:2]
        for node in list(self.links):
            if node not in targets:
                self.links.pop(node)
                self.latest.pop(node, None)
                self.lockin.pop(node, None)
        for node in targets:
            if node not in self.links:
                link = TmrWirelessLink(self.write, capture_reply_seconds=0.85,
                                       capture_retries=3, fragment_idle_seconds=0.25,
                                       capture_period_seconds=0.8)
                link.bind(node)
                self.links[node] = link

    def stop(self, release=False):
        if release:
            for link in self.links.values():
                if link.supported:
                    link.send(bytes([RELEASE]), time.monotonic())
        self.update_nodes(())
        self.redraw()

    def showEvent(self, event):
        super().showEvent(event)
        self.redraw()

    def tick(self, now, switching=()):
        for node, link in self.links.items():
            if node not in switching:
                link.tick(now)
        if self.isVisible():
            self.redraw(now)

    def accept(self, frame, now):
        link = self.links.get(frame.node_id)
        if link is None:
            return
        pending = link.pending
        stamp = link.accept(frame, now)
        if stamp is None:
            if pending and pending.payload[0] == POT and link.pending is None:
                self.status.setText(f"0x{frame.node_id:04X} · {link.pot_message}")
            if link.latest is None:
                self.latest.pop(frame.node_id, None)
            return
        if not supports_current_sens(frame.node_id, link.latest.sens):
            self.latest.pop(frame.node_id, None)
            if self.isVisible():
                self.redraw(now)
            return stamp
        reading = measure_snapshot(link.latest, node=frame.node_id)
        record = RecordedWindow(f"0x{frame.node_id:04X}", format_utc(reading.last_utc_us), reading)
        self.latest[frame.node_id] = record
        if len(self.latest) == 2 and self.status.text().startswith(("等待两块", "两块采集板在线 · 等待")):
            self.status.setText("双节点波形更新中")
        if self.isVisible():
            if self.periodic.isChecked():
                self.add_record(record)
            self.redraw(now)
        return stamp

    def redraw(self, now=None):
        now = time.monotonic() if now is None else now
        nodes = sorted(self.links)
        for slot, (label, curve) in enumerate(self.plots):
            if slot >= len(nodes):
                label.setText("等待另一块采集板" if nodes else "等待采集板")
                self.plotted[slot] = None
                if curve.xData is not None:
                    curve.setData([], [])
                continue
            node = nodes[slot]
            link = self.links[node]
            record = self.latest.get(node)
            if record is None:
                self.plotted[slot] = None
                if curve.xData is not None:
                    curve.setData([], [])
                status = link.pot_message or link.range_error or link.message
                if (link.latest and fixed_calibration_sens(node) is not None and
                        not supports_current_sens(node, link.latest.sens)):
                    status = f"TMR2103 · SENS {link.latest.sens:04d} 尚未标定"
                if node in self.lockin:
                    status = f"锁相幅值 {self.lockin[node]:.2f} ADC 码 RMS · " + (
                        status or "等待完整波形")
                label.setText(f"0x{node:04X} · " + (status or "等待完整波形"))
            else:
                reading = record.reading
                if self.plotted[slot] is not record:
                    curve.setData(reading.time_s, reading.wave_ma)
                    self.plotted[slot] = record
                age = now - link.latest.received_at
                suffix = f" · 上一组（{age:.1f} 秒前）" if age > 1.5 else ""
                if age > 1.5 and link.message:
                    suffix += f" · {link.message}"
                calibration = f"{reading.calibration_name} · " if reading.calibration_name else ""
                if calibration and not reading.rms_in_range:
                    suffix += " · 超出标定范围"
                label.setText(f"0x{node:04X} · {calibration}SENS {reading.sens:04d} · "
                              f"RMS {reading.rms_ma:.3f} mA{suffix}")
        self.capture.setEnabled(bool(self.latest))
        self.export.setEnabled(bool(self.history))

    def send_command(self):
        link = self.links.get(self.selected_node())
        if link is None:
            self.status.setText("请在上方选择在线节点")
            return
        text = self.command.text().strip()
        parts = text.split()
        if text == "STATUS":
            link.request_status()
        elif len(parts) == 3 and parts[:2] == ["SET", "SENS"] and parts[2] in ("32", "0032", "512", "0512"):
            if not link.set_fixed(int(parts[2])):
                self.status.setText("当前节点的电流标定固定使用 SENS 0032。")
                return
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
        for node in sorted(self.latest):
            self.add_record(self.latest[node])
        if self.history:
            self.tabs.setCurrentIndex(1)
            self.table.selectRow(self.table.rowCount() - 1)

    def add_record(self, record):
        if any(self.history[-i] is record for i in range(1, min(2, len(self.history)) + 1)):
            return
        if len(self.history) == self.history.maxlen:
            self.table.removeRow(0)
        self.history.append(record)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, text in enumerate((record.source, record.clock or "—", f"{record.reading.sens:04d}",
                                    f"{record.reading.rms_ma:.3f}")):
            self.table.setItem(row, col, QtWidgets.QTableWidgetItem(text))
        self.export.setEnabled(True)

    def show_spectrum(self):
        row = self.table.currentRow()
        values = harmonic_rms(self.history[row].reading) if 0 <= row < len(self.history) else []
        self.bars.setOpts(x=np.arange(1, len(values) + 1) * 50, height=values)

    def export_records(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出双节点采集记录", "TMR.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("node", "sample_time", "sens", "rms_ma", "time_ms", "current_ma",
                                 *(f"h{n}_rms_ma" for n in range(1, 21))))
                for record in self.history:
                    reading = record.reading
                    harmonics = harmonic_rms(reading)
                    for i, value in enumerate(reading.analysis_ma):
                        writer.writerow((record.source, record.clock, reading.sens, reading.rms_ma,
                                         i * 1000 / reading.analysis_rate, value,
                                         *(harmonics if i == 0 else (None,) * len(harmonics))))
        except OSError as error:
            self.status.setText(f"导出失败 · {error}")

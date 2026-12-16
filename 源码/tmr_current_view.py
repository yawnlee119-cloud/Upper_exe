"""TMR monitor workspace on top of the receiver's magnetic waveform stream."""

import csv
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from capture_waveform_image import waveform_png
from plot_tools import PlotTools
from tmr_trace import PointCurve
from sensor_waveform_viewer import QtCore, QtWidgets, SelectionViewBox, TimeAxisItem, pg
from time_windows import TimeWindowSelector
from tmr_acquisition import AcquisitionBar
from tmr_live import GroupHistory, axis_name, display_controls, group_values, magnetic_calibration
from tmr_serial_commands import TmrSerialCommands
from tmr_wireless import POT, RAW_CAPTURE, SET_SENS, Snapshot, TmrWirelessLink
from tmr_current import (AVERAGE_WINDOWS, FRAME_INTERVAL_MS, FRAME_SECONDS, FULL_RATE, FULL_WINDOW,
                         PREVIEW_RATE,
                         SENS_LOW, SENS_WIDE, current_calibration, fixed_calibration_sens,
                         CurrentWindow, current_rms_ma, harmonic_rms, latest_preview, measure_preview, measure_snapshot,
                         preview_range, preview_voltages, read_uart_wave, snapshot_voltages, supports_current_sens,
                         supports_voltage_preview, voltage_preview, wave_harmonic_rms)


TMR_CURRENT_VIEW = "tmr_current"
def current_axis(unit):
    return f"交流电流（{unit}）"


CURRENT_AXIS = current_axis("mA")
VOLTAGE_AXIS = "交流电压（mV）"
RAW_VOLTAGE_CSV_FIELDS = ("window_start_utc", "sample_index", "adc_code", "adc_sum_factor",
                          "adc_voltage_mv", "ac_voltage_mv", "window_voltage_rms_mv", "current_calibration")


@dataclass(frozen=True)
class RecordedWindow:
    source: str
    clock: str
    reading: CurrentWindow | Snapshot
    raw: Snapshot | None = None
    field: bool = False

    @property
    def field_calibration(self):
        if self.field:
            return magnetic_calibration(int(self.source.split()[0], 16), self.reading.sens)

    def field_values(self):
        return group_values(self.reading, int(self.source.split()[0], 16), True)

    @property
    def current_rms_text(self):
        reading = self.reading
        if self.field:
            values, unit = self.field_values()
            return f"均值 {values.mean():.4f} {unit}"
        if isinstance(reading, Snapshot):
            return "未标定"
        return f"{reading.rms_ma * reading.display_scale:.3f} {reading.display_unit}"

    @property
    def local_clock(self):
        if not self.clock:
            return ""
        return datetime.fromisoformat(self.clock).astimezone().replace(tzinfo=None).isoformat(
            sep=" ", timespec="milliseconds")

    def harmonics(self):
        return [] if isinstance(self.reading, Snapshot) else harmonic_rms(self.reading)

    @property
    def raw_snapshot(self):
        return self.reading if isinstance(self.reading, Snapshot) else self.raw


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


def record_voltage(source, frame, field=False):
    if frame.adc_sum is None or len(frame.codes) != FULL_WINDOW:
        return None
    last_us = frame.stamp.utc_ms * 1000 + (FULL_WINDOW - 1) * 1_000_000 // FULL_RATE
    clock = format_utc(last_us) if frame.stamp.valid else ""
    return RecordedWindow(source, clock, frame, field=field)


def raw_voltage_csv_rows(frame, calibration="未标定"):
    start_utc = format_utc(frame.stamp.utc_ms * 1000) if frame.stamp.valid else ""
    voltages = snapshot_voltages(frame)
    for index, (code, voltage) in enumerate(zip(frame.codes, voltages)):
        yield (start_utc, index, int(code), frame.adc_sum, f"{voltage:.6f}",
               f"{voltage - frame.mean_mv:.6f}", f"{frame.rms_mv:.6f}", calibration)


def write_wave_csv(stream, record):
    reading = record.reading
    writer = csv.writer(stream)
    fields = ("source", "window_last_sample_utc", "sens", "sample_rate_hz",
              "relative_time_ms", "current_ma", "window_rms_ma")
    uncalibrated = isinstance(reading, Snapshot)
    raw = record.raw_snapshot
    if raw is not None:
        extra = ("magnetic_field_g", "required_zero") if record.field else ()
        trigger = ("trigger_relative_us", "trigger_step_codes") if raw.trigger_step else ()
        writer.writerow((*fields, *RAW_VOLTAGE_CSV_FIELDS, *extra, *trigger))
        gauss = record.field_values()[0] if record.field_calibration else None
        calibration = "未标定" if uncalibrated else reading.calibration_status
        rms = "" if uncalibrated else f"{reading.rms_ma:.6f}"
        for index, values in enumerate(raw_voltage_csv_rows(raw, calibration)):
            current = "" if uncalibrated else f"{reading.analysis_ma[index]:.6f}"
            writer.writerow((record.source, record.clock, f"{raw.sens:04d}", FULL_RATE,
                             f"{index * 1000 / FULL_RATE:.8f}", current, rms, *values,
                             *((gauss[index], record.field_calibration.zero) if gauss is not None else
                               ("", "") if record.field else ()),
                             *((f"{(index-4096)*1e6 / FULL_RATE:.6f}", raw.trigger_step) if raw.trigger_step else ())))
        return
    writer.writerow(fields)
    for index, current in enumerate(reading.analysis_ma):
        writer.writerow((record.source, record.clock, reading.sens, reading.analysis_rate,
                         f"{index * 1000 / reading.analysis_rate:.8f}", f"{current:.6f}",
                         f"{reading.rms_ma:.6f}"))


def write_capture_batch(path, records):
    dest = Path(path)
    with NamedTemporaryFile(dir=dest.parent, prefix=".电流采集-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        metadata, harmonics = [], []
        with ZipFile(temporary, mode="w", compression=ZIP_DEFLATED) as archive:
            for group, record in enumerate(records, 1):
                name = f"waveforms/{group:06d}.csv"
                image_name = f"waveforms/{group:06d}.png"
                with TextIOWrapper(archive.open(name, "w"), encoding="utf-8-sig", newline="") as stream:
                    write_wave_csv(stream, record)
                reading = record.reading
                raw = record.raw_snapshot
                if record.field:
                    waveform, unit = record.field_values()
                    rate, count, axis = FULL_RATE, len(waveform), axis_name(unit, True)
                    values = wave_harmonic_rms(waveform, rate)
                elif isinstance(reading, Snapshot):
                    rate, count, unit = FULL_RATE, len(reading.codes), "mV"
                    voltage = snapshot_voltages(reading)
                    values = wave_harmonic_rms(voltage, rate)
                    waveform, axis = voltage - reading.mean_mv, VOLTAGE_AXIS
                else:
                    rate, count, unit = reading.analysis_rate, len(reading.analysis_ma), "mA"
                    values = record.harmonics()
                    waveform = reading.analysis_ma * reading.display_scale
                    axis = current_axis(reading.display_unit)
                local_clock = record.local_clock
                subtitle = (f"SENS {reading.sens:04d}   ·   {count} 点   ·   "
                            f"{local_clock or '未授时'}")
                archive.writestr(image_name, waveform_png(waveform, rate, axis,
                                                          f"第 {group} 组 · {record.source}", subtitle))
                start = format_utc(raw.stamp.utc_ms * 1000) if raw is not None and raw.stamp.valid else ""
                metadata.append((group, record.source, start, record.clock, local_clock,
                                 f"{reading.sens:04d}", rate, count, raw is not None, name,
                                 raw.stamp.mono_ms if raw is not None else "", image_name))
                harmonics.extend((group, order, 50 * order, f"{value:.6f}", unit)
                                 for order, value in enumerate(values, 1))
            for name, header, rows in (
                ("records.csv", ("group", "source", "window_start_utc", "window_last_sample_utc",
                                 "window_last_sample_local", "sens", "sample_rate_hz", "points",
                                 "has_raw_adc", "waveform_file", "window_start_mono_ms", "waveform_image"), metadata),
                ("harmonics.csv", ("group", "order", "frequency_hz", "rms", "unit"), harmonics),
            ):
                with TextIOWrapper(archive.open(name, "w"), encoding="utf-8-sig", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(rows)
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)


class BatchExportSignals(QtCore.QObject):
    finished = QtCore.pyqtSignal(str, str, int)


class BatchExportJob(QtCore.QRunnable):
    def __init__(self, path, records):
        super().__init__()
        self.path = path
        self.records = records
        self.signals = BatchExportSignals()

    def run(self):
        error = ""
        try:
            write_capture_batch(self.path, self.records)
        except Exception as exc:
            error = str(exc)
        self.signals.finished.emit(self.path, error, len(self.records))


class BatchExportButton(QtWidgets.QPushButton):
    def __init__(self, records, parent):
        super().__init__("批量导出…", parent)
        self.records = records
        self.setEnabled(False)
        self.clicked.connect(self.choose_archive)

    def choose_archive(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "批量导出传感器记录", "传感器采集.zip", "ZIP (*.zip)")
        if not path:
            return
        job = BatchExportJob(path, tuple(self.records))
        job.signals.finished.connect(self.report_result)
        self.setText("正在导出…")
        self.setEnabled(False)
        QtCore.QThreadPool.globalInstance().start(job)

    def records_added(self):
        if self.text() != "正在导出…":
            self.setEnabled(bool(self.records))

    def report_result(self, path, error, count):
        self.setText("批量导出…")
        self.records_added()
        if error:
            QtWidgets.QMessageBox.warning(self, "批量导出失败", error)
        else:
            self.window().statusBar().showMessage(f"已批量导出 {count} 组 · {path}", 10000)


def show_acquisition_help(parent):
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("磁场与电流采集说明")
    dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
    layout = QtWidgets.QVBoxLayout(dialog)
    content = QtWidgets.QLabel(
        "<p><b>连接与授时</b><br>"
        "连接接收器后，选择顶栏「磁场」或「电流」、在线节点及一对一或一对多模式。"
        "需要记录绝对采样时间时，待采集板显示「已对时」后开始采集。"
        "实时采集时钟、右下角状态栏及记录表均采用电脑本地时间，悬停可查看状态栏对应的 UTC 时间。</p>"
        "<p><b>混合测量</b><br>一对多可在每行切换磁场或电流。磁场需 SENS 0512，DC7A 需 ZERO 0064，DC80 需 ZERO 0256。"
        "切换只改变显示，不写入板卡。请在实验前核实 ZERO。连续波形支持 06 和 07，缺失处断线。"
        "连续模式保留最近一小时接收的所有点，所有时长均逐点绘制，刷新频率只控制绘图。原版 246 B 无节点、档位和时间戳，仅显示归一化码。</p>"
        "<p><b>实时预览与原始采样</b><br>"
        "06 峰谷预览每秒输出 8000 个值，每 0.25 ms 保留两个极值，不能用于精确计时。旧板快速预览含分段平均。"
        "默认连续波形用 102.4 kS/s 循环采样，每 16 点取 1 个原始点，显示 6.4 kS/s。手动或周期记录完整组会短暂停流。完整波形在所有时长逐点绘制，组间不连线，默认不写入历史。"
        "瞬态触发需新固件，点击开始等待后在板端比较相邻输出差值，两种极性均有效。"
        "预填约 40 ms 后开始判定，第 4097 点触发，校验成功自动存档。传输及再次启动前存在盲区。"
        "ADC ×4 表示硬件累加，软件未合并相邻的 ADC 输出。"
        "采集板的有效采样率为 102.4 kS/s，每组记录保存 80 ms、8192 点原始波形。"
        "交流有效值由原始采样统计量计算，并按节点和档位换算。</p>"
        "<p><b>采集与查看</b><br>"
        "点击「采集一组」进行手动记录，或启用「周期记录」。"
        "一对一模式按秒请求，上一组仍在传输时跳过本次请求。"
        "一对多手动采集等待每个在线节点收到一组完整的 8192 点，周期记录按到达的完整组保存。"
        "缺片超时和仅支持兼容预览时，页面会按节点提示未保存。"
        "一对一模式可在「采集记录与谐波」选中记录，查看波形及已标定档位的电流谐波。</p>"
        "<p><b>连续缓存与历史容量</b><br>"
        "「导出连续缓存」保存打开窗口时各节点最近 0.08 至 3600 秒的接收点。NPZ 适合长时段；单节点可选 CSV，多节点可选 ZIP。"
        "连续缓存仅存在内存中，退出或切换采集方式前请先导出。"
        "「历史容量」限制完整记录的文件总量和组数，默认不限。启用后新记录成功保存才轮换最旧记录。</p>"
        "<p><b>数据导出</b><br>"
        "一对一可用「导出本组 CSV」保存选中记录。「批量导出」将每组波形的 CSV 和 PNG 图片、记录索引和谐波保存为 ZIP。"
        "采集记录自动保存在软件目录的「采集历史」中，重新连接或打开软件后仍可查看和批量导出。"
        "完成导出后，可用「清空采集记录」清空磁场和电流的全部采集历史。"
        "记录索引保留节点、档位、UTC 和本地采样时间。E9F9 的 SENS 0512 使用 1–5 A 标定。"
        "其余未标定档位保留 ADC 码和电压，"
        "批量导出的谐波以 mV 表示，电流标为未标定。</p>")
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
    record_added = QtCore.pyqtSignal(object)

    def __init__(self, magnetic_panel, receiver_port, wireless_write, parent=None, *, wireless_mode, batch_records):
        super().__init__(parent)
        self.magnetic = magnetic_panel
        self.field = False
        self.original = False
        self.diagnostics = ""
        self.last_preview_at = 0.
        self.single_raw_pending = False
        self.legacy_wireless = TmrWirelessLink(wireless_write, automatic_capture=False)
        self.wireless = self.legacy_wireless
        self.legacy_wireless.change_strategy("stream")
        self.legacy_wireless.history = GroupHistory()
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
        self.preview_reference = None
        self.reading = None
        self.frame_rms = deque(maxlen=AVERAGE_WINDOWS)
        self.last_frame_end = None
        self.fit_y_on_next_frame = True
        self.record_windows = []
        self.next_periodic_capture = 0.0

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
        self.capture.setToolTip("一对一模式请求并保存一组 80 ms、8192 点原始波形")
        self.capture.clicked.connect(self.capture_window)
        self.periodic = QtWidgets.QCheckBox("周期记录（每秒）")
        self.periodic.setToolTip("每秒请求一组波形，等待上一组传输完成，记录可批量导出")
        self.periodic.toggled.connect(self.reset_capture_schedule)
        self.open_record = QtWidgets.QPushButton("读取存档波形")
        self.open_record.clicked.connect(self.choose_record)
        self.return_live = QtWidgets.QPushButton("返回实时")
        self.return_live.clicked.connect(self.show_live)
        self.return_live.hide()
        self.export = QtWidgets.QPushButton("导出本组 CSV")
        self.export.clicked.connect(self.choose_export)
        self.batch_export = BatchExportButton(batch_records, self)
        self.clear_capture = QtWidgets.QPushButton("清空采集记录")
        actions.addWidget(acquisition_help_button(self))
        for widget in (self.capture, self.periodic, self.open_record, self.return_live, self.export,
                       self.batch_export, self.clear_capture):
            actions.addWidget(widget)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setCornerWidget(action_bar, QtCore.Qt.TopRightCorner)
        layout.addWidget(self.tabs, 1)
        waveform = QtWidgets.QWidget()
        wave_layout = QtWidgets.QVBoxLayout(waveform)
        wave_layout.setContentsMargins(5, 4, 5, 4)
        wave_layout.setSpacing(4)
        self.tabs.addTab(waveform, "实时波形")

        self.gain = QtWidgets.QComboBox()
        self.gain.addItem("自动读取档位", None)
        self.gain.addItem("固定 SENS 0032", SENS_LOW)
        self.gain.addItem("固定 SENS 0512", SENS_WIDE)
        self.gain.setToolTip("有采集板档位回报时自动读取。旧固件可选择已在采集板上确认的实际固定档位。")
        self.gain.currentIndexChanged.connect(self.confirm_range)
        self.pause = QtWidgets.QCheckBox("暂停显示")
        self.refit_y_button = QtWidgets.QPushButton("重设纵轴")
        self.refit_y_button.clicked.connect(self.refit_y)
        self.acquisition = AcquisitionBar(self, lambda: [self.wireless], self.change_acquisition)
        wave_layout.addWidget(self.acquisition)
        meter_bar, meters = readout_bar()
        self.peak_value = add_readout(meters, "峰峰值", "本组最大值减最小值")
        self.rms_value = add_readout(meters, "交流有效值")
        self.average_value = add_readout(meters, "5 帧平均 RMS")
        self.average_caption = meters.itemAt(meters.count()-2).widget()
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
        self.plot.getAxis("bottom").setStyle(maxTickLevel=1)
        self.plot.getAxis("left").setStyle(maxTickLevel=1)
        self.trigger_line = pg.InfiniteLine(pos=.04, angle=90, movable=False,
                                            pen=pg.mkPen("#fbbf24", width=1, style=QtCore.Qt.DashLine))
        self.plot.addItem(self.trigger_line, ignoreBounds=True)
        self.trigger_line.setZValue(-1)
        self.trigger_line.hide()
        self.curve = PointCurve(self.plot, pen=pg.mkPen("#22d3ee", width=1))
        self.curve.setData([], [])
        self.analysis = PlotTools(self.plot, self, pause=self.pause)
        self.analysis.setObjectName("tmrChartTools")
        self.analysis.auto_y.setChecked(False)
        self.analysis.summary.setWordWrap(False)
        self.analysis.summary.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.analysis.summary.setToolTip("波形逐点显示。峰谷预览只用于查看范围，完整组提供有效值。")
        self.duration = TimeWindowSelector()
        self.duration.setToolTip("连续波形按板端时间滚动，缺失处留空。完整波形选择 80 ms 可查看单组 8192 点。")
        self.refresh_rate = display_controls(self.duration, lambda ms: self.timer.setInterval(ms))
        self.duration.setValue(2)
        self.duration.valueChanged.connect(lambda _: self.refresh())
        self.acquisition.zoom.currentIndexChanged.connect(lambda _: self.refresh(force=True))
        self.pause.toggled.connect(lambda _: self.refresh())
        for widget in (self.gain, QtWidgets.QLabel("显示时长"), self.duration, QtWidgets.QLabel("刷新"), self.refresh_rate, self.pause, self.refit_y_button):
            self.analysis.layout().addWidget(widget)
        wave_layout.addWidget(self.analysis)
        wave_layout.addWidget(self.plot, 1)
        self.quality = CompactText()
        self.quality.setStyleSheet("color:#475569;padding:2px;")
        wave_layout.addWidget(self.quality)

        history = QtWidgets.QWidget()
        history_layout = QtWidgets.QHBoxLayout(history)
        self.tabs.addTab(history, "采集记录与谐波")
        recording_layout = QtWidgets.QVBoxLayout()
        self.records = self.make_table(("来源", "采样结束（本地）", "档位", "均值 / RMS"))
        self.records.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        self.records.itemSelectionChanged.connect(self.show_record_details)
        self.records.itemSelectionChanged.connect(self.update_export_button)
        self.tabs.currentChanged.connect(self.update_export_button)
        self.records.cellDoubleClicked.connect(self.show_record_row)
        recording_layout.addWidget(self.records, 1)
        self.record_plot = pg.PlotWidget(axisItems={"bottom": TimeAxisItem("组内时间")})
        self.record_plot.setTitle("采集波形")
        self.record_plot.setLabel("left", CURRENT_AXIS)
        self.record_plot.setXRange(0, FRAME_SECONDS, padding=0)
        self.record_plot.showGrid(x=True, y=True, alpha=0.2)
        self.record_curve = self.record_plot.plot(pen=pg.mkPen("#22d3ee", width=1.3))
        recording_layout.addWidget(self.record_plot, 2)
        history_layout.addLayout(recording_layout, 3)
        spectrum_layout = QtWidgets.QVBoxLayout()
        spectrum = self.harmonic_plot = pg.PlotWidget()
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
        self.timer.setInterval(self.refresh_rate.currentData())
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
            text = f"{self.record.local_clock}（本地）" if self.record.clock else "记录未授时"
        self.clock_state.setText(text or "等待节点授时状态")

    def set_live_connected(self, connected):
        self.live_connected = connected
        if connected and self.preview_node == self.magnetic.node_id and self.magnetic.blocks:
            self.preview_online = True
        self.reset_range()
        self.refresh()

    def select_preview_node(self, node, online, link=None):
        link = link or self.legacy_wireless
        changed = self.preview_node != node or self.wireless is not link
        went_offline = self.preview_online and not online
        self.preview_online = online
        if not changed and not went_offline:
            return
        self.single_raw_pending = False
        self.preview_node, self.wireless = node, link
        self.serial_commands.note("")
        # The first 0xA0 report can arrive before discovery of its first 0x97 frame.
        report = self.range_report
        self.wireless_changed(bool(link.supported))
        if not went_offline and report and node == report[0] and link is self.legacy_wireless:
            if self.field:
                end = self.magnetic.expected
                self.range_start = report[1] if end is None else report[1] + ((end-report[1]+(1<<31))//(1<<32))*(1<<32)
            self.range_report = report
            self.gain.setEnabled(False)
            self.refresh(force=True)

    def set_field(self, field):
        if field == self.field:
            return
        self.field = self.legacy_wireless.field = field
        self.analysis.magnetic_waveform = False
        self.legacy_wireless.auto_target = None
        if self.legacy_wireless.grouped:
            self.legacy_wireless.history = GroupHistory()
            if self.legacy_wireless.latest:
                self.legacy_wireless.history.append(self.legacy_wireless.latest, self.legacy_wireless.node, field)
        self.average_caption.setText("均值" if field or self.original else "5 帧平均 RMS")
        self.analysis.auto_y.setChecked(field)
        if self.legacy_wireless.supported and self.wireless is self.legacy_wireless:
            self.gain.setEnabled(not field and fixed_calibration_sens(self.wireless.node) is None)
        self.reset_live_frame()
        self.analysis.reset()
        if self.record:
            self.show_live()
        self.refresh(force=True)

    def reset_range(self):
        self.live_blocks = self.magnetic.blocks
        self.range_report = None
        self.relay_losses = None
        self.range_start = ((self.magnetic.origin or 0) if self.field and not self.wireless.supported
                            else self.magnetic.expected or 0)
        fixed_sens = fixed_calibration_sens(self.wireless.node)
        with QtCore.QSignalBlocker(self.gain):
            self.gain.setCurrentIndex(self.gain.findData(fixed_sens) if fixed_sens else 0)
        self.gain.setEnabled(not self.original and self.record is None and fixed_sens is None)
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
            if self.wireless.request_gain(sens, time.monotonic()):
                self.reset_live_frame()
                self.serial_commands.note(self.wireless.message)
            else:
                self.serial_commands.note("请选在线采集板，等上一条指令结束后发送 SET SENS 0032 或 0512。调节模式用 CMD+SENS+W。")
            return True
        return False

    def finish_wireless_control(self, message):
        self.serial_commands.note(message)
        index = self.gain.findData(self.wireless.fixed) if self.wireless.fixed is not None else 0
        with QtCore.QSignalBlocker(self.gain):
            self.gain.setCurrentIndex(index)
        if self.continuous_preview:
            self.range_start = self.magnetic.expected or 0
            self.reset_live_frame()
        elif self.wireless.latest is None:
            self.frame_rms.clear()
            self.wireless_drawn = None
            self.fit_y_on_next_frame = True
            self.clear_wave()
        self.refresh()

    def accept_range(self, node, payload):
        start, count, sens = preview_range(payload)
        if self.wireless.supported and not self.continuous_preview:
            return
        if self.magnetic.node_id not in (None, node):
            return
        changed = not self.range_report or (self.range_report[0], self.range_report[3]) != (node, sens)
        self.range_report = node, start, count, sens
        if changed and self.field and not self.continuous_preview:
            end = self.magnetic.expected
            self.range_start = start if end is None else start + ((end-start+(1<<31))//(1<<32))*(1<<32)
            self.reset_live_frame()
        if self.continuous_preview:
            return
        if self.gain.currentData() is not None:
            with QtCore.QSignalBlocker(self.gain):
                self.gain.setCurrentIndex(0)
            self.reset_live_frame()
        self.gain.setEnabled(False)

    def reset_live_frame(self):
        self.last_key = None
        self.preview_reference = None
        self.last_frame_end = None
        self.frame_rms.clear()
        self.fit_y_on_next_frame = True
        if self.record is None:
            self.clear_wave()

    @property
    def continuous_preview(self):
        return not self.wireless.automatic_capture and self.wireless.supported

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

    def on_wireless_snapshot(self):
        # Both the direct 06 link and a selected 07 node feed this panel.
        # The first group starts the paint clock. Later arrivals only feed history.
        if self.record is not None or self.pause.isChecked():
            return
        if self.wireless.streaming:
            if self.last_key is not None or self.wireless.roll.latest is None:
                return
        elif self.wireless.grouped:
            if self.last_key is not None and not self.wireless.latest.trigger_step:
                return
        elif self.wireless_drawn is not None and self.wireless_drawn.sens == self.wireless.latest.sens:
            return
        self.refresh()
        if self.timer.isActive():
            self.timer.start()

    def refresh(self, force=False):
        self.acquisition.setVisible(self.record is None and not self.original)
        self.acquisition.sync()
        visible_frame = self.record.raw_snapshot if self.record else self.wireless.latest
        self.trigger_line.setVisible(bool(visible_frame and visible_frame.trigger_step))
        self.duration.setEnabled(self.record is None and not self.acquisition.trigger)
        self.refresh_rate.setEnabled(self.record is None)
        p = self.magnetic
        if self.record is not None:
            self.quality.setText("存档回放 · 80 ms")
        elif self.original:
            self.quality.setText("原版 246 B · 无采样序号，无法判断整帧丢失 · " + self.diagnostics)
        elif self.wireless.grouped:
            link = self.wireless
            pending = link.pending
            progress = (f"回传 {len(pending.parts)}/{pending.raw_total} 片" if pending and pending.parts else link.message)
            note = link.latest.transport_note if link.latest else ""
            self.quality.setText(" · ".join(filter(None, ["原始组", "102.4 kS/s", "组间不连线", note, progress])))
        elif self.wireless.preview_only:
            self.quality.setText(f"07 分组采样 · 组间不连线 · 重试 {self.wireless.retries} · 超时 {self.wireless.timeouts}")
        else:
            age = time.monotonic()-self.last_preview_at
            lag = f" · 已 {age:.1f} 秒无新数据" if self.last_preview_at and age > .8 else ""
            relay = "中继未回报" if not self.relay_losses else (
                f"中继输入缺 {self.relay_losses[0]} 点 · USB 丢 {self.relay_losses[1]} 帧")
            self.quality.setText(f"未补缺点 {p.gaps} · 补回 {p.recovered_samples} · 重复 {p.duplicates} 帧"
                                 f" · 组间空档 {p.capture_gaps/8000:.3f} s · {relay} · {self.diagnostics}{lag}")
        if self.record is None and not self.original and self.wireless.streaming:
            self.refresh_roll(force)
            return
        self.analysis.envelope = self.duration.value() > 10 and self.record is None and not self.wireless.grouped and not self.wireless.preview_only
        if self.analysis.envelope:
            self.quality.setText(self.quality.full_text + " · 峰谷包络")
        if self.record is None and self.wireless.peak_capable and not self.wireless.grouped:
            self.analysis.envelope = True
        if self.record is None and not self.original and self.wireless.grouped:
            self.refresh_grouped(force)
            return
        if self.record is None and self.wireless is self.legacy_wireless and (self.original or self.field):
            if self.preview_node is not None and not self.original and not getattr(self.window(), "log_source", None) and (
                    not self.preview_online or self.magnetic.node_id not in (None, self.preview_node)):
                self.link_state.setText("等待节点" if self.preview_online else "节点离线")
                self.capture.setEnabled(False)
                return
            self.refresh_field_stream(force)
            return
        if self.record is not None:
            self.link_state.setText("存档回放")
            reading = self.record.reading
            self.set_clock(None)
            if self.record.field:
                self.capture.setEnabled(False)
                self.displayed = self.record
                self.title.setText(self.record.source)
                self.draw_field_group(reading, self.record.field_values(), self.record.field_calibration)
                return
            self.capture.setEnabled(False)
            if isinstance(reading, Snapshot):
                self.range_state.setText(f"SENS {reading.sens:04d} · 记录 · 电流未标定")
                self.title.setText(f"{self.record.source} · {FULL_RATE / 1000:g} kHz")
                if force or self.displayed is not self.record:
                    self.displayed = self.record
                    self.draw_voltage(reading)
                    self.metrics.setText(f"原始 {len(reading.codes)} 点 · 电流未标定")
                return
            calibration = f"{reading.calibration_name} · " if reading.calibration_name else ""
            self.range_state.setText(f"{calibration}SENS {reading.sens:04d} · 记录")
            self.title.setText(f"{self.record.source} · {reading.analysis_rate / 1000:g} kHz")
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
            self.capture.setEnabled(False)
            self.metrics.setText((self.wireless.message or "正在请求所选节点的波形") if self.preview_online else
                                 "等待所选节点上线")
            return

        if self.continuous_preview:
            self.refresh_continuous(force)
            return
        if self.wireless.supported:
            self.refresh_wireless(force)
            if self.wireless.preview_only and self.record is None and not self.pause.isChecked():
                link = self.wireless
                history = link.history
                self.capture.setEnabled(self.live_connected and link.raw_supported is not False and not self.single_raw_pending)
                if history.recent and link.latest is not None:
                    left, right = self.curve.show_stream(history, self.duration.value())
                    self.plot.setLabel("left", axis_name(history.unit, link.field))
                    self.plot.setXRange(left, right, padding=0)
                    self.analysis.set_traces({0: ("磁场" if link.field else "电流", self.curve)})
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
        self.timer.setInterval(self.refresh_rate.currentData())
        self.gain.setItemText(0, "读取档位（蓝牙）" if active else "自动读取档位")
        if active and (self.field or self.wireless.preview_only):
            self.gain.setEnabled(False)
        if active:
            if current_calibration(self.wireless.node, SENS_WIDE):
                hint = "0032 和 0512 各有独立标定。用 SET SENS 0032 或 SET SENS 0512 切换档位。"
            elif fixed_calibration_sens(self.wireless.node):
                hint = "当前节点的电流标定使用 SENS 0032。可在调节模式下设置并保存 SENS 0512。"
            else:
                hint = "自动按原监视器的电压阈值换档。固定档位会经蓝牙设置采集板。"
            self.gain.setToolTip(hint)
            if self.wireless.fixed is not None:
                with QtCore.QSignalBlocker(self.gain):
                    self.gain.setCurrentIndex(self.gain.findData(self.wireless.fixed))
        else:
            self.gain.setToolTip("支持档位回报时自动读取。旧固件可选择已确认的实际固定档位。")
        self.refresh(force=True)

    def draw_field_group(self, frame, data, cal):
        values, unit = data
        self.plot.setLabel("left", axis_name(unit, True))
        self.curve.setData(np.arange(len(values)) * (.08/len(values)), values, autoDownsample=False)
        self.analysis.magnetic_waveform = bool(cal)
        self.analysis.set_traces({0: ("磁场" if cal else "电压", self.curve)})
        self.fit_wave_axes()
        self.plot.enableAutoRange(axis="y")
        self.range_state.setText(f"SENS {frame.sens:04d}" + (f" · 需 ZERO {cal.zero:04d}" if cal else " · 未标定"))
        self.field_readouts(values, unit, frame.mean_mv)
        if frame.adc_sum is None and self.wireless.peak_capable:
            gain = cal.gauss_per_mv if cal else 1.
            mean = frame.mean_mv * gain + (cal.offset_gauss if cal else 0.)
            self.average_value.setText(f"{mean:.4f} {unit}")
            self.rms_value.setText(f"{abs(gain)*frame.rms_mv:.4f} {unit}")
            self.metrics.setText("峰谷预览 · 原始组统计")

    def field_readouts(self, values, unit, mean_mv):
        self.peak_value.setText(f"{np.ptp(values):.4f} {unit}")
        self.rms_value.setText(f"{values.std():.4f} {unit}")
        self.average_value.setText(f"{values.mean():.4f} {unit}")
        self.mean_value.setText(f"{mean_mv:.3f} mV" if mean_mv is not None else "—")
        self.metrics.setText("超出 0–8 G 标定范围" if unit == "G" and not 0 <= values.mean() <= 8
                             else "最近 80 ms · 预览统计")

    def refresh_field_stream(self, force):
        p, link = self.magnetic, self.legacy_wireless
        sens = link.actual_sens if link.supported else self.current_range()[0]
        cal = magnetic_calibration(p.node_id, sens)
        self.link_state.setText("原版波形" if self.original else "连续预览" if p.blocks else "等待波形")
        self.title.setText("原版 · 8 kS/s" if self.original else
                           f"0x{p.node_id:04X} · 8 kS/s" if p.blocks else "等待采集板")
        self.range_state.setText("归一化 ADC" if self.original else
                                 f"SENS 0512 · 需 ZERO {cal.zero:04d}" if cal else
                                 f"SENS {sens:04d} · 未标定" if sens else "等待档位 · 电压预览")
        self.capture.setEnabled(bool(not self.original and link.supported and link.actual_sens is not None
                                     and not link.pending and link.raw_supported is not False and self.live_connected))
        if not p.blocks or p.session_pending or (self.pause.isChecked() and not force):
            return
        if self.live_blocks is not p.blocks:
            self.live_blocks = p.blocks
            self.range_start = 0
            self.reset_live_frame()
        if link.supported and (link.node != p.node_id or
                               (link.pending and link.pending.payload[0] in (SET_SENS, POT))):
            return
        if self.range_report and link.supported and self.range_report[3] != sens:
            return
        key = sens, p.expected, p.recovered_samples, self.duration.value()
        if key == self.last_key and not force:
            return
        if self.last_key and self.last_key[0] != sens:
            self.range_start = max(self.range_start, p.blocks[-1][0])
            self.reset_live_frame()
        window = p.rolling_waveform(first=self.range_start, seconds=self.duration.value())
        if window is None:
            return
        self.last_key = key
        x, codes, left, right = window
        unit = "码" if self.original else "G" if cal else "mV"
        name = "归一化 ADC" if self.original else axis_name(unit, True)
        values = codes if self.original else cal.to_gauss(codes) if cal else preview_voltages(codes)
        if self.plot.getAxis("left").labelText != name:
            self.plot.setLabel("left", name)
        self.plot.getAxis("bottom").setLabel(text="采样相对时间", units=self.plot.getAxis("bottom").labelUnits)
        self.curve.setData(x, values, connect="finite", autoDownsample=False)
        self.plot.setXRange(left, right, padding=0)
        self.analysis.magnetic_waveform = unit == "G"
        self.analysis.set_traces({0: ("磁场" if cal else "ADC" if self.original else "电压", self.curve)})
        if self.fit_y_on_next_frame and np.isfinite(values).any():
            self.fit_y_on_next_frame = False
            self.analysis.auto_y.setChecked(True)
            self.plot.enableAutoRange(axis="y")
        seed = latest_preview(p.blocks, self.range_start)
        if seed and seed[0] == p.expected:
            raw = seed[3]
            volts = preview_voltages(raw)
            y = raw if self.original else cal.to_gauss(raw) if cal else volts
            self.field_readouts(y, unit, None if self.original else volts.mean())
            if link.peak_capable:
                self.clear_peak_statistics()
        else:
            self.metrics.setText("等待连续 80 ms")
            for label in (self.rms_value, self.average_value, self.mean_value, self.peak_value):
                label.setText("—")

    def clear_peak_statistics(self):
        for label in (self.rms_value, self.average_value, self.mean_value):
            label.setText("—")
        self.metrics.setText("峰谷预览 · 采集完整组测 RMS")

    def refresh_continuous(self, force):
        link, panel = self.wireless, self.magnetic
        sens = link.actual_sens
        self.title.setText(f"0x{link.node:04X} · 8 kS/s · 连续预览")
        self.link_state.setText("蓝牙连续预览")
        self.capture.setEnabled(self.live_connected and sens is not None and link.pending is None
                                and link.raw_supported is not False)
        pending_op = link.pending.payload[0] if link.pending else None
        if sens is None or pending_op in (SET_SENS, POT):
            self.range_state.setText("等待采集板确认档位")
            return
        calibrated = supports_current_sens(link.node, sens)
        calibration = current_calibration(link.node, sens)
        profile = calibration or current_calibration(link.node, SENS_LOW)
        name = f"{profile.name} · " if profile else ""
        mode = "调节中" if link.adjusting else "自动" if link.fixed is None else "固定"
        self.range_state.setText(f"{name}SENS {sens:04d} · {mode}" + ("" if calibrated else " · 未标定"))
        status = "8 kS/s 连续预览 · 读数来自最近一次原始采集"
        if pending_op == RAW_CAPTURE:
            status = "正在采集 80 ms · 8192 点原始波形"
        elif link.raw_supported is False:
            status = "当前链路不支持 8192 点原始波形采集"
        elif self.pause.isChecked() and not force:
            status = "显示已暂停"
        self.metrics.setText(status)
        if self.pause.isChecked() and not force:
            return
        if panel.node_id != link.node or panel.session_pending or not panel.blocks:
            return
        if self.range_report is not None and (self.range_report[0], self.range_report[3]) != (link.node, sens):
            return
        if self.last_key is not None and self.last_key[0] != sens:
            self.range_start = panel.expected
            self.reset_live_frame()
        if self.tabs.currentIndex() != 0:
            return
        seconds = self.duration.value()
        key = sens, panel.expected, panel.recovered_samples, seconds
        if self.last_key == key and not force:
            return
        seed = latest_preview(panel.blocks, self.range_start)
        if self.displayed is None and (seed is None or seed[0] != panel.expected):
            for label in (self.mean_value, self.rms_value, self.peak_value):
                label.setText("—")
            self.metrics.setText("等待连续 80 ms")
        if seed is not None and seed[0] == panel.expected and self.displayed is None:
            volts = preview_voltages(seed[3])
            self.mean_value.setText(f"{volts.mean():.3f} mV")
            if not calibrated:
                self.peak_value.setText(f"{np.ptp(volts):.3f} mV")
                self.rms_value.setText(f"{volts.std():.3f} mV")
                self.metrics.setText("未标定 · 80 ms 电压预览")
            if calibrated:
                reading = measure_preview(seed[3], sens, node=link.node)
                self.rms_value.setText(f"{reading.rms_ma * reading.display_scale:.3f} {reading.display_unit}")
                self.peak_value.setText(f"{reading.peak_to_peak_ma * reading.display_scale:.3f} {reading.display_unit}")
                if not pending_op:
                    self.metrics.setText("80 ms 预览估算" + (" · 超出标定范围" if not reading.rms_in_range else ""))
        if link.peak_capable and self.displayed is None:
            self.clear_peak_statistics()
        if self.preview_reference is None:
            if seed is None:
                return
            volts = preview_voltages(seed[3])
            rms = volts.std() or 1.0
            scale = 1.0
            if calibrated:
                if calibration:
                    scale = calibration.slope_ma_per_mv / (1000 if calibration.display_unit == "A" else 1)
                else:
                    scale = current_rms_ma(rms, sens) / rms
            self.preview_reference = volts.mean(), scale
        window = panel.rolling_waveform(first=self.range_start, seconds=seconds)
        if window is None:
            return
        x, codes, left, right = window
        zero, scale = self.preview_reference
        values = (preview_voltages(codes) - zero) * scale
        self.last_key = key
        unit = calibration.display_unit if calibration else "mA"
        axis, trace = (current_axis(unit), "电流") if calibrated else (VOLTAGE_AXIS, "电压")
        if self.plot.getAxis("left").labelText != axis:
            self.plot.setLabel("left", axis)
        bottom = self.plot.getAxis("bottom")
        if bottom.labelText != "采样相对时间":
            bottom.setLabel(text="采样相对时间", units=bottom.labelUnits)
        self.curve.setData(x, values, connect="finite", autoDownsample=False)
        self.plot.setXRange(left, right, padding=0)
        self.analysis.magnetic_waveform = False
        self.analysis.set_traces({0: (trace, self.curve)})
        if self.fit_y_on_next_frame and np.isfinite(values).any():
            self.fit_y_on_next_frame = False
            self.analysis.auto_y.setChecked(True)
            self.plot.enableAutoRange(axis="y")

    def change_acquisition(self):
        self.single_raw_pending = False
        self.periodic.setChecked(False)
        self.periodic.setEnabled(not self.acquisition.trigger)
        self.pause.setChecked(False)
        self.reset_live_frame()
        self.displayed = self.wireless_drawn = None
        if self.acquisition.mode.currentData() == "stream":
            self.duration.setValue(2)
        elif self.acquisition.trigger or self.acquisition.mode.currentData() == "full":
            self.duration.setValue(.08)
        elif self.duration.value() == .08:
            self.duration.setValue(2)
        self.refresh(force=True)

    def reset_capture_schedule(self, _checked):
        self.next_periodic_capture = 0.0

    def request_record(self, now, *, manual):
        if not self.wireless.request_raw(now, manual=manual):
            return False
        self.next_periodic_capture = now + 1.0
        self.capture.setEnabled(False)
        self.metrics.setText("正在采集 80 ms · 8192 点原始波形")
        return True

    def poll_periodic_capture(self, now):
        if self.periodic.isChecked() and now >= self.next_periodic_capture:
            self.request_record(now, manual=False)

    def finish_raw_capture(self, request, completed):
        if not completed:
            self.serial_commands.note(self.wireless.message or "原始波形采集失败")
            return
        frame = self.wireless.latest
        source = f"0x{self.wireless.node:04X} · 蓝牙整组"
        if frame.trigger_step:
            source += f" · 触发 {frame.trigger_step} 码"
        # A periodic save can precede the next paint by several seconds.
        # Keep the live export and readouts tied to the group on screen.
        update_display = not self.wireless.grouped
        if self.field:
            record = record_voltage(source, frame, field=True)
            if update_display:
                self.field_readouts(*record.field_values(), frame.mean_mv)
        elif supports_current_sens(self.wireless.node, frame.sens):
            reading = measure_snapshot(frame, node=self.wireless.node)
            prior = self.displayed if update_display else (self.record_windows[-1] if self.record_windows else None)
            previous = prior.raw if prior is not None and prior.source == source else None
            if previous is None or previous.sens != frame.sens or frame.received_at - previous.received_at > 1.75:
                self.frame_rms.clear()
            self.frame_rms.append(reading.rms_ma)
            if len(self.frame_rms) == AVERAGE_WINDOWS:
                reading = replace(reading, average_ma=sum(self.frame_rms) / AVERAGE_WINDOWS)
            record = RecordedWindow(source, format_utc(reading.last_utc_us), reading, raw=frame)
            if update_display:
                self.show_current_readouts(reading)
        else:
            self.frame_rms.clear()
            record = record_voltage(source, frame)
            if update_display:
                self.reading = None
                _, values = voltage_preview(frame)
                self.show_voltage_readouts(frame, values)
        if update_display:
            self.displayed = record
        if not request.record_discarded:
            self.add_record(record)
            if request.manual_record:
                self.tabs.setCurrentIndex(1)
                self.records.selectRow(self.records.rowCount() - 1)
        self.update_export_button()

    def refresh_roll(self, force):
        link, hist = self.wireless, self.wireless.roll
        f = hist.latest
        mode = "07" if link.preview_only else "06"
        self.link_state.setText("连续波形" if f else "等待连续流")
        self.capture.setEnabled(bool(link.supported and link.raw_supported is not False and
                                     not self.single_raw_pending and not link.adjusting))
        self.title.setText(f"0x{link.node:04X} · {mode} · 6.4 kS/s" if link.node else "等待节点")
        self.analysis.envelope = False
        busy = link.pending and link.pending.payload[0] == RAW_CAPTURE
        if f is None or hist.signature != (link.node, self.field, f.sens):
            self.quality.setText(link.message or "正在等待连续采样数据")
            self.metrics.setText("连续采样需配套固件")
            if self.last_key is not None:
                self.clear_wave()
                self.last_key = None
            return
        age = time.monotonic()-f.received_at
        state = "正在采集原始组" if busy else f"已 {age:.1f} 秒无新数据" if age > .5 else "连续接收"
        self.quality.setText(f"{mode} · {state} · {hist.quality} · 按板端时间 · 逐点显示")
        if self.pause.isChecked() and not force:
            return
        seconds = self.duration.value()
        key = link.node, hist.received, f.received_at, seconds, self.field
        if self.last_key == key and not force:
            return
        self.last_key = key
        left, right = self.curve.show_stream(hist, seconds)
        unit = hist.unit
        axis = axis_name(unit, self.field)
        if self.plot.getAxis("left").labelText != axis:
            self.plot.setLabel("left", axis)
        if self.plot.getAxis("bottom").labelText != "采样相对时间":
            self.plot.getAxis("bottom").setLabel(text="采样相对时间", units="s")
        self.plot.setXRange(left, right, padding=0)
        self.analysis.magnetic_waveform = unit == "G"
        self.analysis.set_traces({0: ("磁场" if unit=="G" else "电压" if unit=="mV" else "电流", self.curve)})
        if self.fit_y_on_next_frame:
            self.fit_y_on_next_frame = False
            self.analysis.auto_y.setChecked(True)
            self.plot.enableAutoRange(axis="y")
        cal = magnetic_calibration(link.node, f.sens) if self.field else None
        self.range_state.setText(f"SENS {f.sens:04d}" + (f" · 需 ZERO {cal.zero:04d}" if cal else ""))
        values = hist.recent[-1][2]
        rms = f.rms_mv
        note = ""
        if self.field:
            if cal:
                rms *= abs(cal.gauss_per_mv)
                if not 0 <= values.mean() <= 8:
                    note = " · 超出标定范围"
        else:
            scale = current_calibration(link.node, f.sens)
            if scale and unit != "mV":
                rms = current_rms_ma(f.rms_mv, f.sens, node=link.node)/(1000 if unit == "A" else 1)
                if not measure_snapshot(f, node=link.node).rms_in_range:
                    note = " · 超出标定范围"
            elif unit != "mV":
                rms = current_rms_ma(rms, f.sens)
        self.mean_value.setText(f"{f.mean_mv:.3f} mV")
        self.peak_value.setText(f"{np.ptp(values):.4f} {unit}")
        self.rms_value.setText(f"{rms:.4f} {unit}")
        self.average_caption.setText("均值" if self.field else "接收点数")
        self.average_value.setText(f"{values.mean():.4f} {unit}" if self.field else f"{hist.covered_ms*6400//1000:,}")
        self.metrics.setText("峰峰值取最新片 · RMS 取 40 ms 原始点" + note)
        self.displayed = None
        self.update_export_button()

    def refresh_grouped(self, force):
        link = self.wireless
        self.capture.setEnabled(bool(link.supported and link.raw_supported is not False
                                    and not self.single_raw_pending and not self.acquisition.trigger))
        self.link_state.setText("等待触发" if link.arm_step else "完整波形")
        self.title.setText(f"0x{link.node:04X} · 102.4 kS/s" if link.node else "等待节点")
        if link.actual_sens is not None:
            self.range_state.setText(f"SENS {link.actual_sens:04d} · 已回读")
        if not link.latest or link.latest.adc_sum is None or not link.history.recent:
            self.last_key = None
            self.metrics.setText(link.message or "等待 8192 点原始组")
            self.displayed = None
            self.update_export_button()
            self.curve.setData([], [])
            for label in (self.rms_value, self.mean_value, self.average_value, self.peak_value):
                label.setText("—")
            return
        if self.pause.isChecked() and not force:
            return
        frame = link.latest
        seconds = self.duration.value()
        key = (frame.stamp.mono_ms, frame.received_at, seconds, self.field)
        if self.last_key != key or force:
            self.last_key = key
            left, right = self.curve.show_stream(link.history, seconds)
            left, right = self.acquisition.limits(frame, left, right)
            unit = link.history.unit
            self.plot.setLabel("left", axis_name(unit, self.field))
            self.plot.getAxis("bottom").setLabel(text="组内时间" if seconds <= .08 else "采样相对时间", units="s")
            self.plot.setXRange(left, right, padding=0)
            self.analysis.magnetic_waveform = unit == "G"
            self.analysis.set_traces({0: ("磁场" if unit=="G" else "电压" if unit=="mV" else "电流", self.curve)})
            if self.fit_y_on_next_frame:
                self.analysis.auto_y.setChecked(True)
                self.plot.enableAutoRange(axis="y")
                self.fit_y_on_next_frame = False
            self.range_state.setText(f"SENS {frame.sens:04d}")
            source = f"0x{link.node:04X} · 蓝牙整组"
            if frame.trigger_step:
                source += f" · 触发 {frame.trigger_step} 码"
            if self.field:
                self.displayed = record_voltage(source, frame, field=True)
                cal = magnetic_calibration(link.node, frame.sens)
                if cal:
                    self.range_state.setText(f"SENS {frame.sens:04d} · 需 ZERO {cal.zero:04d}")
                self.field_readouts(link.history.recent[-1][1], unit, frame.mean_mv)
            elif supports_current_sens(link.node, frame.sens):
                reading = measure_snapshot(frame, node=link.node)
                self.displayed = RecordedWindow(source, format_utc(reading.last_utc_us), reading, raw=frame)
                self.show_current_readouts(reading)
            else:
                self.displayed = record_voltage(source, frame)
                self.show_voltage_readouts(frame, group_values(frame, link.node, False)[0])
            self.update_export_button()
        self.metrics.setText(f"8192 点 · ADC ×{frame.adc_sum} · " +
                             ("触发点 40 ms" if frame.trigger_step else f"{time.monotonic()-frame.received_at:.1f} 秒前"))

    def refresh_wireless(self, force):
        link = self.wireless
        frame = link.latest
        calibration = (current_calibration(link.node, link.actual_sens) or
                       current_calibration(link.node, SENS_LOW))
        self.link_state.setText("蓝牙整组预览")
        self.title.setText(f"0x{link.node:04X} · 实时更新 · 80 ms")
        if link.actual_sens in (SENS_LOW, SENS_WIDE):
            range_mode = "调节中" if link.adjusting else "自动" if link.fixed is None else "固定"
            if calibration and not supports_current_sens(link.node, link.actual_sens):
                range_mode += " · 未标定"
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
        if self.field:
            if frame is self.wireless_drawn and not force:
                return
            self.wireless_drawn = frame
            self.metrics.setText(f"{len(frame.codes)} 点 · 分组预览")
            self.draw_field_group(frame, group_values(frame, link.node, True), magnetic_calibration(link.node, frame.sens))
            return
        if supports_voltage_preview(link.node, frame.sens):
            self.refresh_voltage_preview(frame, force)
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
        points = f"原始 {len(frame.codes)} 点" if frame.adc_sum is not None else f"预览 {len(frame.codes)} 点"
        notice = f"保留上一组 SENS {frame.sens:04d}（{delay:.1f} 秒前）" if delay >= 1.4 or (
            link.actual_sens != frame.sens) else f"{points} · RMS 由板上原始采样计算"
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
        if frame.adc_sum is not None and not self.wireless.preview_only and self.periodic.isChecked() and frame is not prior:
            self.add_record(self.displayed)

    def refresh_voltage_preview(self, frame, force):
        delay = time.monotonic() - frame.received_at
        points = "原始" if frame.adc_sum is not None else "预览"
        notice = f"SENS {frame.sens:04d} 尚未标定 · 交流电压 · {points} {len(frame.codes)} 点"
        if delay >= 1.4:
            notice += f" · 上一组（{delay:.1f} 秒前）"
        self.metrics.setText(notice)
        if frame is self.wireless_drawn and not force:
            return
        prior = self.wireless_drawn
        if prior is None or prior.sens != frame.sens:
            self.frame_rms.clear()
            self.fit_y_on_next_frame = True
        self.wireless_drawn = frame
        if self.displayed is None or self.displayed.reading is not frame:
            self.displayed = record_voltage(f"0x{self.wireless.node:04X} · 蓝牙整组", frame)
        self.draw_voltage(frame)
        self.capture.setEnabled(self.displayed is not None and self.live_connected)
        if not self.wireless.preview_only and self.periodic.isChecked() and frame is not prior and self.displayed is not None:
            self.add_record(self.displayed)

    def draw_voltage(self, frame):
        self.reading = None
        time_s, values = voltage_preview(frame)
        self.plot.setLabel("left", VOLTAGE_AXIS)
        self.curve.setData(time_s, values, autoDownsample=False)
        self.analysis.magnetic_waveform = False
        self.analysis.set_traces({0: ("电压", self.curve)})
        self.fit_wave_axes()
        self.show_voltage_readouts(frame, values)
        self.update_export_button()

    def show_voltage_readouts(self, frame, values):
        peak_to_peak = np.ptp(values)
        self.peak_value.setText(f"{peak_to_peak:.3f} mV")
        self.rms_value.setText(f"{frame.rms_mv:.3f} mV")
        self.average_value.setText("—")
        self.mean_value.setText(f"{frame.mean_mv:.3f} mV")

    def clear_wave(self):
        self.reading = self.displayed = None
        self.plot.setLabel("left", CURRENT_AXIS)
        self.curve.setData([], [])
        self.capture.setEnabled(False)
        self.update_export_button()
        for value in (self.peak_value, self.rms_value, self.average_value, self.mean_value):
            value.setText("—")

    def refit_y(self):
        values = self.curve.yData
        if values is None or not len(values):
            self.fit_y_on_next_frame = True
            return
        if not np.isfinite(values).any():
            return
        self.analysis.auto_y.setChecked(False)
        if self.field or self.original:
            lo, hi = np.nanmin(values), np.nanmax(values)
            pad = max(.001, (hi-lo)*.1)
            self.plot.setYRange(lo-pad, hi+pad, padding=0)
            return
        minimum = 0.01 if self.plot.getAxis("left").labelText == VOLTAGE_AXIS else 0.5
        span = max(float(np.nanmax(np.abs(values))), minimum) * 1.18
        self.plot.setYRange(-span, span, padding=0)

    def fit_wave_axes(self):
        bottom = self.plot.getAxis("bottom")
        if bottom.labelText != "组内时间":
            bottom.setLabel(text="组内时间", units=bottom.labelUnits)
        if self.fit_y_on_next_frame:
            self.fit_y_on_next_frame = False
            self.plot.setXRange(0, FRAME_SECONDS, padding=0)
            if not self.analysis.auto_y.isChecked():
                self.refit_y()

    def draw_current(self, record):
        self.displayed = record
        reading = record.reading
        self.plot.setLabel("left", current_axis(reading.display_unit))
        self.curve.setData(reading.time_s, reading.wave_ma * reading.display_scale, autoDownsample=False)
        self.analysis.magnetic_waveform = False
        self.analysis.set_traces({0: ("电流", self.curve)})
        self.fit_wave_axes()
        self.show_current_readouts(reading)
        self.export.setEnabled(True)

    def show_current_readouts(self, reading):
        self.reading = reading
        unit, scale = reading.display_unit, reading.display_scale
        rms = f"{reading.rms_ma * scale:.3f} {unit}"
        if not reading.rms_in_range:
            rms += " · 超出标定范围"
        self.rms_value.setText(rms)
        self.peak_value.setText(f"{reading.peak_to_peak_ma * scale:.3f} {unit}")
        self.average_value.setText("—" if reading.average_ma is None else f"{reading.average_ma * scale:.3f} {unit}")
        self.mean_value.setText(f"{reading.mean_mv:.3f} mV")

    def capture_window(self):
        if (self.wireless.preview_only or self.wireless.grouped) and self.record is None:
            self.single_raw_pending = True
            self.wireless.next_capture = 0.
            self.capture.setEnabled(False)
            return
        if self.continuous_preview and self.record is None:
            self.request_record(time.monotonic(), manual=True)
            return
        if self.displayed is not None:
            self.add_record(self.displayed)
            self.tabs.setCurrentIndex(1)
            self.records.selectRow(self.records.rowCount() - 1)

    def add_record(self, record, *, restored=False):
        if self.record_windows and self.record_windows[-1] is record:
            return
        self.record_windows.append(record)
        row = self.records.rowCount()
        self.records.insertRow(row)
        for column, value in enumerate((record.source, record.local_clock or "—",
                                        f"{record.reading.sens:04d}", record.current_rms_text)):
            item = QtWidgets.QTableWidgetItem(value)
            if column == 1 and record.clock:
                item.setToolTip(f"UTC {record.clock}")
            if column == 3 and isinstance(record.reading, CurrentWindow):
                item.setToolTip(record.reading.calibration_status)
            self.records.setItem(row, column, item)
        if not restored:
            self.record_added.emit(record)

    def show_record_row(self, row, _column):
        self.show_record(self.record_windows[row])

    def clear_records(self):
        self.periodic.setChecked(False)
        self.single_raw_pending = False
        pending = self.wireless.pending
        if pending is not None and pending.payload[0] == RAW_CAPTURE:
            pending.record_discarded = True
        self.record_windows.clear()
        self.records.setRowCount(0)
        if self.record is not None:
            self.show_live()
        self.show_record_details()
        self.update_export_button()

    def show_record_details(self):
        row = self.records.currentRow()
        unit = "mA"
        if 0 <= row < len(self.record_windows):
            record = self.record_windows[row]
            reading = record.reading
            if record.field:
                samples, unit = record.field_values()
                axis = axis_name(unit, True)
                x = np.arange(len(samples)) / FULL_RATE
                values = wave_harmonic_rms(samples, FULL_RATE)
            elif isinstance(reading, Snapshot):
                x, samples = voltage_preview(reading)
                axis = VOLTAGE_AXIS
                values = []
            else:
                unit = reading.display_unit
                samples = reading.analysis_ma * reading.display_scale
                x = np.arange(len(samples)) / reading.analysis_rate
                axis = current_axis(unit)
                values = record.harmonics() * reading.display_scale
            self.record_plot.setTitle(f"采集波形 · {len(samples)} 点")
            self.record_plot.setLabel("left", axis)
            self.record_curve.setData(x, samples)
            self.record_plot.setXRange(0, FRAME_SECONDS, padding=0)
            self.record_plot.enableAutoRange(axis="y")
        else:
            self.record_plot.setTitle("采集波形")
            self.record_curve.setData([], [])
            values = []
        self.harmonic_bars.setOpts(x=np.arange(1, len(values) + 1), height=values)
        self.harmonic_plot.setLabel("left", f"有效值（{unit}）")
        self.harmonics.horizontalHeaderItem(2).setText(f"有效值（{unit}）")
        self.harmonics.setRowCount(len(values))
        for order, value in enumerate(values, 1):
            for column, text in enumerate((str(order), str(50 * order), f"{value:.4f}")):
                self.harmonics.setItem(order - 1, column, QtWidgets.QTableWidgetItem(text))

    def export_record(self):
        row = self.records.currentRow()
        if self.tabs.currentIndex() == 1:
            return self.record_windows[row] if 0 <= row < len(self.record_windows) else None
        return self.displayed

    def update_export_button(self):
        self.export.setEnabled(self.export_record() is not None)

    def choose_export(self):
        record = self.export_record()
        if record is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出本组波形", "TMR波形.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            self.write_csv(path, record)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "导出失败", str(exc))

    def write_preview_csv(self, path):
        p, link = self.magnetic, self.legacy_wireless
        sens = link.actual_sens if link.supported else self.current_range()[0]
        cal = magnetic_calibration(p.node_id, sens) if self.field else None
        ref = None if self.field else self.preview_reference
        current = current_calibration(p.node_id, sens) if ref else None
        unit = "ADC" if self.original else "G" if cal else current.display_unit if current else "mV"
        kind = "original" if self.original else "magnetic" if self.field else "current"
        with open(path, "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(("node_id", "sensor_type", "sample_index", "elapsed_s", "sampled_at_utc_us",
                             "sample_rate_hz", "sample", "converted_value", "unit", "sens", "gap_before",
                             "preview_format", "bin_start_s", "bin_width_us"))
            expected = None
            for index, block in p.blocks:
                samples = block.samples
                if self.original:
                    values = samples
                elif cal:
                    values = cal.to_gauss(samples)
                elif current:
                    values = (preview_voltages(samples) - ref[0]) * ref[1]
                else:
                    values = preview_voltages(samples)
                for i in range(max(0, self.range_start-index), len(samples)):
                    first = index + i
                    utc = block.stamp.utc_ms * 1000 + 125*i if block.stamp.valid else ""
                    writer.writerow(("" if self.original else f"0x{p.node_id:04X}", kind, first,
                                     (first - p.origin) / block.rate, utc, block.rate, samples[i], values[i],
                                     unit, "" if self.original or sens is None else f"{sens:04d}",
                                     "" if self.original or expected is None else first-expected,
                                     "original" if self.original else "extrema_pair" if link.peak_capable else "legacy",
                                     ((first & ~1) - p.origin) / block.rate if link.peak_capable else "",
                                     250 if link.peak_capable else ""))
                    expected = first+1

    def write_csv(self, path, record=None):
        record = self.export_record() if record is None else record
        with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
            write_wave_csv(stream, record)

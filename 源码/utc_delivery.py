"""UTC waveform viewer with node- and channel-directed DC discharge control."""
import argparse
import csv
import json
import math
import numpy as np
import re
import sys
import struct
import time
from time_windows import configure_window_combo
from air_status import AirStatusButton
from datetime import datetime, timezone
from pathlib import Path

from capture_history import CaptureHistory
from dac_scan import FourChannelScan, PARAMETERS
from plot_tools import PlotTools
from mode_view import (ModePanel, MODE_CATEGORY, RAW, LOCKIN, LOCKIN_GROUP, decode_info, decode_measurements,
                       four_channel_legacy, legacy_lockin_blocks, validate_mode)
from magnetic_view import WaveBlock, MagneticPanel, decode_wave, DEVICE_INFO, MAGNETIC_WAVEFORM, ELECTRIC, MAGNETIC
from tmr_current_view import TMR_CURRENT_VIEW, TmrCurrentPanel
from tmr_multi_view import TmrMultiView
from tmr_wireless import (COMMAND as TMR_WIRELESS_COMMAND, REPLY as TMR_WIRELESS_REPLY,
                          WAVE as TMR_WIRELESS_WAVE, RAW_WAVE as TMR_WIRELESS_RAW_WAVE,
                          RAW_CAPTURE as TMR_WIRELESS_RAW_CAPTURE)
from tmr_wireless import POT as TMR_WIRELESS_POT, SET_MODE as TMR_WIRELESS_SET_MODE
from sensor_waveform_viewer import (
    MainWindow, MultiFrameParser, multi_encode, decode_measurement_records, QtCore, QtGui, QtWidgets, SampleTime, RelayState,
    MULTI_CMD_RELAY_DISCHARGE, MULTI_EVT_RELAY_STATE, MULTI_CMD_SCAN_START, MULTI_CMD_ABORT, MULTI_CMD_SET_DAC,
    MULTI_EVT_SENSOR_READINGS, MULTI_EVT_SCAN_POINTS, MULTI_EVT_SCAN_BEGIN, MULTI_EVT_SCAN_END,
    MULTI_EVT_ACK, MULTI_EVT_NACK, MULTI_CMD_RELEASE_LINK, MULTI_STATUS_NAMES,
)

APP_NAME = "传感器波形查看器 · UTC交付版"
APP_VERSION = "2026.12.16.1"
SERIAL_BAUD = 2_000_000
LEGACY_VIEW = "legacy"
SUBMODE_NAMES = {
    1: "单路原始波形", 2: "多路 ADC 原始波形", 3: "单路原始波形",
    4: "单路一对多 · 锁相幅值", 5: "多路 ADC 锁相幅值",
    6: "一对一 · 原始波形", 7: "一对多 · 锁相幅值",
    9: "单路一对多波形（自动量程）",
}
SINGLE_ADC_NOTE = "16 位无符号 ADC 码，按采样率逐点绘制。"
DATA_NOTES = {
    9: "各节点一路 8 kHz 波形。16 位折算码减 32768 得居中值。",
    1: SINGLE_ADC_NOTE,
    2: "每帧一路 16 位无符号 ADC 码，按采样率分别绘制各通道波形。",
    3: SINGLE_ADC_NOTE,
    4: "32 位无符号锁相值除以 100，按节点绘制有效值（ADC count RMS）。",
    5: "每通道一个 32 位无符号锁相值，除以 100 后分通道绘制有效值（ADC count RMS）。",
    6: "16 位无符号磁场采样码，按采样率逐点绘制，分组采集保留组间空档。",
    7: "32 位无符号锁相值除以 100，分节点显示参考频率处的有效值（ADC count RMS）。",
}
LEGACY_NOTES = {
    "交流": "取每条记录的 16 位 ADC 码，按节点和接收时间绘制。",
    "直流": "按节点绘制锁相有效值（ADC count RMS），16 位值直接使用，32 位值除以 100。",
    "磁场": "16 位无符号采样码按 8 kHz 绘制，减 32768 得居中值。",
}
TIME_COLUMNS = [
    "sampled_at_utc_ms", "sampled_at_utc", "sample_mono_ms", "sample_block_seq",
    "time_sync_id", "sample_time_uncertainty_ms", "sample_time_state",
    "sample_time_valid", "sample_time_reference",
]


def utc_text(milliseconds):
    if not milliseconds:
        return ""
    try:
        return datetime.fromtimestamp(milliseconds / 1000, timezone.utc).isoformat(timespec="milliseconds")
    except (ValueError, OverflowError, OSError):
        return f"UTC {milliseconds} ms"


def local_sample_time(stamp):
    try:
        local = datetime.fromtimestamp(stamp.utc_ms / 1000, timezone.utc).astimezone()
    except (ValueError, OverflowError, OSError):
        return "采集板时间超出显示范围"
    label = "已对时" if stamp.state == 1 else "保持授时"
    return f"{label} · {local:%Y-%m-%d %H:%M:%S}（本地）"


def time_fields(stamp, scan=False):
    reference = "last_block_end_in_average" if scan else "adc_block_end"
    if stamp is None:
        return ["", "", "", "", "", "", "", False, "legacy_no_timestamp"]
    return [stamp.utc_ms if stamp.valid else "", utc_text(stamp.utc_ms) if stamp.valid else "",
            stamp.mono_ms, stamp.block_seq, stamp.sync_id, stamp.uncertainty_ms,
            stamp.state, stamp.valid, reference]


def extract_air_log(text):
    """Read only CRC-verified raw_hex frames; never infer samples from log prose."""
    entries = []
    rejected = 0
    decoder = json.JSONDecoder()
    for line in text.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            record, _ = decoder.raw_decode(line[start:])
        except ValueError:
            continue
        if not isinstance(record, dict) or "raw_hex" not in record:
            continue
        try:
            raw = bytes.fromhex(record["raw_hex"])
            parser = MultiFrameParser()
            frames = parser.feed(raw)
            if len(frames) != 1 or parser.discarded_bytes or parser.buffer:
                raise ValueError("invalid frame")
            mono = record.get("received_mono_ms")
            mono = float(mono) if isinstance(mono, (float, int)) else None
            entries.append((raw, mono))
        except (ValueError, TypeError):
            rejected += 1
    return entries, rejected


def read_log(path):
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace")


class DeliveryWindow(MainWindow):
    pc_time_write = QtCore.pyqtSignal(int, int, bool)
    multi_time_axis_title = "接收相对时间"
    def __init__(self, capture_history=None):
        self.capture_history = capture_history if capture_history is not None else CaptureHistory()
        self.profile_type = None
        self.display_profile = None
        self.delivery_ready = False
        self.show_offline_history = True
        self.last_import_summary = None
        self.log_source = None
        self.serial_live = False
        self.preview_replay_node = None
        self.preview_requests = {}
        self.tmr_wireless_node = None
        self.tmr_known_nodes = set()
        self.tmr_mode_pending = {}
        self.tmr_workspace_mode_chosen = False
        self.tmr_switch_deadline = 0.0
        self.tmr_switch_attempts = {}
        self.pc_time_id = 0
        self.pc_time_requests = {}
        self.pc_time_error = ""
        self.pc_time_feedback_at = None
        self.auto_pc_time = False
        self.relay_time_source = ""
        self.relay_report_at = None
        super().__init__()
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.close_on_app_quit)
        self.setWindowTitle(f"{APP_NAME}  {APP_VERSION} · TMR v0.5.7")
        self.resize(1280, 790)
        self.multi_mode.setChecked(True)
        self.multi_hold_data.setChecked(True)
        self.user_selected_category = False
        self.profile_by_node = {}
        self.node_capabilities = {}
        self.release_requests = {}
        self.announced_categories = set()
        self.legacy_categories = set()
        self.manual_submodes = {}
        self.detected_submodes = {}
        self.selector_category = None
        self.make_monitor_layout()
        self.tmr_wireless_timer = QtCore.QTimer(self)
        self.tmr_wireless_timer.setInterval(20)
        self.tmr_wireless_timer.timeout.connect(self.poll_tmr_wireless)
        self.delivery_ready = True
        self.on_sensor_mode_changed()
        if self.capture_history.skipped:
            self.statusBar().showMessage(
                f"有 {self.capture_history.skipped} 组采集历史无法读取，其余记录已恢复", 15000)
        self.disable_command_controls()
        self.health_timer = QtCore.QTimer(self)
        self.health_timer.timeout.connect(self.check_input_health)
        self.health_timer.timeout.connect(self.dac_scan.tick)
        self.pc_time_write.connect(self.worker.write_pc_time)
        self.pc_time_timer = QtCore.QTimer(self)
        self.pc_time_timer.timeout.connect(self.refresh_pc_time)
        self.pc_time_timer.setInterval(1000)
        self.content_stack.currentChanged.connect(self.update_tmr_wireless)
        self.health_timer.start(1000)
        self.serial_opened_at = None
        self.frames_at_open = 0

    def make_monitor_layout(self):
        self.duration_combo.blockSignals(True)
        configure_window_combo(self.duration_combo)
        self.duration_combo.setToolTip("选择显示时窗")
        self.duration_combo.blockSignals(False)
        root = self.centralWidget().layout()
        toolbar = root.itemAt(0).layout()
        while toolbar.count():
            old = toolbar.takeAt(0)
            if old.widget() is not None:
                old.widget().hide()
        self.port_combo.parentWidget().hide()
        self.baud_combo.setCurrentText(str(SERIAL_BAUD))
        self.mag_mode = QtWidgets.QCheckBox("磁场")
        self.current_mode = QtWidgets.QCheckBox("电流")
        self.sensor_modes.addButton(self.mag_mode)
        self.sensor_modes.addButton(self.current_mode)
        self.ac_mode.setText("交流")
        self.dc_mode.setText("直流")
        for button in (self.dc_mode, self.ac_mode, self.mag_mode, self.current_mode):
            toolbar.addWidget(button)
            button.show()
            button.pressed.connect(self.select_category_manually)
        self.mag_mode.toggled.connect(self.on_sensor_mode_changed)
        self.current_mode.toggled.connect(self.on_sensor_mode_changed)
        toolbar.addSpacing(16)
        self.port_combo.setMaximumWidth(250)
        self.port_combo.setToolTip("选择接收器的 USB 串口。系统蓝牙虚拟串口不连接自制接收器。")
        for widget in (self.port_combo, self.refresh_button, self.connect_button):
            toolbar.addWidget(widget)
            widget.show()
        self.receiver_type = QtWidgets.QComboBox()
        self.receiver_type.addItem("V2 · 2000000", SERIAL_BAUD)
        self.receiver_type.addItem("原版 · 460800", 460800)
        self.receiver_type.addItem("原版 · 921600", 921600)
        self.receiver_type.setMinimumWidth(140)
        self.receiver_type.setToolTip("自制接收器用 V2。原版 USART1 源码为 460800，旧软件默认 921600。采集板直连用 115200。")
        self.receiver_type.currentIndexChanged.connect(self.choose_receiver)
        toolbar.addWidget(self.receiver_type)
        self.session_reset_button = QtWidgets.QPushButton("复位")
        self.session_reset_button.setToolTip("关闭串口并复位实时显示，保留采集记录")
        self.session_reset_button.clicked.connect(self.reset_session)
        toolbar.addWidget(self.session_reset_button)
        self.multi_relay_button.setText("放电")
        self.multi_relay_button.setToolTip("选中通道放电 2 秒")
        toolbar.addWidget(self.multi_relay_button)
        self.multi_relay_status.setWordWrap(False)
        toolbar.addWidget(self.multi_relay_status)
        toolbar.addStretch(1)
        self.air_status = AirStatusButton(self)
        toolbar.addWidget(self.air_status)
        self.import_button = QtWidgets.QPushButton("Air 调试日志")
        self.import_button.clicked.connect(self.choose_log)
        self.debug_log_button.setText("蓝牙调试日志")
        toolbar.addWidget(self.import_button)
        toolbar.addWidget(self.debug_log_button)
        self.debug_log_button.show()

        self.multi_target_label.hide()
        self.multi_release_button.hide()
        node_bar = QtWidgets.QHBoxLayout()
        self.submode_box = QtWidgets.QComboBox()
        self.submode_box.setAccessibleName("子模式")
        self.submode_box.currentIndexChanged.connect(self.change_submode)
        self.submode_label = QtWidgets.QLabel("子模式")
        node_bar.addWidget(self.submode_label)
        node_bar.addWidget(self.submode_box)
        self.disconnect_nodes = QtWidgets.QComboBox()
        self.disconnect_nodes.setMinimumWidth(170)
        self.disconnect_button = QtWidgets.QPushButton("断开节点")
        self.disconnect_status = QtWidgets.QLabel()
        node_bar.addWidget(QtWidgets.QLabel("节点"))
        node_bar.addWidget(self.disconnect_nodes)
        node_bar.addWidget(self.disconnect_button)
        node_bar.addWidget(self.disconnect_status)
        self.tmr_mode_button = QtWidgets.QToolButton()
        self.tmr_mode_button.setText("蓝牙模式")
        self.tmr_mode_button.setMinimumWidth(96)
        self.tmr_mode_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(self.tmr_mode_button)
        menu.addAction("06 · 连续波形", lambda: self.send_tmr_mode(6))
        menu.addAction("07 · 一对多锁相", lambda: self.send_tmr_mode(7))
        menu.addSeparator()
        menu.addAction("兼容 · 查看锁相幅值", lambda: self.compatibility_view(7))
        menu.addAction("兼容 · 原始通道", lambda: self.compatibility_view(6))
        menu.addAction("返回统一波形", lambda: self.compatibility_view(None))
        self.tmr_mode_button.setMenu(menu)
        self.tmr_mode_button.hide()
        node_bar.addWidget(self.tmr_mode_button)
        self.tmr_workspace_mode = QtWidgets.QComboBox()
        self.tmr_workspace_mode.setAccessibleName("TMR 采集方式")
        self.tmr_workspace_mode.addItem("一对一", 6)
        self.tmr_workspace_mode.addItem("一对多", 7)
        self.tmr_workspace_mode.activated.connect(self.request_tmr_workspace)
        self.tmr_workspace_mode.hide()
        node_bar.addWidget(self.tmr_workspace_mode)
        self.time_button = QtWidgets.QPushButton("授时")
        self.time_button.setCheckable(True)
        self.time_button.setEnabled(False)
        self.time_button.setToolTip("使用电脑 UTC 持续授时，再次点击交还 GNSS")
        self.time_button.clicked.connect(self.toggle_pc_time)
        self.pc_time_status = QtWidgets.QLabel()
        self.tmr_time_status = QtWidgets.QLabel()
        self.tmr_time_status.hide()
        node_bar.addWidget(self.time_button)
        node_bar.addWidget(self.pc_time_status)
        node_bar.addWidget(self.tmr_time_status)
        self.single_dac_bar = QtWidgets.QWidget()
        dac_bar = QtWidgets.QHBoxLayout(self.single_dac_bar)
        dac_bar.setContentsMargins(0, 0, 0, 0)
        self.single_scan_button = QtWidgets.QPushButton("DAC 扫描")
        self.single_dac_value = QtWidgets.QSpinBox()
        self.single_dac_value.setRange(0, 65535)
        self.single_dac_value.setValue(32768)
        self.single_dac_value.setPrefix("DAC ")
        self.single_set_button = QtWidgets.QPushButton("设置 DAC")
        self.single_save_button = QtWidgets.QPushButton("保存 DAC")
        self.single_dac_status = QtWidgets.QLabel()
        for widget in (self.single_scan_button, self.single_dac_value, self.single_set_button,
                       self.single_save_button, self.single_dac_status):
            dac_bar.addWidget(widget)
        self.single_scan_button.clicked.connect(lambda: self.show_dac_scan(self.disconnect_nodes.currentData()))
        self.single_set_button.clicked.connect(lambda: self.set_single_node_dac(False))
        self.single_save_button.clicked.connect(lambda: self.set_single_node_dac(True))
        node_bar.addWidget(self.single_dac_bar)
        node_bar.addStretch(1)
        root.insertLayout(1, node_bar)
        self.data_note = QtWidgets.QLabel()
        self.data_note.setAccessibleName("数据说明")
        self.data_note.hide()
        root.insertWidget(2, self.data_note)
        self.disconnect_button.clicked.connect(self.release_selected_node)
        self.disconnect_nodes.currentIndexChanged.connect(self.update_disconnect_controls)
        self.disconnect_nodes.currentIndexChanged.connect(self.refresh_time_labels)
        self.disconnect_nodes.activated.connect(self.request_tmr_node)
        self.multi_relay_controls.hide()
        self.multi_dc_controls.hide()
        self.multi_banner_detail.parentWidget().hide()
        for label in self.findChildren(QtWidgets.QLabel):
            if label.text().startswith("断开后暂缓重连"):
                label.hide()
        self.multi_node_table.parentWidget().setTitle("节点")
        self.multi_show_all.setText("叠加节点")
        self.multi_save_button.setText("导出 CSV")
        self.multi_clear_button.setText("清空")
        filters = self.multi_save_button.parentWidget().layout()
        filters.addWidget(QtWidgets.QLabel("时窗"), 3, 0)
        filters.addWidget(self.duration_combo, 3, 1)
        self.duration_combo.show()
        scan_layout = self.multi_plot_tabs.widget(1).layout()
        export_scan = QtWidgets.QPushButton("导出扫描")
        export_scan.clicked.connect(self.export_multi_dc_scan)
        scan_layout.insertWidget(0, export_scan, 0, QtCore.Qt.AlignRight)
        self.source_label = self.status_left
        self.gateway_time_label = QtWidgets.QLabel("接收器 UTC —")
        self.sample_time_label = QtWidgets.QLabel("节点 UTC —")
        self.statusBar().addPermanentWidget(self.gateway_time_label)
        self.statusBar().addPermanentWidget(self.sample_time_label)
        self.magnetic_panel = MagneticPanel(self)
        self.content_stack.addWidget(self.magnetic_panel)
        self.magnetic_panel.export.clicked.connect(self.export_magnetic_csv)
        self.mode_panel = ModePanel()
        self.content_stack.addWidget(self.mode_panel)
        self.multi_plot_tabs.currentChanged.connect(self.update_data_note)
        self.tmr_batch_records = [record for _, record in self.capture_history.entries]
        self.tmr_current_panel = TmrCurrentPanel(
            self.magnetic_panel,
            lambda: self.port_combo.currentData() if self.connect_button.isChecked() else None,
            self.write_tmr_wireless,
            self, wireless_mode=self.send_tmr_mode, batch_records=self.tmr_batch_records)
        self.content_stack.addWidget(self.tmr_current_panel)
        self.live_export = QtWidgets.QPushButton("导出预览")
        self.live_export.setToolTip("导出连续流最近 10 秒内的 ADC 码、采样序号和换算值。")
        self.live_export.clicked.connect(self.export_magnetic_csv)
        node_bar.addWidget(self.live_export)
        self.tmr_multi_view = TmrMultiView(self.write_tmr_wireless, self.disconnect_nodes.currentData, self,
                                         batch_records=self.tmr_batch_records)
        self.tmr_current_panel.record_added.connect(lambda record: self.add_tmr_batch_record("single", record))
        self.tmr_multi_view.record_added.connect(lambda record: self.add_tmr_batch_record("multi", record))
        for view, record in self.capture_history.entries:
            panel = self.tmr_current_panel if view == "single" else self.tmr_multi_view
            panel.add_record(record, restored=True)
        for panel in (self.tmr_current_panel, self.tmr_multi_view):
            panel.clear_capture.clicked.connect(self.clear_tmr_records)
            panel.acquisition.capacity.clicked.connect(self.tmr_history_settings)
        self.update_tmr_record_buttons()
        self.tmr_current_panel.serial_commands.direct_closed.connect(self.refresh_tmr_after_direct)
        self.content_stack.addWidget(self.tmr_multi_view)
        self.dac_scan = FourChannelScan(self)
        self.single_dac_value.valueChanged.connect(self.dac_scan.dac_value.setValue)
        self.dac_scan.dac_value.valueChanged.connect(self.single_dac_value.setValue)
        self.mode_panel.scan_button.clicked.connect(self.open_dac_scan)
        self.mode_panel.channel_box.activated.connect(self.select_waveform_dac_node)
        self.mode_panel.channel_box.currentIndexChanged.connect(self.update_multi_relay_controls)
        self.mode_panel.mode_box.currentIndexChanged.connect(self.update_multi_relay_controls)
        self.legacy_analysis = PlotTools(self.multi_plot, self, pause=self.multi_pause_button, auto_y=self.multi_auto_y)
        # Keep the plot as a tab and place its compact tools immediately above it.
        parent_layout = self.multi_plot_tabs.parentWidget().layout()
        parent_layout.insertWidget(parent_layout.indexOf(self.multi_plot_tabs), self.legacy_analysis)
        self.legacy_scan_analysis = PlotTools(self.multi_scan_plot, self, time_axis=False)
        scan_layout.insertWidget(1, self.legacy_scan_analysis)

    def refresh_multi_plot(self):
        super().refresh_multi_plot()
        if hasattr(self, 'legacy_analysis'):
            self.legacy_analysis.set_traces({n:(f"0x{n:04X}",c) for n,c in self.multi_curves.items()})

    def select_waveform_dac_node(self, *_):
        key = self.mode_panel.channel_box.currentData()
        if key and key[1] == 4:
            self.disconnect_nodes.setCurrentIndex(self.disconnect_nodes.findData(key[0]))

    def on_multi_node_selected(self):
        super().on_multi_node_selected()
        if self.delivery_ready and self.content_stack.currentIndex() == 1 and self.dc_mode.isChecked():
            self.disconnect_nodes.setCurrentIndex(self.disconnect_nodes.findData(self.multi_selected_node_id))

    def refresh_multi_scan_plot(self):
        super().refresh_multi_scan_plot()
        if hasattr(self, 'legacy_scan_analysis'):
            node = self.multi_nodes.get(self.multi_selected_node_id)
            self.legacy_scan_analysis.set_traces({node.node_id:(f"0x{node.node_id:04X}",self.multi_scan_curve)} if node else {})

    def update_disconnect_controls(self, *_):
        if not self.delivery_ready:
            return
        cat = self.current_category()
        tmr_workspace = self.in_tmr_workspace()
        nodes = [n for n in self.multi_nodes.values() if
            (tmr_workspace or n.node_id not in self.profile_by_node or
             MODE_CATEGORY[self.profile_by_node[n.node_id][0]] == cat)]
        if tmr_workspace:
            nodes = [n for n in nodes if n.node_id in self.tmr_known_nodes]
        elif cat in self.manual_submodes:
            visible_mode = (self.manual_submodes[cat] if self.content_stack.currentWidget() is self.mode_panel
                            else None)
            nodes = [n for n in nodes if self.profile_by_node.get(n.node_id, (None,))[0] == visible_mode]
        ids = [n.node_id for n in nodes]
        if ids != [self.disconnect_nodes.itemData(i) for i in range(self.disconnect_nodes.count())]:
            old = self.disconnect_nodes.currentData()
            self.disconnect_nodes.blockSignals(True)
            self.disconnect_nodes.clear()
            for node in nodes:
                self.disconnect_nodes.addItem(f"0x{node.node_id:04X}", node.node_id)
            default = next((i for i, n in enumerate(nodes) if n.online), 0) if tmr_workspace else -1
            self.disconnect_nodes.setCurrentIndex(self.disconnect_nodes.findData(old) if old in ids else
                                                 (0 if len(ids) == 1 else default))
            self.disconnect_nodes.blockSignals(False)
        node_id = self.disconnect_nodes.currentData()
        peer = self.multi_nodes.get(node_id)
        request = self.release_requests.get(node_id)
        now = time.monotonic()
        if request and request['pending'] and now >= request['deadline']:
            request.update(pending=False, message='断开超时')
            self.multi_release_pending.pop(node_id, None)
        pending = bool(request and request['pending'])
        enabled = self.serial_live and not self.log_source and peer and (peer.online or peer.link_state == 2) and not pending
        self.disconnect_button.setEnabled(bool(enabled))
        self.disconnect_status.setText(request['message'] if request and (
            not tmr_workspace or pending or not peer or not peer.online) else
            ('请选择节点' if peer is None else ('在线' if peer.online else '连接中' if peer.link_state == 2 else '离线')))
        self.tmr_workspace_mode.setVisible(tmr_workspace)
        if tmr_workspace and self.tmr_current_panel.original:
            self.disconnect_button.setEnabled(False)
            self.disconnect_status.setText("原版 · 无节点编号")
            self.disconnect_nodes.setEnabled(False)
        else:
            self.disconnect_nodes.setEnabled(True)
        magnetic_mode = (cat == "磁场" and self.content_stack.currentWidget() is self.mode_panel and
                         self.manual_submodes.get(cat, self.detected_submodes.get(cat)) == 7)
        self.live_export.setVisible(tmr_workspace and self.content_stack.currentWidget() is self.tmr_current_panel
                                    and not self.tmr_current_panel.wireless.preview_only)
        self.tmr_mode_button.setVisible((magnetic_mode or tmr_workspace or cat == "磁场")
                                        and not self.tmr_current_panel.original)
        magnetic_mode = magnetic_mode or tmr_workspace or cat == "磁场"
        self.tmr_mode_button.setEnabled(bool(magnetic_mode))
        for action in self.tmr_mode_button.menu().actions()[:2]:
            action.setEnabled(bool(self.serial_live and not self.log_source and peer and peer.online
                                   and node_id not in self.tmr_mode_pending))
        self.update_single_dac_controls()
        if tmr_workspace:
            self.select_tmr_preview_node()

    def update_single_dac_controls(self):
        if not self.delivery_ready:
            return
        typed = self.content_stack.currentWidget() is self.mode_panel
        mode = self.mode_panel.mode_box.currentData() if typed else None
        visible = self.current_category() == "直流" and (not typed or mode == 4)
        self.single_dac_bar.setVisible(visible)
        node = self.disconnect_nodes.currentData()
        profile = self.profile_by_node.get(node)
        target = ((profile and profile[0] == 4) if typed else self.dac_scan.legacy_single(node))
        online = bool(visible and target and self.dac_scan.live_node(node))
        self.single_scan_button.setEnabled(online)
        ready = online and not self.dac_scan.node_busy(node)
        self.single_set_button.setEnabled(ready)
        self.single_save_button.setEnabled(ready)
        setting = self.dac_scan.settings.get((node, None))
        if not online:
            text = "请选择在线单路节点"
        elif setting and setting.pending:
            text = setting.message
        elif not ready:
            text = "节点忙"
        else:
            text = setting.message if setting else ""
        self.single_dac_status.setText(text)

    def set_single_node_dac(self, save):
        self.update_single_dac_controls()
        if not self.single_set_button.isEnabled():
            return
        node = self.disconnect_nodes.currentData()
        self.dac_scan.refresh_nodes(node)
        if self.dac_scan.nodes.currentData() == node and self.dac_scan.channels.currentData() is None:
            self.dac_scan.dac_value.setValue(self.single_dac_value.value())
            self.dac_scan.set_dac(save)

    def release_selected_node(self):
        self.update_disconnect_controls()
        if not self.disconnect_button.isEnabled():
            return
        self.release_node(self.disconnect_nodes.currentData())

    def release_node(self, node_id):
        self.multi_scan_id = (self.multi_scan_id + 1) & 0xffff or 1
        request = dict(scan=self.multi_scan_id, seq=self.multi_seq, pending=True,
                       message='等待确认', deadline=time.monotonic()+8)
        self.release_requests[node_id] = request
        if not super().send_multi(MULTI_CMD_RELEASE_LINK, node=self.multi_nodes[node_id], scan_id=request['scan']):
            request.update(pending=False, message='未发送')
        self.update_disconnect_controls()
        return request["pending"]

    def select_category_manually(self):
        self.user_selected_category = True

    def open_dac_scan(self):
        if self.current_category() != "直流":
            return
        selected = self.mode_panel.channel_box.currentData()
        self.show_dac_scan(selected[0] if selected else None, selected[2] if selected and selected[1] == 5 else None)

    def show_dac_scan(self, node, channel=None):
        self.dac_scan.refresh_nodes(node)
        if channel is not None:
            self.dac_scan.channels.setCurrentIndex(self.dac_scan.channels.findData(channel))
        self.dac_scan.show()
        self.dac_scan.raise_()
        self.dac_scan.activateWindow()

    def send_scan_command(self, run, command, payload=b""):
        if (not self.dac_scan.live_node(run.node) or self.dac_scan.selected() is not run or
                not run.active or run.start_seq is None):
            return False
        if command == MULTI_CMD_SCAN_START:
            expected = PARAMETERS.size + (run.channel is not None)
            if (run.start_seq != self.multi_seq or len(payload) != expected or
                    (run.channel is not None and (payload[-1] != run.channel or
                     not self.node_capabilities.get(run.node, 0) & 2))):
                return False
        elif command != MULTI_CMD_ABORT or run.stop_seq != self.multi_seq or payload:
            return False
        return super().send_multi(command, payload, node=self.multi_nodes[run.node], scan_id=run.scan_id)

    def send_dac_setting(self, setting):
        selected = (self.dac_scan.nodes.currentData(), self.dac_scan.channels.currentData())
        queued = self.dac_scan.batch_matches(MULTI_CMD_SET_DAC, setting.node, setting.channel,
                                             setting.scan_id, setting.seq) and not setting.save
        if (self.dac_scan.dac_setting_blocker(setting.node) or
                (not queued and (selected != (setting.node, setting.channel) or self.dac_scan.batch_busy(setting.node))) or
                setting.seq != self.multi_seq or
                self.dac_scan.settings.get((setting.node, setting.channel)) is not setting or
                any(r.node == setting.node and r.active for r in self.dac_scan.runs.values())):
            return False
        payload = struct.pack('<H', setting.value)
        if setting.channel is not None:
            payload += bytes([setting.channel])
        return super().send_multi(MULTI_CMD_SET_DAC, payload, 4 if setting.save else 0,
                                  node=self.multi_nodes[setting.node], scan_id=setting.scan_id)

    def reset_session(self):
        # Each window owns its serial worker, so old replies cannot enter the new session.
        new_window = DeliveryWindow(self.capture_history)
        new_window.restoreGeometry(self.saveGeometry())
        old_port = self.port_combo.currentData()
        if old_port:
            index = new_window.port_combo.findData(old_port)
            if index >= 0:
                new_window.port_combo.setCurrentIndex(index)
        QtWidgets.QApplication.instance().delivery_window = new_window
        new_window.show()
        self.close()
        new_window.raise_()
        new_window.activateWindow()

    def compatibility_view(self, mode):
        self.mag_mode.setChecked(True)
        self.submode_box.setCurrentIndex(self.submode_box.findData(mode))

    def refresh_ports(self):
        previous = self.port_combo.currentData()
        super().refresh_ports()
        if previous is None or self.port_combo.findData(previous) < 0:
            candidates = [i for i in range(self.port_combo.count())
                          if "USB" in self.port_combo.itemText(i).upper()
                          or "STLINK" in self.port_combo.itemText(i).upper()]
            if candidates:
                self.port_combo.setCurrentIndex(candidates[0])

    def choose_receiver(self):
        self.baud_combo.setCurrentText(str(self.receiver_type.currentData()))
        original = self.receiver_type.currentIndex() != 0
        panel = self.tmr_current_panel
        panel.original = original
        self.parser.clear()
        self.magnetic_panel.reset()
        panel.reset_range()
        for control in (self.ac_mode, self.dc_mode, self.tmr_workspace_mode, panel.periodic,
                        panel.serial_commands, panel.gain):
            control.setEnabled(not original)
        if original:
            self.tmr_workspace_mode_chosen = True
            self.tmr_workspace_mode.setCurrentIndex(0)
            self.manual_submodes.pop("磁场", None)
            self.mag_mode.setChecked(True)
        self.update_page()

    def current_category(self):
        if self.current_mode.isChecked():
            return "电流"
        if self.mag_mode.isChecked():
            return "磁场"
        return "直流" if self.dc_mode.isChecked() else "交流"

    def update_page(self):
        cat = self.current_category()
        manual = self.manual_submodes.get(cat)
        detected = self.detected_submodes.get(cat)
        current_page = cat == "电流"
        unified = current_page or (cat == "磁场" and manual is None and detected != 6)
        self.submode_label.setVisible(not unified)
        self.submode_box.setVisible(not unified)
        legacy_name = "连续波形（兼容）" if cat == "磁场" else "旧单路一对多（兼容）"
        if cat != self.selector_category:
            self.selector_category = cat
            with QtCore.QSignalBlocker(self.submode_box):
                self.submode_box.clear()
                if current_page:
                    self.submode_box.addItem("电流", TMR_CURRENT_VIEW)
                else:
                    self.submode_box.addItem("自动识别", None)
                    for mode, category in MODE_CATEGORY.items():
                        if category == cat:
                            self.submode_box.addItem(SUBMODE_NAMES[mode], mode)
                    self.submode_box.addItem(legacy_name, LEGACY_VIEW)
                    self.submode_box.setCurrentIndex(self.submode_box.findData(manual) if manual else 0)
        auto_name = legacy_name if detected == LEGACY_VIEW else SUBMODE_NAMES.get(detected)
        auto_text = f"自动识别 · {auto_name}" if auto_name else "自动识别"
        if not current_page and self.submode_box.itemText(0) != auto_text:
            self.submode_box.setItemText(0, auto_text)
        view = TMR_CURRENT_VIEW if unified else manual or detected
        # The old single-node format has its own plot, sample timing and DAC controls.
        if (manual in (4, 6) and cat in self.legacy_categories
                and not any(p[0] == manual for p in self.profile_by_node.values())):
            view = LEGACY_VIEW
        typed_mode = view if isinstance(view, int) else None
        if not current_page:
            self.mode_panel.set_category(cat, typed_mode)
        if typed_mode is not None:
            self.content_stack.setCurrentWidget(self.mode_panel)
        elif view == TMR_CURRENT_VIEW:
            if not self.tmr_workspace_mode_chosen:
                magnetic_mode = self.detected_submodes.get("磁场")
                self.tmr_workspace_mode.setCurrentIndex(self.tmr_workspace_mode.findData(7 if magnetic_mode == 7 else 6))
            field = cat == "磁场"
            self.tmr_multi_view.set_default(field)
            self.tmr_current_panel.set_field(field)
            panel = self.tmr_multi_view if self.tmr_workspace_mode.currentData() == 7 else self.tmr_current_panel
            if panel is self.tmr_current_panel:
                selected = self.disconnect_nodes.currentData()
                if selected in self.tmr_multi_view.links:
                    self.tmr_multi_view.set_field(selected, field)
            self.content_stack.setCurrentWidget(panel)
        elif cat == "磁场":
            self.content_stack.setCurrentWidget(self.magnetic_panel)
        else:
            self.content_stack.setCurrentIndex(1)
        self.update_data_note()
        self.sync_tmr_clock()
        if self.delivery_ready:
            self.update_tmr_wireless()
        self.update_multi_relay_controls()
        self.update_disconnect_controls()
        self.refresh_time_labels()

    def update_data_note(self):
        if not self.delivery_ready:
            return
        cat = self.current_category()
        if self.in_tmr_workspace():
            # The TMR panel owns its own live/record/trigger format hints.
            text = ""
        elif self.content_stack.currentWidget() is self.mode_panel:
            text = DATA_NOTES.get(self.mode_panel.mode_box.currentData(), "")
        elif cat == "直流" and self.multi_plot_tabs.currentIndex() == 1:
            text = "横轴为 DAC 码，纵轴为锁相有效值，16 位值直接使用，32 位值除以 100。"
        elif self.manual_submodes.get(cat) or self.detected_submodes.get(cat):
            text = LEGACY_NOTES[cat]
        else:
            text = ""
        if text != self.data_note.text():
            self.data_note.setText(text)
            self.data_note.setVisible(bool(text))

    def open_tmr_wave(self, path):
        self.tmr_current_panel.load_record(path)
        self.tmr_workspace_mode_chosen = True
        self.tmr_workspace_mode.setCurrentIndex(0)
        self.current_mode.setChecked(True)
        self.update_page()
        self.submode_box.setCurrentIndex(self.submode_box.findData(TMR_CURRENT_VIEW))
        if not self.serial_live:
            self.source_label.setText("电流存档波形回放")

    def change_submode(self, _index):
        cat = self.current_category()
        mode = self.submode_box.currentData()
        if mode != TMR_CURRENT_VIEW:
            self.tmr_switch_deadline = 0.0
        if mode is None:
            self.manual_submodes.pop(cat, None)
        else:
            self.manual_submodes[cat] = mode
        self.update_page()

    def receive_category(self, category):
        if (not self.current_mode.isChecked() and not self.user_selected_category
                and self.current_category() not in self.manual_submodes
                and self.current_category() != category):
            {"直流": self.dc_mode, "交流": self.ac_mode, "磁场": self.mag_mode}[category].setChecked(True)
        self.update_page()

    def select_profile(self, kind, measurement=False):
        if (kind == MAGNETIC and self.profile_type == self.display_profile == MAGNETIC
                and self.detected_submodes.get("磁场") == LEGACY_VIEW and not self.magnetic_panel.session_pending):
            return  # The 100 Hz waveform updates samples; its controls are already laid out.
        if kind not in (ELECTRIC, MAGNETIC):
            raise ValueError("未知传感器类型")
        if self.profile_type is not None and self.profile_type != kind:
            raise ValueError("当前链路的传感器类型不一致")
        if self.profile_type is None and (self.display_profile not in (None,kind) or
                (kind == MAGNETIC and self.magnetic_panel.session_pending)):
            if self.announced_categories:
                self.magnetic_panel.reset()
            else:
                self.clear_multi_data(reset_nodes=True)
        self.profile_type = self.display_profile = kind
        # Legacy electric telemetry carries both ADC and lock-in without AC/DC identity.
        category = "磁场" if kind == MAGNETIC else ("直流" if self.dc_mode.isChecked() else "交流")
        categories = ("磁场",) if kind == MAGNETIC else ("直流", "交流")
        if measurement:
            self.legacy_categories.update(categories)
            for cat in categories:
                previous = self.detected_submodes.get(cat)
                if not any(p[0] == previous for p in self.profile_by_node.values()):
                    self.detected_submodes[cat] = LEGACY_VIEW
        self.receive_category(category)

    def remember_mode(self, node, mode, channels, rate):
        old = self.profile_by_node.get(node)
        if old and (old[:2] != (mode, channels) or (rate and old[2] and old[2] != rate)):
            raise ValueError("节点模式或采样率与已声明参数不符")
        self.profile_by_node[node] = (mode, channels, rate or (old[2] if old else 0))
        self.profile_type = MAGNETIC if mode in (6, 7) else ELECTRIC
        if self.profile_type == MAGNETIC:
            self.tmr_known_nodes.add(node)
        if old is None and self.manual_submodes.get(self.current_category()) == mode:
            self.update_page()

    def display_mode(self, mode):
        category = MODE_CATEGORY[mode]
        self.announced_categories.add(category)
        previous = self.detected_submodes.get(category)
        if previous != mode and not any(p[0] == previous for p in self.profile_by_node.values()):
            self.detected_submodes[category] = mode
            self.receive_category(category)

    def accept_measurement(self, m):
        self.remember_mode(m.node, m.mode, m.channels, m.rate)
        node = self.ensure_multi_node(m.node)
        if node is None:
            raise ValueError("节点数超过显示上限")
        received = self.input_timestamp if self.input_timestamp is not None else time.time()
        if self.mode_panel.append(m, received):
            if m.mode == 7:
                self.tmr_multi_view.lockin[m.node] = float(m.values[-1]) / 100.0
            node.sample_time = m.stamp if m.legacy_adc is None else None
            node.online, node.link_state, node.last_seen = True, 1, received
            node.frames += 1
            self.total_samples += len(m.values)
        self.display_mode(m.mode)

    def refresh_pc_time(self):
        tmr_needs_pc = self.auto_pc_time and not (
            self.relay_time_source == "GNSS" and self.current_relay_clock())
        if (self.time_button.isChecked() or tmr_needs_pc) and self.serial_live and not self.log_source:
            self.send_pc_time(True)

    def sync_tmr_clock(self):
        is_tmr = self.in_tmr_workspace()
        if self.tmr_current_panel.original:
            self.time_button.hide()
            self.pc_time_status.hide()
            self.tmr_time_status.hide()
            return
        self.time_button.setVisible(not is_tmr)
        self.pc_time_status.setVisible(not is_tmr)
        self.tmr_time_status.setVisible(is_tmr)
        if not self.serial_live or self.log_source or not self.connect_button.isChecked():
            return
        if self.auto_pc_time and not is_tmr:
            self.stop_automatic_time()
        elif is_tmr and not (self.auto_pc_time or self.time_button.isChecked()):
            self.auto_pc_time = True
            self.pc_time_id = time.time_ns() & 0x7fffffff
            self.pc_time_error = ""
            self.pc_time_requests.clear()
            self.pc_time_timer.start(1000)

    def send_pc_time(self, enabled):
        seq = self.multi_seq
        self.multi_seq = (seq + 1) & 0xffff
        now = time.monotonic()
        self.pc_time_requests = {key: when for key, when in self.pc_time_requests.items() if now - when < 5}
        self.pc_time_requests[seq] = now
        self.pc_time_write.emit(seq, self.pc_time_id, enabled)

    def toggle_pc_time(self, enabled):
        if enabled:
            self.pc_time_id = time.time_ns() & 0x7fffffff
            self.pc_time_feedback_at = time.monotonic()
            self.pc_time_requests.clear()
            self.time_button.setText("停止授时")
            self.pc_time_status.setText("等待接收器确认")
            self.refresh_pc_time()
            self.pc_time_timer.start(1000)
        else:
            self.pc_time_timer.stop()
            self.time_button.setText("授时")
            self.pc_time_status.clear()
            self.pc_time_requests.clear()
            if self.serial_live and not self.log_source:
                self.send_pc_time(False)

    def stop_automatic_time(self):
        if not self.auto_pc_time:
            return
        self.auto_pc_time = False
        self.pc_time_timer.stop()
        if self.serial_live and not self.log_source and self.pc_time_requests:
            self.send_pc_time(False)
        self.pc_time_requests.clear()

    def request_preview_range(self, node, first, count):
        if node != self.preview_replay_node or not self.serial_live or self.log_source or not 1 <= count <= 2048:
            return
        now = time.monotonic()
        self.preview_requests = {seq: item for seq, item in self.preview_requests.items() if now < item[3]}
        if len(self.preview_requests) >= 4:
            return
        seq = self.multi_seq
        self.multi_seq = (seq + 1) & 0xffff
        self.preview_requests[seq] = (node, first, count, now + 1)
        self.request_write.emit(multi_encode(0x1a, node, 0, 0x4d52, seq,
                                             struct.pack("<IH", first & 0xffffffff, count)))

    def write_tmr_wireless(self, node, ident, payload, seq=1):
        self.request_write.emit(multi_encode(TMR_WIRELESS_COMMAND, node, scan_id=ident, seq=0x544D if payload == b"\x01" else seq, payload=payload))

    def tmr_mode_note(self, node, message):
        self.statusBar().showMessage(message, 8000)
        identity = f"0x{node:04X}" if node is not None else "磁场"
        self.log_event("信息", "link", message, identity)
        self.tmr_current_panel.serial_commands.note(message)
        if self.content_stack.currentWidget() is self.tmr_multi_view:
            self.tmr_multi_view.status.setText(message)

    def send_tmr_mode(self, mode, node=None):
        if node is None:
            node = self.disconnect_nodes.currentData()
        peer = self.multi_nodes.get(node)
        if (self.current_category() not in ("磁场", "电流") or not self.serial_live or self.log_source or
                peer is None or not peer.online):
            self.tmr_mode_note(node, "请先选择已在线的磁场采集板。")
            return False
        if node in self.tmr_mode_pending:
            self.tmr_mode_note(node, f"0x{node:04X} 正在等待模式切换回执。")
            return False
        link = self.tmr_multi_view.links.get(node, self.tmr_current_panel.legacy_wireless)
        ident = link.next_id()
        self.tmr_mode_pending[node] = ident, mode
        self.write_tmr_wireless(node, ident, bytes([TMR_WIRELESS_SET_MODE, mode]))
        self.tmr_mode_note(node, f"已向 0x{node:04X} 发送 SET BLE {mode:02d}，等待采集板确认。")
        self.update_disconnect_controls()
        QtCore.QTimer.singleShot(750, lambda: self.wait_tmr_mode(node, ident, mode, retry=True))
        return True

    def wait_tmr_mode(self, node, ident, mode, retry=False):
        if self.tmr_mode_pending.get(node) != (ident, mode):
            return
        peer = self.multi_nodes.get(node)
        if retry and self.serial_live and peer and peer.online:
            self.write_tmr_wireless(node, ident, bytes([TMR_WIRELESS_SET_MODE, mode]))
            QtCore.QTimer.singleShot(2000, lambda: self.wait_tmr_mode(node, ident, mode))
            return
        self.tmr_mode_pending.pop(node)
        self.tmr_mode_note(node, f"未收到 0x{node:04X} 的模式回执，请检查节点重连后的模式。")
        self.update_disconnect_controls()

    def accept_tmr_mode_reply(self, frame):
        request = self.tmr_mode_pending.get(frame.node_id)
        if request is None or request[0] != frame.scan_id:
            return False
        _, mode = request
        if frame.kind == MULTI_EVT_NACK:
            message = f"接收器拒绝向 0x{frame.node_id:04X} 转发切换指令，请检查接收器固件与连接状态。"
        elif (frame.kind == TMR_WIRELESS_REPLY and not frame.flags and not frame.seq and
              len(frame.payload) == 4 and frame.payload[0] == TMR_WIRELESS_SET_MODE):
            _, result, actual = struct.unpack("<BBH", frame.payload)
            if result or actual != mode:
                message = f"0x{frame.node_id:04X} 拒绝切换到模式 {mode:02d}，回报 {actual:02d}。"
            else:
                message = f"0x{frame.node_id:04X} 已受理模式 {mode:02d}，切换时会短暂断开。"
        else:
            return False
        self.tmr_mode_pending.pop(frame.node_id)
        self.tmr_mode_note(frame.node_id, message)
        self.update_disconnect_controls()
        return True

    def add_tmr_batch_record(self, view, record):
        self.tmr_batch_records.append(record)
        try:
            self.apply_tmr_evictions(self.capture_history.add(view, record))
        except (OSError, TypeError, ValueError) as exc:
            self.statusBar().showMessage(f"采集历史写入失败，请批量导出当前记录。{exc}", 15000)
        self.update_tmr_record_buttons()

    def tmr_history_settings(self):
        from capture_history import history_settings
        removed = history_settings(self, self.capture_history)
        if removed is not None:
            self.apply_tmr_evictions(removed)
            self.update_tmr_record_buttons()

    def apply_tmr_evictions(self, removed):
        if self.capture_history.cleanup_error:
            self.statusBar().showMessage("历史轮换未完成 · " + self.capture_history.cleanup_error, 15000)
        if not removed:
            return
        gone = {id(r) for _,r in removed}
        self.tmr_batch_records[:] = [r for r in self.tmr_batch_records if id(r) not in gone]
        single, multi = self.tmr_current_panel, self.tmr_multi_view
        for records, table in ((single.record_windows, single.records), (multi.history, multi.table)):
            blocked = table.blockSignals(True)
            try:
                for i in range(len(records)-1,-1,-1):
                    if id(records[i]) in gone:
                        records.pop(i)
                        table.removeRow(i)
            finally:
                table.blockSignals(blocked)
        if id(single.record) in gone:
            single.show_live()
        single.show_record_details()
        single.update_export_button()
        multi.export.setEnabled(bool(multi.history))
        multi.show_spectrum()

    def update_tmr_record_buttons(self):
        has_history = bool(self.tmr_batch_records or self.capture_history.skipped)
        for panel in (self.tmr_current_panel, self.tmr_multi_view):
            panel.batch_export.records_added()
            panel.clear_capture.setEnabled(has_history)

    def clear_tmr_records(self):
        answer = QtWidgets.QMessageBox.question(
            self, "清空采集记录",
            "确定清空磁场和电流的一对一及一对多采集历史？\n"
            "清空时会停止周期记录。已导出的 ZIP 和 CSV 文件仍可使用。",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
        if answer != QtWidgets.QMessageBox.Yes:
            return
        try:
            files_left = self.capture_history.clear()
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "清空失败", f"无法更新采集历史：{exc}")
            return
        count = len(self.tmr_batch_records)
        self.tmr_batch_records.clear()
        self.tmr_current_panel.clear_records()
        self.tmr_multi_view.clear_records()
        self.update_tmr_record_buttons()
        message = f"已清空 {count} 组传感器采集记录"
        if files_left:
            message += f"，有 {files_left} 个历史文件暂无法删除"
        self.statusBar().showMessage(message, 10000)

    def update_tmr_wireless(self):
        if self.serial_live and self.in_tmr_workspace() and not self.tmr_current_panel.original:
            if not self.tmr_wireless_timer.isActive():
                self.tmr_wireless_timer.start()
        else:
            if self.current_category() not in ("电流", "磁场") or not self.serial_live:
                self.tmr_switch_deadline = 0.0
            self.tmr_wireless_timer.stop()
            self.bind_tmr_wireless(None)
            self.tmr_multi_view.stop(release=self.serial_live)

    def in_tmr_workspace(self):
        return self.content_stack.currentWidget() in (self.tmr_current_panel, self.tmr_multi_view)

    def request_tmr_workspace(self, _index):
        self.tmr_workspace_mode_chosen = True
        raw, mode7 = self.online_tmr_nodes()
        if self.tmr_workspace_mode.currentData() == 6:
            self.tmr_switch_deadline = 0.
            if mode7:
                self.statusBar().showMessage("单节点查看 07，连续波形由所选采集板直接推送。", 8000)
        elif self.serial_live and (raw or not mode7):
            self.start_tmr_multinode()
        self.update_page()

    def start_tmr_multinode(self):
        self.tmr_switch_deadline = time.monotonic() + 55.0
        self.tmr_switch_attempts = {}
        self.tmr_multi_view.status.setText("正在识别采集板，准备进入 07 模式")

    def request_tmr_node(self, _index):
        if not self.serial_live or not self.in_tmr_workspace() or self.tmr_switch_deadline:
            return
        raw, mode7 = self.online_tmr_nodes()
        if raw is not None and self.disconnect_nodes.currentData() != raw and not mode7:
            self.start_tmr_multinode()

    def online_tmr_nodes(self):
        mode7 = [node for node, peer in self.multi_nodes.items() if peer.online and
                 self.profile_by_node.get(node, (None,))[0] == 7]
        raw = self.tmr_wireless_node if self.magnetic_panel.session_pending else (
            self.magnetic_panel.node_id or self.tmr_wireless_node)
        if raw not in self.multi_nodes or not self.multi_nodes[raw].online or raw in mode7:
            raw = None
        return raw, sorted(mode7)

    def advance_tmr_workspace(self, now, raw, mode7):
        if not self.tmr_switch_deadline:
            return
        if now >= self.tmr_switch_deadline:
            self.tmr_switch_deadline = 0.0
            if len(mode7) < 2:
                self.tmr_mode_note(None, f"已接入 {len(mode7)} 块板。若其他板仍为 06，可直连发送 SET BLE 07。")
            return
        if raw is not None and raw not in self.tmr_mode_pending:
            attempts, retry_at = self.tmr_switch_attempts.get(raw, (0, 0))
            if attempts < 3 and now >= retry_at and self.send_tmr_mode(7, raw):
                self.tmr_switch_attempts[raw] = (attempts+1, now+5.)
        if len(mode7) >= 2:
            self.tmr_switch_deadline = 0.0
            self.tmr_multi_view.status.setText("双节点波形更新中" if len(self.tmr_multi_view.latest) == 2
                                               else "两块采集板在线 · 等待两组完整波形")
            self.update_disconnect_controls()
        elif mode7:
            # A release command makes the receiver ignore this address for 30 s.
            # Leave 07 nodes online. New firmware yields while entering 07.
            if self.tmr_multi_view.status.full_text.startswith(("正在识别", "已向", "0x", "正在接入")):
                self.tmr_multi_view.status.setText("在线 1 块 · 等待其他 07 节点")

    def bind_tmr_wireless(self, node, release=True):
        panel = self.tmr_current_panel
        link = panel.legacy_wireless
        previous = link.supported
        link.bind(node, release=self.serial_live and release)
        if panel.wireless is link and previous and not link.supported:
            panel.wireless_changed(False)

    def select_tmr_preview_node(self):
        panel = self.tmr_current_panel
        if self.content_stack.currentWidget() is not panel:
            return
        selected = self.disconnect_nodes.currentData()
        peer = self.multi_nodes.get(selected)
        online = bool(panel.live_connected and peer and peer.online)
        link = self.tmr_multi_view.links.get(selected) if online else None
        if link and link.field != panel.field:
            self.tmr_multi_view.set_field(selected, panel.field)
        panel.select_preview_node(selected, online, link)

    def poll_tmr_wireless(self):
        panel = self.tmr_current_panel
        if (self.log_source or not self.serial_live or not self.in_tmr_workspace()
                or panel.serial_commands.connected or panel.serial_commands.opening):
            return
        now = time.monotonic()
        raw, mode7 = self.online_tmr_nodes()
        selected = self.disconnect_nodes.currentData()
        self.advance_tmr_workspace(now, raw, mode7)
        self.tmr_multi_view.update_nodes(mode7, preferred=selected)
        self.select_tmr_preview_node()
        single = self.content_stack.currentWidget() is panel
        view = self.tmr_multi_view
        view.single_record_node = None
        if single and panel.record is None:
            panel.wireless.change_strategy(panel.acquisition.mode.currentData())
        elif not single:
            for link in view.links.values():
                link.change_strategy(view.acquisition.mode.currentData())
        if single and panel.wireless.preview_only and panel.record is None:
            if panel.periodic.isChecked() and now >= panel.next_periodic_capture:
                panel.single_raw_pending = True
            if panel.single_raw_pending:
                view.single_record_node = selected
        switching = set(self.tmr_mode_pending)
        if single:
            switching.update(n for n, link in view.links.items() if n != selected and not link.pending)
        previous = panel.wireless.pending
        view.tick(now, switching)
        if view.single_record_node and panel.wireless.pending is None and (
                panel.wireless.raw_supported is False or panel.wireless.supported is False or
                (previous and previous.payload[0] == TMR_WIRELESS_RAW_CAPTURE)):
            panel.single_raw_pending = False
            panel.next_periodic_capture = now + 1
            panel.serial_commands.note(panel.wireless.message)
        showing_legacy = (self.content_stack.currentWidget() is panel and panel.record is None
                          and raw == selected and raw is not None)
        self.bind_tmr_wireless(raw if showing_legacy else None)
        if showing_legacy and raw not in self.tmr_mode_pending:
            link = panel.legacy_wireless
            link.change_strategy(panel.acquisition.mode.currentData())
            pending = link.pending
            if link.streaming:
                link.want_raw = panel.single_raw_pending or (
                    panel.periodic.isChecked() and now >= panel.next_periodic_capture)
            link.tick(now)
            if pending and pending.manual_status and link.pending is None:
                panel.serial_commands.note(link.message)
            if pending and pending.payload[0] == TMR_WIRELESS_RAW_CAPTURE and link.pending is None:
                panel.finish_raw_capture(pending, completed=False)
            if panel.continuous_preview and not link.grouped:
                panel.poll_periodic_capture(now)

    def refresh_tmr_after_direct(self):
        panel = self.tmr_current_panel
        for link in (panel.legacy_wireless, *self.tmr_multi_view.links.values()):
            link.reset()
        self.tmr_multi_view.latest.clear()
        panel.wireless_changed(False)

    def restore_preview_frame(self, frame, block):
        request = self.preview_requests.get(frame.scan_id)
        if not request:
            return
        node, first, count, until = request
        offset = (block.first - first) & 0xffffffff
        if (frame.node_id == node and time.monotonic() < until and offset + len(block.samples) <= count and
                self.magnetic_panel.restore(node, first + offset, block)):
            self.total_samples += len(block.samples)

    def handle_profile_frame(self, frame):
        if getattr(self, "_tmr_only_batch", False):
            # Control, clock and link messages must update controls immediately.
            self._tmr_only_batch = (frame.kind == TMR_WIRELESS_WAVE and
                                    len(frame.payload) == 200 and frame.payload[27] == 0xd4)
        try:
            if self.air_status.observe(frame):
                return True
            if frame.kind in (TMR_WIRELESS_REPLY, TMR_WIRELESS_WAVE, TMR_WIRELESS_RAW_WAVE) or (
                    frame.kind == MULTI_EVT_NACK and frame.payload[:1] == bytes([TMR_WIRELESS_COMMAND])):
                if self.accept_tmr_mode_reply(frame):
                    return True
                panel = self.tmr_current_panel
                shared = self.tmr_multi_view.links.get(frame.node_id)
                link = shared or panel.legacy_wireless
                previous = link.supported
                pending = link.pending
                now = time.monotonic()
                if frame.kind == TMR_WIRELESS_WAVE and link.streaming:
                    sample = link.accept_stream(frame, now)
                    if sample is not None:
                        node = self.ensure_multi_node(frame.node_id)
                        node.sample_time, node.online, node.link_state = sample.stamp, True, 1
                        node.last_seen = time.time()
                        node.frames += 1
                        self.total_samples += len(sample.codes)
                        if self.content_stack.currentWidget() is panel and panel.wireless is link:
                            panel.on_wireless_snapshot()
                        # The 20 ms workspace timer paints the latest history once
                        # after a burst. Never paint in the middle of parsing it.
                    return True
                stamp = (self.tmr_multi_view.accept(frame, now) if shared else link.accept(frame, now))
                if self.content_stack.currentWidget() is panel and panel.wireless is link:
                    if pending and link.pending is None:
                        if pending.payload[0] == TMR_WIRELESS_RAW_CAPTURE and link.grouped:
                            if stamp is not None and not shared and not link.streaming:
                                link.history.append(link.latest, link.node, panel.field)
                            periodic = panel.periodic.isChecked() and now >= panel.next_periodic_capture
                            if pending.trigger_step or panel.single_raw_pending or periodic:
                                pending.manual_record = panel.single_raw_pending and not panel.periodic.isChecked()
                                panel.single_raw_pending = False
                                panel.next_periodic_capture = now + 1
                                panel.finish_raw_capture(pending, completed=stamp is not None)
                        elif shared and pending.payload[0] == TMR_WIRELESS_RAW_CAPTURE and panel.single_raw_pending:
                            pending.manual_record = not panel.periodic.isChecked()
                            panel.single_raw_pending = False
                            panel.next_periodic_capture = now + 1
                            panel.finish_raw_capture(pending, completed=stamp is not None)
                        elif panel.continuous_preview and pending.payload[0] == TMR_WIRELESS_RAW_CAPTURE:
                            panel.finish_raw_capture(pending, completed=stamp is not None)
                        elif pending.payload[0] == TMR_WIRELESS_POT:
                            panel.finish_wireless_control(link.pot_message)
                        elif pending.manual_gain:
                            panel.finish_wireless_control(link.message)
                        elif pending.manual_status:
                            panel.serial_commands.note(link.message)
                    if not previous and link.supported:
                        panel.wireless_changed(True)
                    if stamp is not None:
                        panel.on_wireless_snapshot()
                if stamp is not None:
                    node = self.ensure_multi_node(frame.node_id)
                    node.sample_time, node.online, node.link_state = stamp, True, 1
                    node.last_seen = time.time()
                    node.frames += 1
                    self.total_samples += len(link.latest.codes)
                return True
            if frame.kind == 0xa0 and frame.payload.startswith(b"TMR range "):
                if frame.node_id in (0, 65535):
                    raise ValueError("TMR 档位回报节点错误")
                self.tmr_current_panel.accept_range(frame.node_id, frame.payload)
                return True
            if frame.kind == 0xa0 and frame.payload.startswith(b"MAG packed=1"):
                m = re.fullmatch(rb"MAG packed=1 dma_full=(\d+) dma_boundary=(\d+) ble_busy=(\d+) q=(\d+)", frame.payload)
                if m and self.magnetic_panel.node_id in (None, frame.node_id):
                    full, boundary, busy, queue = map(int, m.groups())
                    self.tmr_current_panel.diagnostics = (f"DMA 满 {full} · 边界 {boundary} · BLE 忙 {busy} · 排队 {queue}")
            if frame.kind == 0xa0 and frame.payload.startswith(b"MAG relay input_missing=") and self.serial_live:
                self.preview_replay_node = frame.node_id
                losses = re.fullmatch(rb"MAG relay input_missing=(\d+) usb_queue_drop=(\d+) air_queue_drop=(\d+)",
                                      frame.payload)
                if losses and self.magnetic_panel.node_id in (None, frame.node_id):
                    self.tmr_current_panel.relay_losses = tuple(map(int, losses.groups()[:2]))
            if (frame.kind in (MULTI_EVT_ACK, MULTI_EVT_NACK) and frame.payload[:1] == bytes([0x1a])
                    and frame.scan_id == 0x4d52):
                request = self.preview_requests.get(frame.seq)
                if request and request[0] == frame.node_id:
                    self.preview_requests.pop(frame.seq)
                return True
            if frame.node_id == 0 and frame.kind == 0x95 and len(frame.payload) == 25:
                stamp = SampleTime(*struct.unpack("<QIIIIB", frame.payload))
                if stamp.state in (0, 1, 2) and bool(stamp.utc_ms) == bool(stamp.state):
                    self.relay_clock_status = stamp
                    self.relay_time_source = ("电脑" if frame.flags & 0x40 else "GNSS") if stamp.valid else ""
                    self.relay_report_at = time.monotonic()
                    if (self.time_button.isChecked() and frame.scan_id == 0x5043 and
                            frame.seq in self.pc_time_requests and stamp.sync_id == self.pc_time_id and
                            self.relay_time_source == "电脑"):
                        self.pc_time_feedback_at = self.relay_report_at
                        self.pc_time_status.setText("电脑授时中")
                    if self.auto_pc_time and stamp.valid:
                        self.pc_time_error = ""
                        if self.pc_time_timer.interval() != 1000:
                            self.pc_time_timer.setInterval(1000)
                return True
            if (frame.node_id == 0 and frame.kind in (MULTI_EVT_ACK, MULTI_EVT_NACK) and
                    frame.scan_id == 0x5043 and frame.seq in self.pc_time_requests and
                    len(frame.payload) == 2 and frame.payload[0] == 0x18):
                if frame.kind == MULTI_EVT_NACK and self.time_button.isChecked():
                    self.time_button.setChecked(False)
                    self.pc_time_timer.stop()
                    self.pc_time_requests.clear()
                    self.time_button.setText("授时")
                    self.pc_time_status.setText("授时失败 · " + MULTI_STATUS_NAMES.get(frame.payload[1], "未知错误"))
                elif frame.kind == MULTI_EVT_NACK and self.auto_pc_time:
                    self.pc_time_error = MULTI_STATUS_NAMES.get(frame.payload[1], "未知错误")
                    self.pc_time_timer.setInterval(5000)
                return True
            if frame.kind in (MULTI_EVT_ACK, MULTI_EVT_NACK) and frame.payload[:1] == b'\x16':
                request = self.release_requests.get(frame.node_id)
                if request and request['pending'] and len(frame.payload)==2 and (frame.scan_id,frame.seq)==(request['scan'],request['seq']):
                    if frame.kind == MULTI_EVT_ACK and frame.payload[1] == 0:
                        request.update(message='已确认，等待断开', deadline=time.monotonic()+8)
                    else:
                        request.update(pending=False, message='断开失败 · '+MULTI_STATUS_NAMES.get(frame.payload[1],'未知错误'))
                        self.multi_release_pending.pop(frame.node_id,None)
                self.update_disconnect_controls()
                return True
            if frame.kind in (MULTI_EVT_ACK, MULTI_EVT_NACK) and frame.payload[:1] in (b"\x10", b"\x11", b"\x12"):
                if self.dac_scan.handle_reply(frame):
                    return True
            known = self.profile_by_node.get(frame.node_id)
            legacy_scan = (not known and (frame.node_id, frame.scan_id) in self.dac_scan.runs
                           and self.dac_scan.legacy_single(frame.node_id))
            if ((known and known[0] in (3,4)) or legacy_scan) and frame.kind in (0x90,0x91,0x92):
                p = frame.payload
                rows, times = None, {}
                flags = frame.flags & ~2
                if frame.kind == 0x91:
                    valid_flags = (1, 9, 0x11, 0x19) if legacy_scan else (0x19,)
                    if flags not in valid_flags or not p or not p[0] or (not legacy_scan and p[0] > 7):
                        raise ValueError('单路扫描点格式错误')
                    rows = []
                    for (index, dac, value), stamp in decode_measurement_records(frame, scan=True):
                        if stamp and (stamp.state > 2 or (stamp.state == 0) != (stamp.utc_ms == 0)):
                            raise ValueError('单路扫描时间无效')
                        rows.append((index, dac, value if flags & 8 else 100 * value))
                        if stamp:
                            times[index] = stamp
                elif flags != 1 or len(p)!=(11 if frame.kind==0x90 else 5):
                    raise ValueError('单路扫描状态格式错误')
                self.dac_scan.handle_event(frame,rows,channels=1,times=times)
                if legacy_scan:
                    return False  # Also retain the compatibility page's scan plot and CSV.
                self.display_mode(known[0])
                return True
            rows = four_channel_legacy(frame)
            if frame.kind in (MULTI_EVT_SCAN_BEGIN, MULTI_EVT_SCAN_END):
                known = self.profile_by_node.get(frame.node_id)
                four_flags = frame.flags in (0x41, 0x43) or (known and known[:2] == (5, 4)
                                                             and frame.flags in (0x11, 0x13))
                if four_flags:
                    if known and known[:2] != (5, 4):
                        raise ValueError("四路扫描和节点模式不符")
                    self.dac_scan.handle_event(frame)
                    self.remember_mode(frame.node_id, 5, 4, 0)
                    self.ensure_multi_node(frame.node_id)
                    self.display_mode(5)
                    return True
            if rows is not None:
                if frame.node_id in (0, 65535):
                    raise ValueError("四路采集节点编号无效")
                if frame.kind == 0x93:
                    for m in legacy_lockin_blocks(frame.node_id, rows):
                        self.accept_measurement(m)
                else:
                    self.remember_mode(frame.node_id, 5, 4, 0)
                    self.dac_scan.handle_event(frame, rows)
                    self.ensure_multi_node(frame.node_id)
                    self.display_mode(5)
                return True
            new_info = frame.kind == DEVICE_INFO and frame.payload[:1] == bytes([2])
            typed_link = frame.kind == 0xA1 and len(frame.payload) == 16 and frame.payload[0] in (1, 2)
            if new_info or typed_link or frame.kind in (RAW, LOCKIN, LOCKIN_GROUP):
                if frame.node_id in (0, 65535):
                    raise ValueError("测量节点编号无效")
                if new_info:
                    self.remember_mode(frame.node_id, *decode_info(frame.payload))
                    self.node_capabilities[frame.node_id] = frame.payload[10] if len(frame.payload) == 11 else 0
                    self.ensure_multi_node(frame.node_id)
                    self.display_mode(self.profile_by_node[frame.node_id][0])
                    return True
                if typed_link:
                    mode, channels = frame.payload[14:]
                    if mode:
                        validate_mode(mode, channels)
                        if frame.payload[13] != (2 if mode in (6, 7) else 1):
                            raise ValueError("链路类型与模式不符")
                        self.remember_mode(frame.node_id, mode, channels, 0)
                        self.display_mode(mode)
                    return False
                for m in decode_measurements(frame):
                    self.accept_measurement(m)
                return True
            if frame.kind == 0xA1 and frame.payload[:1] == bytes([0]):
                if frame.node_id == self.tmr_wireless_node:
                    self.tmr_wireless_node = None
                if frame.node_id == self.tmr_current_panel.legacy_wireless.node:
                    self.bind_tmr_wireless(None, release=False)
                if frame.node_id == self.preview_replay_node:
                    self.preview_replay_node = None
                    self.preview_requests.clear()
                request = self.release_requests.get(frame.node_id)
                if request:
                    request.update(pending=False, message='已断开')
                self.node_capabilities.pop(frame.node_id, None)
                self.profile_by_node.pop(frame.node_id, None)
                self.mode_panel.end_session(frame.node_id)
                self.dac_scan.disconnect_node(frame.node_id)
            if frame.kind==DEVICE_INFO:
                p=frame.payload
                if len(p)!=8 or p[0]!=1 or p[2]!=2 or frame.node_id in (0,65535):
                    raise ValueError("设备信息格式错误")
                if p[1]==MAGNETIC and (p[3]!=1 or int.from_bytes(p[4:],"little")!=8000):
                    raise ValueError("磁场设备信息格式错误")
                self.select_profile(p[1], measurement=True)
                if p[1]==MAGNETIC and self.magnetic_panel.node_id not in (None,frame.node_id):
                    raise ValueError("磁场模式只接收一个节点")
                if p[1] == MAGNETIC:
                    self.tmr_wireless_node = frame.node_id
                    self.tmr_known_nodes.add(frame.node_id)
                self.ensure_multi_node(frame.node_id)
                return True
            if frame.kind==MAGNETIC_WAVEFORM:
                block=decode_wave(frame)
                if frame.node_id in (0,65535):raise ValueError("磁场节点编号错误")
                if frame.flags == 0x12:
                    self.restore_preview_frame(frame, block)
                    return True
                self.select_profile(MAGNETIC, measurement=True)
                self.tmr_known_nodes.add(frame.node_id)
                panel = self.magnetic_panel
                expected = None if panel.session_pending or block.burst else panel.expected
                tmr = self.tmr_current_panel
                history_seconds = 10 if self.content_stack.currentWidget() is tmr else None
                tmr.last_preview_at = time.monotonic()
                if not panel.append(frame.node_id, block, history_seconds=history_seconds):return True
                if expected is not None and panel.unwrapped > expected:
                    self.request_preview_range(frame.node_id, expected, panel.unwrapped - expected)
                node=self.ensure_multi_node(frame.node_id)
                node.sample_time=block.stamp;node.online=True;node.link_state=1;node.frames+=1
                node.last_seen=self.input_timestamp or time.time()
                self.total_samples+=len(block.samples)
                return True
            if frame.kind == MULTI_EVT_RELAY_STATE and (len(frame.payload) == 2 or frame.node_id in self.profile_by_node):
                return False
            if frame.kind in (0x90,0x91,0x92,0x93,0x94):
                self.select_profile(ELECTRIC, measurement=frame.kind == MULTI_EVT_SENSOR_READINGS
                                    and bool(decode_measurement_records(frame)))
            if frame.kind==0xA1 and len(frame.payload)>=2 and frame.payload[0]==0 and frame.payload[1]==0:
                if self.profile_type==MAGNETIC:self.magnetic_panel.session_pending=True
                self.profile_type=None
            return False
        except ValueError as exc:
            self.log_event("警告","protocol",str(exc),f"0x{frame.node_id:04X}")
            return True

    def export_magnetic_csv(self):
        if self.in_tmr_workspace() and self.tmr_current_panel.wireless.grouped:
            if self.tmr_current_panel.export_record() is None:
                self.show_error("等待完整原始组")
            else:
                self.tmr_current_panel.choose_export()
            return
        if not self.magnetic_panel.blocks:
            self.show_error("当前没有连续预览数据");return
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,"导出连续预览",f"preview_{datetime.now():%Y%m%d_%H%M%S}.csv","CSV 文件 (*.csv)")
        if path:
            try:
                if self.in_tmr_workspace():
                    self.tmr_current_panel.write_preview_csv(path)
                else:
                    self.magnetic_panel.write_csv(path)
            except OSError as exc:self.show_error(str(exc))

    @QtCore.pyqtSlot()
    def close_on_app_quit(self):
        if self.worker_thread.isRunning():
            self.close()

    def closeEvent(self, event):
        self.health_timer.stop()
        if self.time_button.isChecked():
            self.toggle_pc_time(False)
        self.stop_automatic_time()
        self.dac_scan.close()
        self.magnetic_panel.timer.stop()
        self.tmr_current_panel.timer.stop()
        self.tmr_wireless_timer.stop()
        self.bind_tmr_wireless(None)
        self.tmr_multi_view.stop(release=self.serial_live)
        self.tmr_current_panel.serial_commands.shutdown()
        self.mode_panel.timer.stop()
        super().closeEvent(event)
        # The worker has stopped. Discard any queued callbacks to this closing session.
        QtCore.QCoreApplication.removePostedEvents(self, QtCore.QEvent.MetaCall)

    def disable_command_controls(self):
        for name in ("multi_dc_controls", "multi_relay_controls"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(False)
        for name in ("multi_release_button", "multi_dc_start",
                     "multi_dc_abort", "multi_dc_set", "multi_dc_save"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(False)
        self.single_mode.setEnabled(False)
        self.multi_mode.setEnabled(False)

    def on_sensor_mode_changed(self, _checked=None):
        if not self.delivery_ready:
            return super().on_sensor_mode_changed(bool(_checked))
        if _checked is False:
            return  # The newly checked button refreshes the page once.
        self.update_page()
        # ADC / lock-in are two views of the same records, so retain loaded history.
        is_dc = self.dc_mode.isChecked()
        self.multi_dc_controls.hide()
        self.multi_plot_tabs.setTabEnabled(1, is_dc)
        self.multi_plot_tabs.setCurrentIndex(0)
        self.multi_value_name.setText("当前字段：Lock-in" if is_dc else "当前字段：ADC")
        self.multi_plot.setLabel("left", "Lock-in" if is_dc else "ADC")
        self.update_multi_node_table()
        self.multi_plot_dirty = True
        if self.content_stack.currentIndex() == 1:
            self.refresh_multi_plot()
        self.disable_command_controls()

    def discharge_target(self):
        """Resolve the current view at click time, including an explicit ADC on mode 05."""
        if self.current_category() != "直流":
            return None, None, ""
        if self.content_stack.currentWidget() is self.mode_panel:
            mode = self.mode_panel.mode_box.currentData()
            key = self.mode_panel.channel_box.currentData()
            if key is None:
                if mode == 5:
                    return None, None, "请选择节点与 ADC 通道"
                keys = self.mode_panel.selected_keys()
                if len(keys) != 1:
                    return None, None, "请选择节点"
                key = keys[0]
            node_id, mode, channel = key
            node = self.multi_nodes.get(node_id)
            profile = self.profile_by_node.get(node_id)
            if node is None or not profile or profile[0] != mode:
                return None, None, "节点离线"
            if mode == 5:
                if not profile[2] or node.reports_relay_channels is False:
                    return None, None, "旧四路固件不支持分路放电"
                return node, bytes([channel]), f"0x{node_id:04X} · ADC {channel}"
            if mode not in (3, 4):
                return None, None, ""
        else:
            node = self.multi_nodes.get(self.multi_selected_node_id)
            if node is None:
                return None, None, "请选择节点"
            if node.node_id in self.profile_by_node or not node.legacy_reading_confirmed:
                return None, None, "请选择在线直流单路节点"
        return node, b"", f"0x{node.node_id:04X}"

    def relay_command_state(self, node, payload):
        if not payload:
            return node
        profile = self.profile_by_node.get(node.node_id)
        if (len(payload) == 1 and profile and profile[0] == 5 and profile[2] and
                node.reports_relay_channels is not False and payload[0] < profile[1]):
            return node.channel_relays.setdefault(payload[0], RelayState())
        return None

    def relay_event_state(self, node, payload):
        profile = self.profile_by_node.get(node.node_id)
        if not node.online or not payload or payload[0] not in (0, 1):
            return None
        if len(payload) == 2 and (not profile or (profile[0] == 5 and payload[1] < profile[1])):
            node.reports_relay_channels = True
            return node.channel_relays.setdefault(payload[1], RelayState())
        if len(payload) == 1 and node.reports_relay_channels is not True:
            node.reports_relay_channels = False
        if profile and profile[0] == 5:
            return None
        return super().relay_event_state(node, payload)

    def on_multi_relay_reply(self, node, frame):
        # Earlier mode-05 firmware identified itself with the same data profile
        # but rejected the one-byte channel selector.
        if (frame.kind == 0x81 and frame.payload in (b"\x17\x03", b"\x17\x07") and
                node.reports_relay_channels is None and any(
                    (r.relay_pending_scan_id, r.relay_pending_seq) == (frame.scan_id, frame.seq)
                    for r in node.channel_relays.values())):
            node.reports_relay_channels = False
        super().on_multi_relay_reply(node, frame)
        self.dac_scan.batch_reply(frame)

    def update_multi_node_table(self):
        if getattr(self, "_tmr_only_batch", False) and time.monotonic() < getattr(self, "_tmr_controls_due", 0.):
            return
        super().update_multi_node_table()

    def update_multi_relay_controls(self, *_):
        if not self.delivery_ready:
            return
        self.dac_scan.update_buttons()
        visible = self.current_category() == "直流"
        mode = self.mode_panel.mode_box.currentData()
        self.mode_panel.scan_button.setVisible(bool(visible and mode in (None, 3,5) and
            (self.dac_scan.runs or any(p[0] in (3,4,5) for p in self.profile_by_node.values()))))
        self.multi_relay_button.setVisible(visible)
        self.multi_relay_status.setVisible(visible)
        node, payload, target_text = self.discharge_target()
        relay = self.relay_command_state(node, payload) if node is not None else None
        self.multi_relay_button.setEnabled(bool(self.serial_live and relay is not None and
            not self.dac_scan.batch_busy(node.node_id) and self.can_start_multi_relay(node, relay)))
        if not visible:
            return
        if not self.serial_live:
            state = "离线回放" if self.log_source else "串口未连接"
        elif node is None:
            state = target_text
        elif not node.online:
            state = target_text + " · 离线"
        else:
            detail = {"unknown":"待状态", "low":"已断开", "waiting_ack":"等待确认",
                      "waiting_state":"已确认", "active":"放电中", "busy":"设备忙",
                      "timeout":"反馈超时", "rejected":f"已拒绝 · {relay.relay_detail}"}
            state = target_text + " · " + detail.get(relay.relay_phase, "待状态")
        self.multi_relay_status.setText(state)
        self.multi_relay_status.setToolTip(state)

    def discharge_scan_channel(self, node_id, channel):
        single = self.dac_scan.channel_count(node_id)==1
        next_scan = ((self.multi_scan_id + 1) & 0xffff) or 1
        queued = self.dac_scan.batch_matches(MULTI_CMD_RELAY_DISCHARGE, node_id, channel, next_scan, self.multi_seq)
        selected = (self.dac_scan.nodes.currentData(), self.dac_scan.channels.currentData())
        if ((channel is not None if single else channel not in range(4)) or not self.dac_scan.live_node(node_id) or
                (not queued and (selected != (node_id, channel) or self.dac_scan.batch_busy(node_id)))):
            return False
        node = self.multi_nodes[node_id]
        payload = b'' if single else bytes([channel])
        relay = self.relay_command_state(node, payload)
        if relay is None or not self.can_start_multi_relay(node, relay):
            return False
        self.multi_scan_id = next_scan
        result = super().send_multi(MULTI_CMD_RELAY_DISCHARGE, payload, node=node)
        self.update_multi_relay_controls()
        return result

    def start_multi_relay_discharge(self):
        node, payload, _ = self.discharge_target()
        if node is None or not self.serial_live:
            return False
        self.multi_scan_id = ((self.multi_scan_id + 1) & 0xffff) or 1
        result = self.send_multi(MULTI_CMD_RELAY_DISCHARGE, payload)
        self.update_multi_relay_controls()
        return result

    def send_multi(self, frame_type, payload=b"", flags=0):
        if frame_type != MULTI_CMD_RELAY_DISCHARGE or flags or not self.serial_live:
            return False
        node, selected_payload, _ = self.discharge_target()
        if node is None or payload != selected_payload or not node.online or self.dac_scan.batch_busy(node.node_id):
            return False
        return super().send_multi(frame_type, payload, node=node)

    def send_dc(self, *args, **kwargs):
        return False

    def update_multi_target_label(self):
        super().update_multi_target_label()
        if self.delivery_ready:
            self.disable_command_controls()
            self.refresh_time_labels()

    def toggle_connection(self, checked):
        if not checked and self.delivery_ready:
            if self.time_button.isChecked():
                self.time_button.setChecked(False)
                self.toggle_pc_time(False)
            self.stop_automatic_time()
        super().toggle_connection(checked)

    def on_serial_state(self, connected, text):
        self.tmr_mode_pending.clear()
        if not connected:
            self.tmr_switch_deadline = 0.0
        if self.delivery_ready:
            self.tmr_multi_view.stop()
            self.receiver_type.setEnabled(not connected)
            self.parser.clear()
            self.tmr_current_panel.diagnostics = ""
            self.tmr_current_panel.last_preview_at = 0.
            self.tmr_current_panel.single_raw_pending = False
        self.preview_requests.clear()
        self.preview_replay_node = None
        self.serial_live = connected
        self.tmr_wireless_node = None
        if self.delivery_ready:
            self.air_status.begin("live" if connected else "disconnected")
            self.auto_pc_time = False
            self.time_button.setChecked(False)
            self.time_button.setText("授时")
            self.time_button.setEnabled(connected)
            self.pc_time_timer.stop()
            self.pc_time_status.clear()
            self.pc_time_error = ""
            self.pc_time_requests.clear()
            self.relay_report_at = None
            self.relay_time_source = ""
            self.relay_clock_status = None
            if connected:
                self.release_requests.clear()
            else:
                for request in self.release_requests.values():
                    request.update(pending=False,message='串口已断开')
            if connected:
                self.dac_scan.reset()
            else:
                self.dac_scan.disconnect_node()
        if connected and self.delivery_ready:
            self.profile_type=None
            self.magnetic_panel.reset()
            self.profile_by_node.clear()
            self.node_capabilities.clear()
            self.announced_categories.clear()
            self.legacy_categories.clear()
            self.detected_submodes.clear()
            self.mode_panel.reset()
            self.content_stack.setCurrentIndex(1)
            self.update_page()
        if connected and self.log_source:
            self.clear_multi_data(reset_nodes=True)
            self.log_source = None
        super().on_serial_state(connected, text)
        if not self.delivery_ready:
            return
        self.tmr_current_panel.set_live_connected(connected)
        self.update_tmr_wireless()
        if (connected and self.tmr_workspace_mode_chosen and
                self.content_stack.currentWidget() is self.tmr_multi_view):
            self.request_tmr_workspace(self.tmr_workspace_mode.currentIndex())
        self.disable_command_controls()
        self.ac_mode.setEnabled(not self.tmr_current_panel.original)
        self.dc_mode.setEnabled(not self.tmr_current_panel.original)
        if self.tmr_current_panel.original:
            self.tmr_current_panel.gain.setEnabled(False)
        self.serial_opened_at = time.monotonic() if connected else None
        self.frames_at_open = self.multi_parser.valid_frames
        self.import_button.setEnabled(not connected)
        if connected:
            self.source_label.setText(f"实时监听：{text}；等待接收器 V2 数据。")
            self.sync_tmr_clock()
        self.refresh_time_labels()
        self.update_disconnect_controls()

    def check_input_health(self):
        self.air_status.refresh()
        self.sync_tmr_clock()
        if self.time_button.isChecked() and time.monotonic() - self.pc_time_feedback_at >= 4:
            self.pc_time_status.setText("未收到授时确认")
        self.refresh_time_labels()
        self.update_disconnect_controls()
        if self.tmr_current_panel.original:
            return
        if (self.serial_opened_at is not None and time.monotonic() - self.serial_opened_at > 4
                and self.multi_parser.valid_frames == self.frames_at_open):
            self.source_label.setText("串口已打开 · 等待 2 Mbaud V2 数据")

    def on_multi_bytes(self, chunk):
        if self.delivery_ready and self.tmr_current_panel.original and not self.log_source:
            p = self.magnetic_panel
            for frame in self.parser.feed(chunk):
                first = p.expected or 0
                samples = np.frombuffer(frame, dtype=">u2", count=120, offset=3).astype(np.uint16)
                stamp = SampleTime(0, first//8, first//120, 0, 0, 0)
                p.append(0, WaveBlock(stamp, 8000, first & 0xffffffff, samples), history_seconds=10)
                self.total_samples += 120
            self.tmr_current_panel.diagnostics = f"串口重同步丢弃 {self.parser.discarded_bytes} 字节"
            self.source_label.setText(f"原版 · {self.receiver_type.currentData()} baud · {self.parser.valid_frames} 帧")
            return
        # The common V2 parser also rebuilds a hidden legacy node table.
        # Coalesce that work for live waveform-only batches, never the samples.
        self._tmr_only_batch = bool(self.delivery_ready and self.serial_live and
                                    not self.log_source and self.in_tmr_workspace())
        try:
            super().on_multi_bytes(chunk)
            if self._tmr_only_batch:
                now = time.monotonic()
                if now < getattr(self, "_tmr_controls_due", 0.):
                    return
                self._tmr_controls_due = now + .20
        finally:
            self._tmr_only_batch = False
        if self.delivery_ready:
            self.refresh_time_labels()
            self.update_multi_relay_controls()
            self.update_disconnect_controls()
            if self.connect_button.isChecked() and self.multi_parser.valid_frames > self.frames_at_open:
                self.source_label.setText(f"实时监听中 · 已解析 {self.multi_parser.valid_frames} 帧 · 收到 {self.total_samples} 条读数")

    def current_relay_clock(self):
        if self.serial_live and (self.relay_report_at is None or time.monotonic() - self.relay_report_at >= 5):
            return None
        return self.relay_clock_status

    def refresh_time_labels(self):
        clock = self.current_relay_clock()
        state = clock.state_text if clock else "等待状态帧"
        if clock and clock.valid:
            state = self.relay_time_source + " · " + state
        elif clock is None and self.serial_live and self.relay_report_at is not None:
            state = "等待新状态帧"
        self.gateway_time_label.setText("接收器授时：" + state)
        if not self.serial_live:
            self.tmr_time_status.clear()
        elif clock and clock.valid:
            label = "已对时" if clock.state == 1 else "保持授时"
            self.tmr_time_status.setText(f"接收器{label}（{self.relay_time_source}）")
        elif self.pc_time_error:
            self.tmr_time_status.setText(f"接收器拒绝对时（{self.pc_time_error}），将自动重试")
        else:
            self.tmr_time_status.setText("自动对时 · 等待接收器确认")
        in_current = self.in_tmr_workspace()
        tmr_node_id = self.disconnect_nodes.currentData() if in_current else None
        if tmr_node_id is None and self.content_stack.currentWidget() is not self.tmr_multi_view:
            tmr_node_id = self.tmr_current_panel.preview_node or self.magnetic_panel.node_id
        tmr_node = self.multi_nodes.get(tmr_node_id)
        tmr_stamp = tmr_node.sample_time if tmr_node else None
        displayed_stamp = None
        if self.log_source:
            if tmr_stamp and tmr_stamp.valid:
                displayed_stamp = tmr_stamp
                clock_text = f"回放 · {local_sample_time(tmr_stamp)}"
            else:
                clock_text = "回放无采样时间"
        elif not self.serial_live:
            clock_text = "等待连接接收器"
        elif tmr_stamp and tmr_stamp.valid and tmr_node.online and time.time() - tmr_node.last_seen < 5:
            displayed_stamp = tmr_stamp
            clock_text = local_sample_time(tmr_stamp)
        elif clock and clock.valid:
            clock_text = "等待采集板回传对时后的数据"
        else:
            clock_text = self.tmr_time_status.text()
        self.tmr_current_panel.set_clock("原版无时间戳" if self.tmr_current_panel.original else clock_text)

        tooltip = ""
        if in_current:
            node_name = f"0x{tmr_node_id:04X}" if tmr_node_id is not None else "采集时钟"
            text = f"{node_name} · {clock_text}"
            stamp = displayed_stamp
            if stamp is not None:
                tooltip = f"UTC {utc_text(stamp.utc_ms)} · "
        else:
            node = self.multi_nodes.get(self.multi_selected_node_id)
            stamp = node.sample_time if node else None
            if node is None or (not node.rows and stamp is None and self.profile_type != MAGNETIC):
                text = "节点 UTC —"
            elif stamp is None:
                text = f"0x{node.node_id:04X} · 旧格式，无采样时间字段"
            else:
                utc = utc_text(stamp.utc_ms) if stamp.valid else "未授时"
                text = f"0x{node.node_id:04X} · {utc}"
        if stamp is not None:
            tooltip += (f"{stamp.state_text} · {stamp.mono_ms} ms · 块 {stamp.block_seq} · "
                        f"授时编号 {stamp.sync_id} · 误差预算 {stamp.uncertainty_ms} ms")
        self.sample_time_label.setToolTip(tooltip)
        self.sample_time_label.setText(text)

    def clear_multi_data(self, reset_nodes=False):
        self.preview_requests.clear()
        super().clear_multi_data(reset_nodes)
        if self.delivery_ready and reset_nodes:
            self.dac_scan.reset()
            self.profile_type=None
            self.magnetic_panel.reset()
            self.tmr_known_nodes.clear()
            self.profile_by_node.clear()
            self.node_capabilities.clear()
            self.announced_categories.clear()
            self.legacy_categories.clear()
            self.detected_submodes.clear()
            self.mode_panel.reset()
            self.content_stack.setCurrentIndex(1)
            self.update_page()
        self.relay_clock_status = None
        for node in (*self.multi_nodes.values(), *self.multi_archived_nodes.values()):
            node.sample_time = node.clock_status = None
        if self.delivery_ready:
            self.refresh_time_labels()

    def choose_log(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "导入 Air 调试日志", "", "日志文件 (*.txt *.log *.jsonl);;所有文件 (*)")
        if path:
            try:
                self.import_log_text(read_log(path), Path(path).name)
            except Exception as exc:
                self.show_error(f"日志读取失败：{exc}")

    def import_log_text(self, text, source="Air 日志"):
        if self.connect_button.isChecked():
            self.show_error("请先断开串口，再导入日志。")
            return None
        entries, rejected = extract_air_log(text)
        if not entries:
            self.source_label.setText("日志中未找到带 raw_hex 的有效 V2 帧；请导入 11_utc_debug 阶段的完整日志。")
            return None
        if self.receiver_type.currentIndex():
            self.receiver_type.setCurrentIndex(0)
        self.clear_multi_data(reset_nodes=True)
        self.log_source = source
        self.air_status.begin("replay")
        self.multi_mode.setChecked(True)
        self.multi_hold_data.setChecked(True)
        self.mode_panel.hold.setChecked(True)
        self.duration_combo.setCurrentText("10 h")
        # Preserve gateway intervals, including UART wrap/restarts, on a local display timeline.
        offsets = []
        previous = None
        elapsed = 0.0
        for _, mono in entries:
            if mono is not None:
                if previous is not None:
                    delta = mono - previous
                    elapsed += delta / 1000 if delta >= 0 else 0.001
                previous = mono
            offsets.append(elapsed)
        start = time.time() - elapsed
        try:
            for (raw, _), offset in zip(entries, offsets):
                self.input_timestamp = start + offset
                self.on_bytes(raw)
        finally:
            self.input_timestamp = None
        self.multi_paused = False
        self.multi_pause_button.setChecked(False)
        self.multi_plot_dirty = True
        self.refresh_multi_plot()
        if self.magnetic_panel.blocks:
            self.magnetic_panel.refresh()
            self.tmr_current_panel.refresh(force=True)
        self.refresh_time_labels()
        summary = {"frames": len(entries), "samples": self.total_samples,
                   "nodes": len(self.multi_nodes), "rejected_log_frames": rejected}
        self.last_import_summary = summary
        self.source_label.setText(f"离线日志：{source} · {summary['frames']} 帧 · {summary['samples']} 条读数 · {summary['nodes']} 个节点 · 校验失败 {rejected} 帧")
        self.status_left.setText("日志已载入，可查看波形并导出 CSV")
        return summary

    def write_measurement_csv(self, path, scan=False):
        nodes = ([self.multi_nodes[self.multi_selected_node_id]] if scan else
                 [*self.multi_nodes.values(), *self.multi_archived_nodes.values()])
        records = [(node, row) for node in nodes for row in (node.scan_points if scan else node.rows)]
        if not scan:
            records.sort(key=lambda pair: pair[1][0])
        start = records[0][1][0] if records and not scan else 0
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            columns = (["node_id", "channel", "index", "dac", "lockin"] if scan else
                       ["node_id", "channel", "received_at_pc_epoch_s", "received_at_pc", "elapsed_s",
                        "seq", "dac", "lockin", "adc", "display_field", "display_value"])
            writer.writerow(columns + TIME_COLUMNS + ["data_source", "timeline_source"])
            for node, row in records:
                prefix = [f"0x{node.node_id:04X}", node.color_index + 1]
                if scan:
                    index, dac, lockin = row[:3]
                    values = [index, dac, f"{lockin:.2f}"]
                    stamp = row[3] if len(row) > 3 else None
                else:
                    received, seq, dac, lockin, adc = row[:5]
                    values = ["" if self.log_source else f"{received:.6f}",
                              "" if self.log_source else utc_text(round(received * 1000)),
                              f"{received - start:.6f}", seq, dac, f"{lockin:.2f}", adc,
                              "lockin" if self.dc_mode.isChecked() else "adc",
                              f"{lockin:.2f}" if self.dc_mode.isChecked() else adc]
                    stamp = row[5] if len(row) > 5 else None
                writer.writerow(prefix + values + time_fields(stamp, scan) +
                                [self.log_source or "serial", "air_received_mono" if self.log_source else "pc_receive"])
        return len(records)

    def save_multi_data(self):
        self.export_delivery_csv(False)

    def export_multi_dc_scan(self):
        self.export_delivery_csv(True)

    def export_delivery_csv(self, scan):
        node = self.multi_nodes.get(self.multi_selected_node_id)
        if (scan and (node is None or not node.scan_points)) or (not scan and not any(
                n.rows for n in (*self.multi_nodes.values(), *self.multi_archived_nodes.values()))):
            self.show_error("当前没有可导出的数据。")
            return
        name = f"utc_{'scan' if scan else 'readings'}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出 UTC 数据", name, "CSV 文件 (*.csv)")
        if path:
            try:
                count = self.write_measurement_csv(path, scan)
                self.statusBar().showMessage(f"已导出 {count} 条：{path}", 6000)
            except Exception as exc:
                self.show_error(f"导出失败：{exc}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", help="Import Air debug log after startup")
    parser.add_argument("--tmr-wave", help="Open a full TMR WAVE record after startup")
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", help=argparse.SUPPRESS)
    args = parser.parse_args()
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setFont(QtGui.QFont("Microsoft YaHei UI", 9))
    app_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    history = CaptureHistory(None if args.smoke_test else app_dir / "采集历史")
    app.delivery_window = DeliveryWindow(history)
    app.delivery_window.show()
    if args.log:
        app.delivery_window.import_log_text(read_log(args.log), Path(args.log).name)
    if args.tmr_wave:
        try:
            app.delivery_window.open_tmr_wave(args.tmr_wave)
        except (OSError, ValueError) as exc:
            if args.smoke_test:
                parser.error(str(exc))
            app.delivery_window.show_error(f"TMR 波形读取失败：{exc}")
    if args.smoke_test:
        def finish():
            window = app.delivery_window
            report = {"version": APP_VERSION, "import": window.last_import_summary,
                      "scan_targets": {f"{s.node:04X}/{s.scan_id:04X}": s.channel
                                       for s in window.dac_scan.runs.values()},
                      "scan_sweeps": [{"node": s.node, "scan_id": s.scan_id, "points": len(s.points),
                                       "expected": s.expected, "restored": s.restored}
                                      for s in window.dac_scan.runs.values() if s.points],
                      "serial_baud": SERIAL_BAUD,
                      "dc_discharge_enabled": window.multi_relay_button.isEnabled(),
                      "view_window_s": window.mode_panel.duration.value(),
                      "displayed_tracks": {f"{k[0]:04X}/{k[1]}/{k[2]}": {
                          "values": sum(math.isfinite(v) for v in curve.yData),
                          "breaks": sum(math.isnan(v) for v in curve.yData)}
                          for k, curve in window.mode_panel.curves.items() if curve.yData is not None},
                      "mode_channels": {f"{k[0]:04X}/{k[1]}/{k[2]}": sum(len(m.values) for m in frames)
                                        for k, frames in window.mode_panel.streams.items()},
                      "magnetic_points": window.magnetic_panel.received_samples,
                      "magnetic_gaps": window.magnetic_panel.gaps,
                      "magnetic_capture_gaps": window.magnetic_panel.capture_gaps,
                      "magnetic_visible_breaks": sum(math.isnan(v) for v in window.magnetic_panel.curve.yData)
                          if window.magnetic_panel.curve.yData is not None else 0,
                      "plot_points": sum(len(curve.getData()[0]) if curve.getData()[0] is not None else 0
                                         for curve in window.multi_curves.values())}
            if args.tmr_wave:
                reading = window.tmr_current_panel.reading
                report["tmr_current"] = {"sens": reading.sens, "points": len(reading.wave_ma),
                                         "rms_ma": reading.rms_ma,
                                         "peak_to_peak_ma": reading.peak_to_peak_ma,
                                         "mean_mv": reading.mean_mv}
            if args.report:
                Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            window.close()
        QtCore.QTimer.singleShot(1500, finish)
    exit_code = app.exec_()
    # Flush deferred Qt destruction while QApplication still owns its graphics resources.
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

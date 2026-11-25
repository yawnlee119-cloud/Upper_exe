"""Single/four-channel DC DAC sweeps, keyed by node and transaction."""
import csv
import struct
import time
from dataclasses import dataclass, field

from sensor_waveform_viewer import (
    MULTI_CMD_ABORT, MULTI_CMD_SCAN_START, MULTI_CMD_SET_DAC, MULTI_EVT_ACK,
    MULTI_EVT_SCAN_BEGIN, MULTI_EVT_SCAN_END, MULTI_EVT_SCAN_POINTS,
    MULTI_NODE_COLORS, MULTI_STATUS_NAMES, QtWidgets, pg, SelectionViewBox,
)
from plot_tools import PlotTools

PARAMETERS = struct.Struct("<HHHHB")
ACK_TIMEOUT = 8.0
SCAN_IDLE_TIMEOUT = 125.0


@dataclass
class Sweep:
    node: int
    scan_id: int
    channel: int | None = None
    expected: int = 0
    start_seq: int | None = None
    stop_seq: int | None = None
    active: bool = True
    observed: bool = False
    closed: bool = False
    message: str = "扫描中"
    deadline: float = 0
    stop_deadline: float = 0
    restored: int | None = None
    points: dict = field(default_factory=dict)
    channels: int = 4
    times: dict = field(default_factory=dict)


@dataclass
class DacSetting:
    node: int
    channel: int | None
    scan_id: int
    seq: int
    value: int
    save: bool
    pending: bool = True
    message: str = "等待确认"
    deadline: float = 0


class FourChannelScan(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.viewer = window
        self.setWindowTitle("DAC 扫描")
        self.resize(900, 500)
        self.runs = {}
        self.settings = {}
        form = QtWidgets.QVBoxLayout(self)
        selectors = QtWidgets.QHBoxLayout()
        self.nodes = QtWidgets.QComboBox()
        self.channels = QtWidgets.QComboBox()
        self.channels.addItem("全部通道", None)
        for channel in range(4):
            self.channels.addItem(f"CH{channel+1} · ADC {channel}", channel)
        self.history = QtWidgets.QComboBox()
        for caption, combo in (("节点", self.nodes), ("通道", self.channels), ("扫描记录", self.history)):
            selectors.addWidget(QtWidgets.QLabel(caption))
            selectors.addWidget(combo)
        selectors.addStretch(1)
        self.status = QtWidgets.QLabel()
        selectors.addWidget(self.status)
        form.addLayout(selectors)
        config = QtWidgets.QHBoxLayout()
        self.fields = []
        for caption, low, high, initial in (("DAC 起点", 0, 65535, 0), ("终点", 0, 65535, 65535),
                                           ("点数", 2, 255, 100), ("等待", 1, 80, 20), ("平均次数", 1, 16, 1)):
            spin = QtWidgets.QSpinBox()
            spin.setRange(low, high)
            spin.setValue(initial)
            if caption == "等待":
                spin.setSuffix(" ms")
            config.addWidget(QtWidgets.QLabel(caption))
            config.addWidget(spin)
            self.fields.append(spin)
        form.addLayout(config)
        actions = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton("开始扫描")
        self.stop_button = QtWidgets.QPushButton("停止扫描")
        self.export_button = QtWidgets.QPushButton("导出 CSV")
        self.export_all_button = QtWidgets.QPushButton("导出全部")
        self.discharge_button = QtWidgets.QPushButton("放电")
        self.discharge_button.setToolTip("选中通道放电 1 s")
        self.discharge_status = QtWidgets.QLabel()
        for button in (self.start_button, self.stop_button, self.export_button, self.export_all_button,
                       self.discharge_button):
            button.setAutoDefault(False)
            actions.addWidget(button)
        actions.addStretch(1)
        actions.addWidget(self.discharge_status)
        form.addLayout(actions)
        dac_controls = QtWidgets.QHBoxLayout()
        self.dac_value = QtWidgets.QSpinBox()
        self.dac_value.setRange(0, 65535)
        self.dac_value.setValue(32768)
        self.set_button = QtWidgets.QPushButton("设置 DAC")
        self.save_button = QtWidgets.QPushButton("保存 DAC")
        self.set_button.setToolTip("立即设置选中节点和通道，不写入掉电存储")
        self.save_button.setToolTip("设置输入值并保存，传感器重启后恢复")
        self.dac_status = QtWidgets.QLabel()
        dac_controls.addWidget(QtWidgets.QLabel("DAC 值"))
        for widget in (self.dac_value, self.set_button, self.save_button):
            dac_controls.addWidget(widget)
        for button in (self.set_button, self.save_button):
            button.setAutoDefault(False)
        dac_controls.addStretch(1)
        dac_controls.addWidget(self.dac_status)
        form.addLayout(dac_controls)
        self.plot = pg.PlotWidget(viewBox=SelectionViewBox())
        self.plot.setLabel("bottom", "DAC 码")
        self.plot.setLabel("left", "锁相幅值 (ADC count RMS)")
        self.plot.showGrid(x=True, y=True, alpha=.2)
        self.legend = self.plot.addLegend(offset=(10, 10))
        self.legend_keys = None
        self.curves = [self.plot.plot(name=f"CH{ch+1} · ADC {ch}", pen=pg.mkPen(MULTI_NODE_COLORS[ch], width=1.5),
                                      symbol="o", symbolSize=5, symbolBrush=MULTI_NODE_COLORS[ch])
                       for ch in range(4)]
        self.analysis = PlotTools(self.plot, self, time_axis=False)
        form.addWidget(self.analysis)
        form.addWidget(self.plot, 1)
        self.nodes.currentIndexChanged.connect(self.refresh_history)
        self.channels.currentIndexChanged.connect(self.update_buttons)
        self.history.currentIndexChanged.connect(self.render)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.export_button.clicked.connect(self.export)
        self.export_all_button.clicked.connect(lambda: self.export(all_runs=True))
        self.discharge_button.clicked.connect(self.discharge)
        self.set_button.clicked.connect(lambda: self.set_dac(False))
        self.save_button.clicked.connect(lambda: self.set_dac(True))
        self.render()

    def live_node(self, node):
        profile = self.viewer.profile_by_node.get(node)
        peer = self.viewer.multi_nodes.get(node)
        return bool(self.viewer.serial_live and not self.viewer.log_source and peer and peer.online
                    and profile and profile[0] in (3, 4, 5) and profile[2])

    def channel_count(self, node):
        profile = self.viewer.profile_by_node.get(node)
        if profile and profile[0] in (3, 4, 5):
            return profile[1]
        runs = [r for r in self.runs.values() if r.node == node]
        return runs[-1].channels if runs else 4

    def supports_setting(self, node):
        return self.channel_count(node) == 1 or bool(self.viewer.node_capabilities.get(node, 0) & 4)

    def reset(self):
        self.hide()
        self.runs.clear()
        self.settings.clear()
        self.analysis.reset()
        self.nodes.clear()
        self.channels.setCurrentIndex(0)
        self.refresh_history()

    def refresh_nodes(self, preferred=None):
        candidates = sorted({node for node, profile in self.viewer.profile_by_node.items()
                             if profile[0] in (3, 4, 5)} | {node for node, _ in self.runs})
        existing = [self.nodes.itemData(i) for i in range(self.nodes.count())]
        if candidates != existing:
            old = self.nodes.currentData()
            self.nodes.blockSignals(True)
            self.nodes.clear()
            for node in candidates:
                self.nodes.addItem(f"0x{node:04X}", node)
            self.nodes.setCurrentIndex(self.nodes.findData(old) if old in candidates
                                       else (0 if len(candidates) == 1 else -1))
            self.nodes.blockSignals(False)
            self.refresh_history()
        if preferred in candidates:
            self.nodes.setCurrentIndex(self.nodes.findData(preferred))
        self.update_buttons()

    def refresh_history(self, *_):
        node = self.nodes.currentData()
        count = self.channel_count(node)
        wanted = 1 if count == 1 else 5
        if self.channels.count() != wanted:
            self.channels.blockSignals(True)
            self.channels.clear()
            self.channels.addItem("ADC 0" if count == 1 else "全部通道", None)
            if count == 4:
                for ch in range(4):
                    self.channels.addItem(f"CH{ch+1} · ADC {ch}", ch)
            self.channels.blockSignals(False)
        old = self.history.currentData()
        ids = [scan for peer, scan in reversed(self.runs) if node == peer]
        self.history.blockSignals(True)
        self.history.clear()
        for scan in ids:
            self.history.addItem(f"0x{scan:04X}", scan)
        self.history.setCurrentIndex(ids.index(old) if old in ids else (0 if ids else -1))
        self.history.blockSignals(False)
        self.render()

    def selected(self):
        return self.runs.get((self.nodes.currentData(), self.history.currentData()))

    def update_buttons(self, *_):
        node = self.nodes.currentData()
        online = self.live_node(node)
        selected = self.selected()
        busy = any(run.node == node and run.active for run in self.runs.values())
        busy = busy or any(s.node == node and s.pending for s in self.settings.values())
        channel = self.channels.currentData()
        supported = channel is None or self.viewer.node_capabilities.get(node, 0) & 2
        self.start_button.setEnabled(bool(online and not busy and supported))
        self.start_button.setToolTip("" if supported else "请更新四路传感器固件以支持单通道扫描")
        can_set = online and not busy and self.supports_setting(node)
        self.set_button.setEnabled(can_set)
        self.save_button.setEnabled(can_set)
        setting = self.settings.get((node, channel))
        self.dac_status.setText(setting.message if setting else (
            "请更新传感器及中继固件" if online and not self.supports_setting(node) else ""))
        peer = self.viewer.multi_nodes.get(node)
        single = self.channel_count(node) == 1
        relay = (self.viewer.relay_command_state(peer, b"" if single else bytes([channel]))
                 if peer and (single or channel is not None) else None)
        self.discharge_button.setEnabled(bool(online and relay is not None and
            self.viewer.can_start_multi_relay(peer, relay)))
        state = "请选择单个通道" if channel is None and not single else "离线"
        if online:
            if channel is not None or single:
                state = "请更新传感器固件" if relay is None else {
                    "unknown": "待状态", "low": "已断开", "waiting_ack": "等待确认",
                    "waiting_state": "已确认", "active": "放电中", "busy": "设备忙",
                    "timeout": "反馈超时", "rejected": "已拒绝",
                }.get(relay.relay_phase, "待状态")
        self.discharge_status.setText(state)
        self.stop_button.setEnabled(bool(online and selected and selected.active and selected.start_seq is not None
                                         and selected.stop_seq is None))
        self.export_button.setEnabled(bool(selected and selected.points))
        self.export_all_button.setVisible(sum(bool(run.points) for run in self.runs.values()) > 1)
        if not selected:
            self.status.setText("请选择节点" if node is None else ("就绪" if online else "离线查看"))

    def render(self, *_):
        run = self.selected()
        rows = sorted(run.points.items()) if run else []
        dac = [point[0] for _, point in rows]
        for ch, curve in enumerate(self.curves):
            count = run.channels if run else self.channel_count(self.nodes.currentData())
            visible = ch < count and (run is None or run.channel is None or ch == run.channel)
            curve.setVisible(visible)
            curve.setData(dac if visible else [], [p[ch+1] / 100 for _, p in rows] if visible else [])
        legend_keys = (count, tuple(ch for ch,c in enumerate(self.curves) if c.isVisible()))
        if self.legend_keys != legend_keys:
            self.legend.clear()
            for ch in legend_keys[1]:
                self.legend.addItem(self.curves[ch], 'ADC 0' if count == 1 else f'CH{ch+1} · ADC {ch}')
            self.legend_keys = legend_keys
        self.analysis.set_traces({ch:(f"0x{run.node:04X} · ADC {ch}",curve)
            for ch,curve in enumerate(self.curves) if run and curve.isVisible()})
        self.update_buttons()
        if run:
            text = f"{run.message} · {len(rows)}/{run.expected or '?'} 点"
            text = ("ADC 0" if run.channels == 1 else ("全部通道" if run.channel is None else f"CH{run.channel+1}")) + " · " + text
            if run.restored is not None:
                text += f" · {'CH1 ' if run.channel is None and run.channels == 4 else ''}DAC {run.restored}"
            self.status.setText(text)

    def add_run(self, run):
        self.runs[run.node, run.scan_id] = run
        self.refresh_nodes()
        if self.nodes.currentData() == run.node:
            self.refresh_history()
            self.history.setCurrentIndex(self.history.findData(run.scan_id))

    def start(self):
        node = self.nodes.currentData()
        channel = self.channels.currentData()
        if channel is not None and not self.viewer.node_capabilities.get(node, 0) & 2:
            return
        if (not self.live_node(node) or any(r.node == node and r.active for r in self.runs.values())
                or any(s.node == node and s.pending for s in self.settings.values())):
            return
        # Multiple nodes can scan independently of discharge commands.
        scan = (self.viewer.multi_scan_id + 1) & 0xffff or 1
        while (node, scan) in self.runs:
            scan = (scan + 1) & 0xffff or 1
            if scan == ((self.viewer.multi_scan_id + 1) & 0xffff or 1):
                self.status.setText("扫描编号已用完")
                return
        self.viewer.multi_scan_id = scan
        args = [spin.value() for spin in self.fields]
        run = Sweep(node, scan, channel=channel, expected=args[2], start_seq=self.viewer.multi_seq, message="等待确认",
                    deadline=time.monotonic()+ACK_TIMEOUT, channels=self.channel_count(node))
        self.add_run(run)
        payload = PARAMETERS.pack(*args) + (bytes([channel]) if channel is not None else b"")
        if not self.viewer.send_scan_command(run, MULTI_CMD_SCAN_START, payload):
            run.active, run.message = False, "未发送"
            self.render()

    def discharge(self):
        self.viewer.discharge_scan_channel(self.nodes.currentData(), self.channels.currentData())
        self.update_buttons()

    def set_dac(self, save):
        self.update_buttons()
        if not self.set_button.isEnabled():
            return
        node, channel = self.nodes.currentData(), self.channels.currentData()
        self.viewer.multi_scan_id = ((self.viewer.multi_scan_id + 1) & 0xffff) or 1
        setting = DacSetting(node, channel, self.viewer.multi_scan_id, self.viewer.multi_seq,
                             self.dac_value.value(), save, deadline=time.monotonic()+ACK_TIMEOUT)
        self.settings[node, channel] = setting
        if not self.viewer.send_dac_setting(setting):
            setting.pending, setting.message = False, "未发送"
        self.update_buttons()

    def stop(self):
        run = self.selected()
        if not (run and run.active and run.start_seq is not None and run.stop_seq is None and self.live_node(run.node)):
            return
        run.stop_seq = self.viewer.multi_seq
        run.stop_deadline = time.monotonic() + ACK_TIMEOUT
        run.message = "正在停止"
        if not self.viewer.send_scan_command(run, MULTI_CMD_ABORT):
            run.stop_seq, run.message = None, "停止未发送"
        self.render()

    def handle_reply(self, frame):
        if frame.payload[:1] == bytes([MULTI_CMD_SET_DAC]):
            setting = next((s for s in self.settings.values() if s.pending and
                (s.node, s.scan_id, s.seq) == (frame.node_id, frame.scan_id, frame.seq)), None)
            if setting is not None and len(frame.payload) == 2:
                setting.pending = False
                ok = frame.kind == MULTI_EVT_ACK and frame.payload[1] == 0
                setting.message = (("已保存" if setting.save else "已设置") + f" · DAC {setting.value}" if ok else
                    ("保存失败" if setting.save else "设置失败") + " · " + MULTI_STATUS_NAMES.get(frame.payload[1], "未知错误"))
                self.update_buttons()
            return True
        run = self.runs.get((frame.node_id, frame.scan_id))
        if run is None or len(frame.payload) != 2:
            return False
        command, code = frame.payload
        starting = command == MULTI_CMD_SCAN_START and frame.seq == run.start_seq
        stopping = command == MULTI_CMD_ABORT and frame.seq == run.stop_seq
        if not (starting or stopping):
            return False
        ok = frame.kind == MULTI_EVT_ACK and code == 0
        if run.active:
            if not ok:
                reason = MULTI_STATUS_NAMES.get(code, f"0x{code:02X}")
                if starting and not run.observed:
                    run.active = False
                if starting:
                    run.start_seq = None
                if stopping:
                    run.stop_seq, run.stop_deadline = None, 0
                run.message = ("启动被拒绝" if starting else "停止被拒绝") + " · " + reason
            elif stopping:
                run.message, run.stop_deadline = "正在停止", 0
                run.deadline = time.monotonic() + SCAN_IDLE_TIMEOUT
            elif not run.observed and run.stop_seq is None:
                run.message = "已确认，等待扫描"
                run.deadline = time.monotonic() + SCAN_IDLE_TIMEOUT
        if self.selected() is run:
            self.render()
        return True

    def handle_event(self, frame, rows=None, channels=4, times=None):
        if frame.node_id in (0, 65535):
            raise ValueError("四路扫描节点编号无效")
        if frame.kind == MULTI_EVT_SCAN_BEGIN:
            if len(frame.payload) not in (11, 12) or (len(frame.payload) == 12 and frame.payload[11] >= 4):
                raise ValueError("四路扫描开始帧长度错误")
            _, _, total, _, _, _ = struct.unpack_from("<HHHHBH", frame.payload)
            if not 2 <= total <= 255:
                raise ValueError("四路扫描点数错误")
        if frame.kind == MULTI_EVT_SCAN_END:
            if len(frame.payload) != 5:
                raise ValueError("四路扫描结束帧长度错误")
            reason, completed, restored = struct.unpack("<BHH", frame.payload)
        run = self.runs.get((frame.node_id, frame.scan_id))
        if run is None:
            run = Sweep(frame.node_id, frame.scan_id, channels=channels)
            self.add_run(run)
        if run.channels != channels:
            raise ValueError("扫描回报与通道数不符")
        run.observed = True
        if not run.closed:
            run.active = True
        if frame.kind == MULTI_EVT_SCAN_BEGIN:
            channel = frame.payload[11] if len(frame.payload) == 12 else None
            if run.start_seq is not None and run.channel != channel:
                raise ValueError("扫描回报通道与请求不符")
            run.channel = channel
            run.expected = total
        elif frame.kind == MULTI_EVT_SCAN_POINTS:
            for index, dac, *values in rows:
                if run.expected and index >= run.expected:
                    raise ValueError("四路扫描点索引超出范围")
                run.points.setdefault(index, (dac, *values))
                if times and index in times:
                    run.times.setdefault(index, times[index])
        else:
            run.active = False
            run.closed = True
            run.message = {0: "已完成", 1: "已停止", 2: "扫描异常"}.get(reason, f"扫描异常 0x{reason:02X}")
            if completed != len(run.points):
                run.message += f" · 设备完成 {completed} 点"
            run.restored = restored
        if run.active:
            run.message = "扫描中" if run.stop_seq is None else "正在停止"
            run.deadline = time.monotonic() + SCAN_IDLE_TIMEOUT
        if self.selected() is run:
            self.render()

    def disconnect_node(self, node=None):
        for setting in self.settings.values():
            if node is None or setting.node == node:
                setting.pending, setting.message = False, "连接中断"
        for run in self.runs.values():
            if not run.closed and (node is None or run.node == node):
                run.active, run.closed, run.message = False, True, "连接中断"
        self.render()

    def tick(self):
        now = time.monotonic()
        for setting in self.settings.values():
            if setting.pending and now >= setting.deadline:
                setting.pending, setting.message = False, "确认超时"
        for run in self.runs.values():
            if not run.active:
                continue
            if run.stop_deadline and now >= run.stop_deadline:
                run.stop_deadline, run.stop_seq, run.message = 0, None, "停止确认超时"
            if run.deadline and now >= run.deadline:
                run.active, run.message = False, "扫描反馈超时"
        if self.isVisible():
            self.refresh_nodes()
            self.render()

    def write_csv(self, path, all_runs=False):
        runs = self.runs.values() if all_runs else (self.selected(),)
        with open(path, "w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["node_id", "scan_id", "point", "dac", "adc_channel", "lockin", "lockin_centi",
                             "sampled_at_utc_ms", "sample_mono_ms", "sample_block_seq", "time_sync_id",
                             "sample_time_uncertainty_ms", "sample_time_state"])
            for run in runs:
                if run:
                    for index, (dac, *values) in sorted(run.points.items()):
                        for ch, centi in enumerate(values):
                            if run.channel is not None and ch != run.channel:
                                continue
                            stamp = run.times.get(index)
                            extra = ([stamp.utc_ms if stamp.valid else "", stamp.mono_ms, stamp.block_seq,
                                      stamp.sync_id, stamp.uncertainty_ms, stamp.state] if stamp else [""]*6)
                            writer.writerow([f"0x{run.node:04X}", run.scan_id, index, dac, ch, f"{centi/100:.2f}", centi] + extra)

    def export(self, *, all_runs=False):
        run = self.selected()
        if not all_runs and (not run or not run.points):
            return
        name = "四通道扫描.csv" if all_runs else f"DAC_{run.node:04X}_{run.scan_id:04X}.csv"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出扫描", name, "CSV (*.csv)")
        if path:
            try:
                self.write_csv(path, all_runs)
            except OSError as exc:
                QtWidgets.QMessageBox.warning(self, "导出失败", str(exc))

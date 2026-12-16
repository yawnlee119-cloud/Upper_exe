"""Shared controls for the TMR live waveform and single-shot board trigger."""
from PyQt5 import QtWidgets
from tmr_export import LiveExport

class AcquisitionBar(QtWidgets.QWidget):
    def __init__(self, parent, links, reset):
        super().__init__(parent)
        self.links, self.reset_view = links, reset
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.mode = QtWidgets.QComboBox()
        for title, key in (("连续波形 · 6.4 kS/s", "stream"), ("完整波形 · 8192 点", "full"), ("自动 · 优先峰谷", "auto"),
                           ("瞬态触发 · 单次", "trigger"), ("旧版预览 · 640 点", "fast")):
            self.mode.addItem(title, key)
        self.mode.setToolTip("默认连续传输等间隔实测点，完整波形单组保留 8192 点。自动模式在新版采集板上保留峰谷，旧版优先传输完整原始组。旧板快速预览含分段平均。")
        self.step = QtWidgets.QSpinBox()
        self.step.setRange(1, 4095)
        self.step.setValue(50)
        self.step.setPrefix("相邻跳变 ≥ ")
        self.step.setSuffix(" 码")
        self.step.setToolTip("任意极性，相邻 ADC 输出的绝对差。1 码约为 ADC 输入端 0.733 mV，板端按累加倍数换算。")
        self.arm = QtWidgets.QPushButton("开始等待")
        self.arm.clicked.connect(self.toggle)
        self.zoom = QtWidgets.QComboBox()
        for label, seconds in (("触发全窗 · 80 ms", .08), ("放大 · 10 ms", .01),
                               ("放大 · 2 ms", .002), ("放大 · 0.5 ms", .0005)):
            self.zoom.addItem(label, seconds)
        self.zoom.setToolTip("仅缩放触发点附近的时间轴，保留全部 8192 点。")
        self.hint = QtWidgets.QLabel()
        self.hint.setStyleSheet("color:#365778")
        self.hint.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        for w in (QtWidgets.QLabel("采集方式"), self.mode, self.step, self.arm, self.zoom):
            row.addWidget(w)
        row.addWidget(self.hint, 1)
        self.export = LiveExport(self, links, lambda: parent.duration.value())
        self.capacity = QtWidgets.QPushButton("历史容量…")
        self.capacity.setToolTip("磁场和电流共用的完整采集记录上限，不影响连续缓存和已导出的文件。")
        row.addWidget(self.export)
        row.addWidget(self.capacity)
        self.mode.currentIndexChanged.connect(self.changed)
        self.step.valueChanged.connect(self.sync)
        self.sync()

    @property
    def trigger(self):
        return self.mode.currentData() == "trigger"

    def limits(self, frame, left, right):
        if self.trigger and frame.trigger_step:
            half = self.zoom.currentData()/2
            return .04-half, .04+half
        return left, right

    def changed(self, *_):
        for link in self.links():
            link.change_strategy(self.mode.currentData())
        self.reset_view()
        self.sync()

    def toggle(self):
        links = self.links()
        if any(l.arm_step for l in links):
            for link in links:
                if link.arm_step:
                    link.disarm()
        else:
            self.reset_view()
            for link in links:
                link.arm(self.step.value())
        self.sync()

    def sync(self, *_):
        links = [l for l in self.links() if l.node is not None]
        active = sum(bool(l.arm_step) for l in links)
        ready = sum(bool(l.peak_capable and not l.adjusting and not l.pending) for l in links)
        self.export.setVisible(self.mode.currentData() == "stream")
        self.step.setVisible(self.trigger)
        self.arm.setVisible(self.trigger)
        self.zoom.setVisible(self.trigger)

        self.step.setEnabled(not active)
        self.arm.setEnabled(bool(active or ready))
        self.arm.setText("取消等待" if active else "再次等待" if any(
            l.latest and l.latest.trigger_step for l in links) else "开始等待")
        if self.trigger:
            done = sum(bool(l.latest and l.latest.trigger_step) for l in links)
            if active:
                text = f"等待或回传 {active} 块 · 已触发 {done} 块 · 触发点 40 ms · 校验后自动保存"
            elif done:
                text = f"已触发 {done} 块 · 第 4097 点为触发点 · 触发前后各 40 ms"
            elif ready:
                text = f"可用 {ready}/{len(links)} 块 · 双向跳变约 {self.step.value()*3000/4095:.2f} mV · 每板独立触发并保存"
            else:
                text = "等待支持触发的新版采集板 · 旧板无法回溯事件"
        elif self.mode.currentData() == "stream":
            text = "ADC 102.4 kS/s · 每 16 点传 1 点 · 接收点全量显示 · 采原始组时短暂停流"
        elif self.mode.currentData() == "full":
            text = "每组 80 ms · 全时长逐点绘制 · 组间断线 · 点「采集一组」保存"
        elif self.mode.currentData() == "fast":
            text = "新版每 0.25 ms 保留峰谷 · 旧固件已分段平均 · 仅用于预览"
        else:
            text = "新版每 0.25 ms 保留峰谷，位置近似 · 旧版请求 8192 点原始组"
        self.hint.setText(text)
        self.hint.setToolTip(text)

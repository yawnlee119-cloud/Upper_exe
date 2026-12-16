"""V2 magnetic waveform decoder, acquisition timeline and single-node display."""
import csv
import struct
from collections import deque
from dataclasses import dataclass
import numpy as np
from sensor_waveform_viewer import QtCore, QtWidgets, pg, SampleTime, TimeAxisItem
from time_windows import TimeWindowSelector
from plot_tools import PlotTools
from sensor_waveform_viewer import SelectionViewBox
from tmr_current import ADC_MAX, ADC_REFERENCE_MV, preview_voltages
DEVICE_INFO=0x96
MAGNETIC_WAVEFORM=0x97
ELECTRIC=1
MAGNETIC=2
WAVE_FLAG_BURST = 0x20


@dataclass(frozen=True)
class MagneticCalibration:
    zero: int
    gauss_per_mv: float
    offset_gauss: float

    def to_gauss(self, codes):
        return preview_voltages(codes) * self.gauss_per_mv + self.offset_gauss

    def adc4_to_gauss(self, codes):
        # The grouped raw mode transmits sums of four ADC conversions.
        return np.asarray(codes) * (self.gauss_per_adc_count / 4) + self.offset_gauss

    @property
    def gauss_per_adc_count(self):
        return ADC_REFERENCE_MV / ADC_MAX * self.gauss_per_mv

    def lockin_to_gauss(self, centi_counts):
        # The firmware has already normalized oversampling and removed DC.
        return np.asarray(centi_counts) * (abs(self.gauss_per_adc_count) / 100)


# DC calibrations at fixed SENS 0512, measured over 0–8 G on 2026-12-11.
MAGNETIC_CALIBRATIONS = {
    0xDC80: MagneticCalibration(256, 0.02323949316732255, -34.95558774661056),
    0xDC7A: MagneticCalibration(64, 0.021358074535467477, -24.498973518685357),
}


@dataclass
class WaveBlock:
    stamp: SampleTime
    rate: int
    first: int
    samples: object
    burst: bool = False

def decode_wave(frame):
    p=frame.payload
    if not frame.flags & 0x10 or len(p)<35:
        raise ValueError("磁场帧缺少采样时间")
    stamp=SampleTime(*struct.unpack_from("<QIIIIB",p))
    rate, first, fmt, count=struct.unpack_from("<IIBB",p,25)
    if rate!=8000 or fmt!=1 or not 1<=count<=96 or len(p)!=35+2*count or stamp.state>2:
        raise ValueError("磁场帧的采样率、格式或长度错误")
    return WaveBlock(stamp,rate,first,np.frombuffer(p,dtype="<u2",count=count,offset=35).copy(),
                     bool(frame.flags & WAVE_FLAG_BURST))

class MagneticPanel(QtWidgets.QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        layout=QtWidgets.QVBoxLayout(self)
        self.title=QtWidgets.QLabel("磁场 · 一对一 · 8000 Hz · 等待波形")
        layout.addWidget(self.title)
        row=QtWidgets.QHBoxLayout()
        self.hold=QtWidgets.QCheckBox("保留全部数据")
        self.pause=QtWidgets.QCheckBox("暂停显示")
        row.addWidget(self.pause)
        self.duration=TimeWindowSelector()
        self.sensitivity=QtWidgets.QDoubleSpinBox();self.sensitivity.setDecimals(8);self.sensitivity.setRange(-1e9,1e9);self.sensitivity.setValue(1)
        self.offset=QtWidgets.QDoubleSpinBox();self.offset.setDecimals(6);self.offset.setRange(-1e9,1e9)
        self.unit=QtWidgets.QComboBox();self.unit.addItems(["GS","T","A","kA"])
        self.export=QtWidgets.QPushButton("导出磁场 UTC CSV")
        self.clear=QtWidgets.QPushButton("清空磁场数据");self.clear.clicked.connect(self.reset)
        for item in [self.hold,QtWidgets.QLabel("显示时长"),self.duration,QtWidgets.QLabel("灵敏度"),self.sensitivity,QtWidgets.QLabel("偏置"),self.offset,self.unit,self.export,self.clear]: row.addWidget(item)
        layout.addLayout(row)
        self.plot=pg.PlotWidget(viewBox=SelectionViewBox(), axisItems={"bottom": TimeAxisItem("采样相对时间")})
        self.plot.setLabel("left","归一化采样值")
        self.plot.showGrid(x=True,y=True,alpha=.2)
        self.curve = self.plot.plot(pen=pg.mkPen("#22d3ee", width=1), autoDownsample=True,
                                    downsampleMethod="peak")
        self.analysis=PlotTools(self.plot,self,pause=self.pause)
        layout.addWidget(self.analysis);layout.addWidget(self.plot,1)
        self.stats=QtWidgets.QLabel();layout.addWidget(self.stats)
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.setInterval(40)
        self.reset()

    def set_calibrated_axis(self, calibrated):
        axis = self.plot.getAxis("left")
        title = "磁感应强度" if calibrated else "归一化采样值"
        if axis.labelText == title:
            return
        axis.enableAutoSIPrefix(not calibrated)
        axis.setLabel(title, units="G" if calibrated else "")
        for control in (self.sensitivity, self.offset, self.unit):
            control.setEnabled(not calibrated)

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)
    def reset(self):
        from tmr_live import Envelope
        self.envelope = Envelope()
        self.blocks=deque();self.node_id=None;self.origin=None;self.expected=None;self.last_raw=None;self.unwrapped=None
        self.received_samples=0;self.recovered_samples=0;self.gaps=0;self.capture_gaps=0;self.duplicates=0;self.dirty=True;self.session_pending=False
        self.rendered_settings = None
        if hasattr(self,"curve"):self.curve.setData([],[])
        if hasattr(self,"analysis"):self.analysis.reset()
        self.set_calibrated_axis(False)
        self.stats.clear()
    def append(self,node_id,block,*,history_seconds=None):
        if self.node_id is not None and node_id!=self.node_id:
            raise ValueError("磁场模式只接收一个节点")
        if self.session_pending:self.reset()
        raw=block.first
        if self.last_raw is None: index=raw
        else:
            delta=((raw-self.last_raw+0x80000000)&0xFFFFFFFF)-0x80000000
            if delta <= 0:
                self.duplicates += 1
                self.dirty = True
                return False
            index=self.unwrapped+delta
        new_burst = (block.burst and self.blocks and
                     block.stamp.block_seq != self.blocks[-1][1].stamp.block_seq)
        if self.expected is not None and index != self.expected and not new_burst:
            self.gaps += max(0, index - self.expected)
        elif self.expected is not None and new_burst:
            self.capture_gaps += max(0, index - self.expected)
        self.node_id=node_id;self.last_raw=raw;self.unwrapped=index
        self.expected=index+len(block.samples)
        if self.origin is None:self.origin=index
        self.envelope.add(index, block.samples)
        self.blocks.append((index,block));self.received_samples+=len(block.samples)
        if not self.hold.isChecked():
            seconds = self.duration.value() if history_seconds is None else history_seconds
            oldest=self.expected-max(96,int(seconds*block.rate))
            while len(self.blocks)>1 and self.blocks[0][0]+len(self.blocks[0][1].samples)<oldest:self.blocks.popleft()
        self.dirty=True
        return True
    def restore(self, node_id, index, block):
        """Insert a requested replay only into an actual open gap."""
        if node_id != self.node_id or self.session_pending or block.burst or not self.blocks:
            return False
        end = index + len(block.samples)
        for offset, (left, prior) in enumerate(reversed(self.blocks)):
            if left > index:
                continue
            position = len(self.blocks) - offset
            if (left + len(prior.samples) > index or position >= len(self.blocks) or
                    end > self.blocks[position][0] or self.gaps < len(block.samples)):
                return False
            self.blocks.insert(position, (index, block))
            self.envelope.add(index, block.samples)
            self.received_samples += len(block.samples)
            self.recovered_samples += len(block.samples)
            self.gaps -= len(block.samples)
            self.dirty = True
            return True
        return False

    def rolling_waveform(self, *, first=None, seconds=None):
        """Return the samples and time range for the receiver's rolling view."""
        if not self.blocks:
            return None
        rate = self.blocks[-1][1].rate
        right = self.expected
        seconds = self.duration.value() if seconds is None else seconds
        left = right - seconds * rate
        if seconds > 10 and not self.hold.isChecked():
            return self.envelope.window(self.origin, first or self.origin, right, seconds)
        visible = []
        for index, block in reversed(self.blocks):
            if index + len(block.samples) < left:
                break
            skip = max(0, (first or 0) - index, int(left) - index if seconds <= .08 else 0)
            if skip < len(block.samples):
                visible.append((index + skip, block.samples[skip:]))
        if not visible:
            return None
        xs, ys = [], []
        run = []
        start = end = visible[-1][0]
        for index, samples in reversed(visible):
            if index != end:
                xs.append(np.arange(start - self.origin, end - self.origin) / rate)
                ys.append(np.concatenate(run, dtype=float))
                xs.append(np.array([(index - self.origin) / rate]))
                ys.append(np.array([np.nan]))
                run.clear()
                start = index
            run.append(samples)
            end = index + len(samples)
        xs.append(np.arange(start - self.origin, end - self.origin) / rate)
        ys.append(np.concatenate(run, dtype=float))
        return (np.concatenate(xs), np.concatenate(ys),
                max(0, (left - self.origin) / rate), (right - self.origin) / rate)

    def refresh(self):
        if self.pause.isChecked():return
        settings = self.duration.value(), self.sensitivity.value(), self.offset.value(), self.unit.currentText()
        if not self.dirty and self.rendered_settings == settings:
            return
        seconds, sensitivity, offset, unit = settings
        window = self.rolling_waveform(seconds=seconds)
        if window is None:return
        x, y, left, right = window
        calibration = MAGNETIC_CALIBRATIONS.get(self.node_id)
        self.set_calibrated_axis(calibration is not None)
        if calibration is not None:
            y = calibration.to_gauss(y)
        trace_name = "磁场" if calibration is not None else "ADC 0"
        self.curve.setData(x,y,connect="finite")
        self.plot.setXRange(left,right,padding=0)
        self.analysis.set_traces({self.node_id: (f"0x{self.node_id:04X} · {trace_name}", self.curve)})
        if calibration is not None:
            y = y[(x >= left) & (x <= right)]
        values=y[np.isfinite(y)];mean=float(np.mean(values));pp=float(np.ptp(values));rms=float(np.sqrt(np.mean((values-mean)**2)))
        last=self.blocks[-1][1];state=last.stamp.state_text
        gaps_label = "组内缺失采样" if last.burst else "缺失采样"
        if calibration is not None:
            stats = f"窗口均值 {mean:.4f} G · 峰峰值 {pp:.4f} G · 去直流有效值 {rms:.4f} G"
        else:
            stats = (f"峰峰值 {pp:.2f} · 去直流有效值 {rms:.3f} · 换算峰峰值 {sensitivity*pp+offset:.4f} {unit}"
                     f" · 换算有效值 {sensitivity*rms+offset:.4f} {unit}")
        stats += f" · {gaps_label} {self.gaps} · 重复帧 {self.duplicates}"
        if self.recovered_samples:
            stats += f" · 串口补回 {self.recovered_samples} 点"
        if last.burst:
            stats += f" · 组间空档 {self.capture_gaps / last.rate:.3f} s"
        self.stats.setText(stats)
        utc=f"UTC {last.stamp.utc_ms}" if last.stamp.valid else "等待 UTC 授时"
        mode = "ADC4 预览 · 分组采样" if last.burst else "连续波形 · 一对一"
        settings_text = f" · 标定条件 SENS 0512 / ZERO {calibration.zero:04d}" if calibration is not None else ""
        self.title.setText(f"磁场 · {mode} · NodeId 0x{self.node_id:04X} · 8000 Hz{settings_text}"
                           f" · {state} · {utc} · 已收 {self.received_samples} 点")
        self.rendered_settings = settings
        self.dirty=False
    def write_csv(self,path):
        count=0
        calibration = MAGNETIC_CALIBRATIONS.get(self.node_id)
        sensitivity, offset = self.sensitivity.value(), self.offset.value()
        unit = "G" if calibration is not None else self.unit.currentText()
        with open(path,"w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f);w.writerow(["node_id","sensor_type","sample_index","elapsed_s","sampled_at_utc_us","sampled_at_utc_ms","sample_mono_ms","time_sync_id","sample_time_state","sample_time_uncertainty_ms","sample_rate_hz","sample","centered_sample","converted_value","unit"])
            for index,b in self.blocks:
                centered = b.samples.astype(int) - 32768
                converted = (calibration.to_gauss(b.samples) if calibration is not None else
                             sensitivity * centered + offset)
                for j, (value, centered_value, display_value) in enumerate(zip(b.samples, centered, converted)):
                    utc_us=b.stamp.utc_ms*1000+j*125 if b.stamp.valid else ""
                    w.writerow([f"0x{self.node_id:04X}", "magnetic", index+j, (index+j-self.origin)/b.rate,
                                utc_us, utc_us/1000 if utc_us!="" else "", b.stamp.mono_ms+j*.125,
                                b.stamp.sync_id, b.stamp.state, b.stamp.uncertainty_ms, b.rate,
                                int(value), int(centered_value), float(display_value), unit])
                    count+=1
        return count

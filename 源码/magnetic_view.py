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
DEVICE_INFO=0x96
MAGNETIC_WAVEFORM=0x97
ELECTRIC=1
MAGNETIC=2
WAVE_FLAG_BURST = 0x20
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
        self.plot.showGrid(x=True,y=True,alpha=.2);self.curve=self.plot.plot(pen=pg.mkPen("#22d3ee",width=1.3))
        self.analysis=PlotTools(self.plot,self,pause=self.pause)
        layout.addWidget(self.analysis);layout.addWidget(self.plot,1)
        self.stats=QtWidgets.QLabel();layout.addWidget(self.stats)
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(40)
        self.reset()
    def reset(self):
        self.blocks=deque();self.node_id=None;self.origin=None;self.expected=None;self.last_raw=None;self.unwrapped=None
        self.received_samples=0;self.recovered_samples=0;self.gaps=0;self.capture_gaps=0;self.duplicates=0;self.dirty=True;self.session_pending=False
        if hasattr(self,"curve"):self.curve.setData([],[])
        if hasattr(self,"analysis"):self.analysis.reset()
    def append(self,node_id,block):
        if self.node_id is not None and node_id!=self.node_id:
            raise ValueError("磁场模式只接收一个节点")
        if self.session_pending:self.reset()
        raw=block.first
        if self.last_raw is None: index=raw
        else:
            delta=((raw-self.last_raw+0x80000000)&0xFFFFFFFF)-0x80000000
            if delta<=0:self.duplicates+=1;return False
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
        self.blocks.append((index,block));self.received_samples+=len(block.samples)
        if not self.hold.isChecked():
            oldest=self.expected-max(96,int(self.duration.value()*block.rate))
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
            self.received_samples += len(block.samples)
            self.recovered_samples += len(block.samples)
            self.gaps -= len(block.samples)
            self.dirty = True
            return True
        return False

    def refresh(self):
        if not self.blocks or self.pause.isChecked():return
        # Controls can change without incoming frames.
        right=self.expected;left=right-self.duration.value()*8000
        xs=[];ys=[];previous=None
        visible=[]
        for item in reversed(self.blocks):
            if item[0]+len(item[1].samples)<left:break
            visible.append(item)
        for index,b in reversed(visible):
            if previous is not None and index!=previous:
                xs.append(np.array([(index-self.origin)/b.rate]));ys.append(np.array([np.nan]))
            xs.append((index+np.arange(len(b.samples))-self.origin)/b.rate);ys.append(b.samples.astype(float));previous=index+len(b.samples)
        if not xs:return
        x=np.concatenate(xs);y=np.concatenate(ys);self.curve.setData(x,y,connect="finite")
        self.plot.setXRange(max(0,(left-self.origin)/8000),(right-self.origin)/8000,padding=0)
        self.analysis.set_traces({self.node_id:(f"0x{self.node_id:04X} · ADC 0",self.curve)})
        values=y[np.isfinite(y)];mean=float(np.mean(values));pp=float(np.ptp(values));rms=float(np.sqrt(np.mean((values-mean)**2)))
        sensitivity=self.sensitivity.value();offset=self.offset.value();unit=self.unit.currentText()
        last=self.blocks[-1][1];state=last.stamp.state_text
        gaps_label = "组内缺失采样" if last.burst else "缺失采样"
        self.stats.setText(f"峰峰值 {pp:.2f} · 去直流有效值 {rms:.3f} · 换算峰峰值 {sensitivity*pp+offset:.4f} {unit} · 换算有效值 {sensitivity*rms+offset:.4f} {unit} · {gaps_label} {self.gaps} · 重复帧 {self.duplicates}")
        if self.recovered_samples:
            self.stats.setText(self.stats.text() + f" · 串口补回 {self.recovered_samples} 点")
        if last.burst:
            self.stats.setText(self.stats.text() + f" · 组间空档 {self.capture_gaps / last.rate:.3f} s")
        utc=f"UTC {last.stamp.utc_ms}" if last.stamp.valid else "等待 UTC 授时"
        mode = "ADC4 预览 · 分组采样" if last.burst else "连续波形 · 一对一"
        self.title.setText(f"磁场 · {mode} · NodeId 0x{self.node_id:04X} · 8000 Hz · {state} · {utc} · 已收 {self.received_samples} 点")
        self.dirty=False
    def write_csv(self,path):
        count=0
        with open(path,"w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f);w.writerow(["node_id","sensor_type","sample_index","elapsed_s","sampled_at_utc_us","sampled_at_utc_ms","sample_mono_ms","time_sync_id","sample_time_state","sample_time_uncertainty_ms","sample_rate_hz","sample","centered_sample","converted_value","unit"])
            for index,b in self.blocks:
                for j,value in enumerate(b.samples):
                    utc_us=b.stamp.utc_ms*1000+j*125 if b.stamp.valid else ""
                    w.writerow([f"0x{self.node_id:04X}","magnetic",index+j,(index+j-self.origin)/b.rate,utc_us,utc_us/1000 if utc_us!="" else "",b.stamp.mono_ms+j*.125,b.stamp.sync_id,b.stamp.state,b.stamp.uncertainty_ms,b.rate,int(value),int(value)-32768,self.sensitivity.value()*(int(value)-32768)+self.offset.value(),self.unit.currentText()]);count+=1
        return count

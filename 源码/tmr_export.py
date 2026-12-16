"""Frozen continuous windows, streamed to disk independently of live receiving."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from sensor_waveform_viewer import QtCore, QtWidgets
from tmr_current import ADC_REFERENCE_MV, ADC_MAX


@dataclass(frozen=True)
class Export:
    name: str
    parts: tuple
    count: int
    duration: float

    @classmethod
    def snapshot(cls, history, seconds):
        if not 0 < seconds <= 3600 or history.latest is None:
            raise ValueError("请选择 0 至 3600 秒内的有效时长并等待连续数据")
        node, field, sens = history.signature
        name = f"{node:04X}_{'field' if field else 'current'}_SENS{sens:04d}_{history.unit}"
        parts, left, _ = history.window(seconds)
        # Existing array prefixes never change. Pin only the selected blocks,
        # not the live history, while the worker is writing.
        spans = tuple((b, i, n, len(b.stamps)) for b,i,n in parts)
        count = sum(int(np.isfinite(b.y[i:n]).sum()) for b,i,n,_ in spans)
        return cls(name, spans, count, history.end/1000-left)

    def rows(self):
        for b,i,n,k in self.parts:
            for start, stop, mono, utc in b.stamps[:k]:
                first, end = max(start, i), min(stop, n)
                if first >= end:
                    continue
                offsets = np.arange(first-start, end-start, dtype=np.int64)*156250  # 1/6400 s in ns
                codes = b.codes[first:end]
                yield (b.x[first:end], mono*1000000+offsets,
                       utc*1000000+offsets if utc else np.zeros(len(codes), dtype=np.int64),
                       codes, codes*(ADC_REFERENCE_MV/(ADC_MAX*4)), b.y[first:end])


DTYPE = np.dtype([('time_s','<f8'), ('board_ns','<u8'), ('utc_ns','<u8'),
                  ('adc_code','<u2'), ('voltage_mV','<f8'), ('value','<f8')])


def write_points(stream, snapshot, binary):
    if binary:
        np.lib.format.write_array_header_2_0(stream, dict(descr=DTYPE.descr, fortran_order=False,
                                                         shape=(snapshot.count,)))
    else:
        stream.write(('time_s,board_ns,utc_ns,adc_code,voltage_mV,value_'+snapshot.name+'\n').encode())
    count = 0
    for row in snapshot.rows():
        count += len(row[0])
        if binary:
            data = np.empty(len(row[0]), dtype=DTYPE)
            for key, values in zip(DTYPE.names, row):
                data[key] = values
            stream.write(data.tobytes())
        else:
            stream.write(''.join('%.9f,%d,%d,%d,%.17g,%.17g\n' % item for item in zip(*row)).encode())
    if count != snapshot.count:
        raise ValueError("导出点数与快照不符")


def save_export(path, items):
    dest = Path(path)
    ext = dest.suffix.lower()
    if ext not in ('.csv','.zip','.npz') or not items or (ext == '.csv' and len(items) != 1):
        raise ValueError("单节点可用 CSV，多节点请选择 ZIP 或 NPZ")
    tmp = None
    try:
        with NamedTemporaryFile(dir=dest.parent, suffix='.tmp', delete=False) as file:
            tmp = Path(file.name)
            if ext == '.csv':
                write_points(file, items[0], False)
            else:
                binary = ext == '.npz'
                with ZipFile(file, 'w', compression=0 if binary else ZIP_DEFLATED, compresslevel=None if binary else 1) as archive:
                    for item in items:
                        with archive.open('node_'+item.name+('.npy' if binary else '.csv'), 'w', force_zip64=True) as out:
                            write_points(out, item, binary)
        tmp.replace(dest)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


class Result(QtCore.QObject):
    done = QtCore.pyqtSignal(str, str)


class SaveJob(QtCore.QRunnable):
    def __init__(self, path, items):
        super().__init__()
        self.path, self.items = path, items
        self.result = Result()

    def run(self):
        try:
            save_export(self.path, self.items)
            message = '\n'.join(f"{s.name}　{s.duration:.3f} 秒　{s.count:,} 点" for s in self.items)
            self.result.done.emit('', message + '\n' + self.path)
        except Exception as exc:
            self.result.done.emit(str(exc), '')


def freeze(feeds):
    from copy import copy
    histories = {}
    for node,h in feeds.items():
        frozen = copy(h)
        frozen.blocks = h.blocks.copy()
        frozen.blocks[-1] = copy(h.blocks[-1])
        frozen.blocks[-1].stamps = h.blocks[-1].stamps.copy()
        histories[node] = frozen
    return histories


class LiveExport(QtWidgets.QPushButton):
    def __init__(self, parent, links, duration):
        super().__init__("导出连续缓存…", parent)
        self.links, self.duration = links, duration
        self.clicked.connect(self.choose)
        self.setToolTip("导出最近 0.08 秒至 1 小时的全部连续接收点。以打开导出窗口的时刻为准。")

    def choose(self):
        feeds = {l.node:l.roll for l in self.links() if l.streaming and l.roll.latest is not None}
        if not feeds:
            QtWidgets.QMessageBox.information(self, "导出连续缓存", "请先接收连续波形。")
            return
        # Freeze the right edge before the user chooses a duration or directory.
        histories = freeze(feeds)
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("导出连续缓存")
        form = QtWidgets.QFormLayout(dialog)
        nodes = QtWidgets.QComboBox()
        if len(histories)>1:
            nodes.addItem("所有接收节点", None)
        for node,h in histories.items():
            nodes.addItem(f"0x{node:04X} · 可用 {min(3600,h.end/1000):.2f} 秒", node)
        form.addRow("节点",nodes)
        seconds = QtWidgets.QDoubleSpinBox()
        seconds.setRange(.08,3600)
        seconds.setSuffix(" 秒")
        seconds.setValue(self.duration())
        form.addRow("最近", seconds)
        presets = QtWidgets.QHBoxLayout()
        for label,sec in [('5 秒',5),('1 分钟',60),('10 分钟',600),('1 小时',3600)]:
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _, value=sec: seconds.setValue(value))
            presets.addWidget(button)
        form.addRow(presets)
        form.addRow(QtWidgets.QLabel("以打开此窗口时各节点的最后一个接收点为准。缓存不足时仅导出已有数据。\n"
                                     "6.4 kS/s · 包含 ADC 回传码、时间、电压和显示值。时间缺口不补点。\n"
                                     "长时段推荐 NPZ，ZIP 内每个节点一份 CSV。未授时的 UTC 记为 0。"))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save|QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if not dialog.exec_():
            return
        items = [Export.snapshot(h,seconds.value()) for n,h in histories.items()
                 if nodes.currentData() in (None, n)]
        title = '连续波形_'+datetime.now().strftime('%Y%m%d_%H%M%S')
        filters = ['NumPy 全量数据 (*.npz)','压缩 CSV (*.zip)']
        if len(items) == 1:
            filters.append('单节点 CSV (*.csv)')
        path, fmt = QtWidgets.QFileDialog.getSaveFileName(self, "保存连续接收点", title, ";;".join(filters))
        if not path:
            return
        if not Path(path).suffix and fmt:
            path += fmt.split('*')[-1].rstrip(')')
            if Path(path).exists():
                QtWidgets.QMessageBox.warning(self,"导出连续缓存","目标已存在，请重新选择文件名。")
                return
        self.job = SaveJob(path, items)
        self.job.result.done.connect(self.finished)
        self.setEnabled(False)
        self.setText("正在导出…")
        QtCore.QThreadPool.globalInstance().start(self.job)

    def finished(self, error, message):
        self.job = None
        self.setEnabled(True)
        self.setText("导出连续缓存…")
        if error:
            QtWidgets.QMessageBox.warning(self,"导出失败",error)
        else:
            QtWidgets.QMessageBox.information(self,"已导出连续缓存",message)

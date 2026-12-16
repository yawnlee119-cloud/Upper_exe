"""Shared point inspection and per-trace statistics, using original plot samples."""
import numpy as np
import weakref
from sensor_waveform_viewer import QtCore, QtWidgets, pg, TimeAxisItem


class PlotTools(QtWidgets.QWidget):
    def __init__(self, plot, parent=None, pause=None, time_axis=True, auto_y=None):
        super().__init__(parent)
        self.plot, self.pause, self.time_axis = plot, pause, time_axis
        self.traces = {}
        self.connected_curves = weakref.WeakSet()
        self.statistics = {}
        self.magnetic_waveform = False
        self.cursor_point = None
        bar = QtWidgets.QHBoxLayout(self)
        bar.setContentsMargins(0, 0, 0, 0)
        self.auto_y = auto_y or QtWidgets.QCheckBox("自动 Y 轴")
        self.auto_y.setChecked(True)
        self.region_button = QtWidgets.QCheckBox("区间")
        self.track = QtWidgets.QComboBox()
        self.track.setMaximumWidth(210)
        self.summary = QtWidgets.QLabel("点数 0")
        self.summary.setWordWrap(True)
        for widget in (self.auto_y, self.region_button, self.track):
            bar.addWidget(widget)
        bar.addWidget(self.summary, 1)
        self.region = pg.LinearRegionItem(brush=pg.mkBrush(59,130,246,40))
        self.region.hide()
        plot.addItem(self.region, ignoreBounds=True)
        self.cursor_v = pg.InfiniteLine(angle=90, pen=pg.mkPen("#fbbf24"))
        self.cursor_h = pg.InfiniteLine(angle=0, pen=pg.mkPen("#fbbf24"))
        self.cursor_text = pg.TextItem(color="#fde68a", anchor=(0,1))
        for item in (self.cursor_v, self.cursor_h, self.cursor_text):
            plot.addItem(item, ignoreBounds=True)
            item.hide()
        self.auto_y.toggled.connect(self.set_auto_y)
        self.region_button.toggled.connect(self.toggle_region)
        self.region.sigRegionChanged.connect(self.update_statistics)
        self.track.currentIndexChanged.connect(self.update_statistics)
        self.track.activated.connect(self.clear_cursor)
        vb = plot.getViewBox()
        vb.sigXRangeChanged.connect(self.update_statistics)
        vb.point_clicked.connect(self.pick)
        vb.range_selected.connect(self.select_range)
        if pause is not None:
            pause.toggled.connect(self.on_pause)
        self.set_auto_y(True)

    def on_pause(self, checked):
        self.plot.getViewBox().selection_enabled = checked or self.region_button.isChecked()

    def set_auto_y(self, checked):
        self.plot.enableAutoRange(axis=pg.ViewBox.YAxis, enable=checked)

    def set_traces(self, traces, preferred=None):
        """Map stable identity to (label, PlotDataItem), preserving the selected trace."""
        traces = {key: value for key, value in traces.items() if value[1].isVisible()}
        if list(traces) != list(self.traces) or any(self.traces[k][0] != v[0] for k, v in traces.items()):
            old = self.track.currentData()
            self.track.blockSignals(True)
            self.track.clear()
            for key, (name, _) in traces.items():
                self.track.addItem(name, key)
            self.track.setCurrentIndex(max(0, self.track.findData(old)))
            self.track.blockSignals(False)
            self.clear_cursor()
        self.traces = traces
        for _, curve in traces.values():
            if curve not in self.connected_curves:
                curve.sigPointsClicked.connect(self.pick_points)
                self.connected_curves.add(curve)
        if preferred in traces:
            self.track.setCurrentIndex(self.track.findData(preferred))
        self.update_statistics()

    def toggle_region(self, checked):
        if checked:
            if self.pause is not None:
                self.pause.setChecked(True)
            lo, hi = self.plot.viewRange()[0]
            self.region.setRegion((lo+(hi-lo)*.25, lo+(hi-lo)*.75))
        self.region.setVisible(checked)
        self.on_pause(bool(self.pause is not None and self.pause.isChecked()))
        self.update_statistics()

    def select_range(self, lo, hi):
        if self.pause is not None:
            self.pause.setChecked(True)
        self.region_button.setChecked(True)
        self.region.setRegion(sorted((lo,hi)))
        self.update_statistics()

    def coordinate_text(self, x):
        axis = self.plot.getAxis('bottom')
        if self.time_axis and isinstance(axis, TimeAxisItem):
            return axis.display_value(x) + ' ' + axis.labelUnits
        return f"{x:.6g}"

    @staticmethod
    def samples(curve):
        if curve.xData is None or curve.yData is None:
            return np.empty(0), np.empty(0)
        return np.asarray(curve.xData), np.asarray(curve.yData, dtype=float)

    def pick(self, x, y):
        xr, yr = self.plot.viewRange()
        dx, dy = max(xr[1]-xr[0], 1e-12), max(yr[1]-yr[0], 1e-12)
        best = None
        for key, (name, curve) in self.traces.items():
            visible = getattr(curve, "visible_samples", None)
            batches = visible(*xr) if visible else (self.samples(curve),)
            for xs, ys in batches:
                valid = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys) & (xs>=xr[0]) & (xs<=xr[1]))
                if not valid.size:
                    continue
                distances = ((xs[valid]-x)/dx)**2 + ((ys[valid]-y)/dy)**2
                j = int(np.argmin(distances)); idx = valid[j]
                item = (float(distances[j]), key, name, float(xs[idx]), float(ys[idx]))
                if best is None or item[0] < best[0]: best = item
        if best is None:
            self.clear_cursor()
            return
        _, key, name, px, py = best
        self.track.setCurrentIndex(self.track.findData(key))
        self.cursor_point = (key, px, py)
        self.cursor_v.setPos(px); self.cursor_h.setPos(py)
        self.cursor_text.setAnchor((1 if px > xr[0]+dx*.7 else 0, 0 if py > yr[0]+dy*.8 else 1))
        self.cursor_text.setText(f"{name}\n{'时间' if self.time_axis else 'DAC'} {self.coordinate_text(px)}\n值 {py:.9g}")
        self.cursor_text.setPos(px, py)
        for item in (self.cursor_v, self.cursor_h, self.cursor_text): item.show()

    def pick_points(self, _curve, points, _event=None):
        if points:
            point = points[0].pos()
            self.pick(point.x(), point.y())

    def clear_cursor(self, *_):
        self.cursor_point = None
        for item in (self.cursor_v, self.cursor_h, self.cursor_text): item.hide()

    def reset(self):
        self.region_button.setChecked(False)
        self.clear_cursor()
        self.set_traces({})

    def update_statistics(self, *_):
        entry = self.traces.get(self.track.currentData())
        self.statistics = {}
        if entry:
            lo, hi = self.region.getRegion() if self.region_button.isChecked() else self.plot.viewRange()[0]
            stats = getattr(entry[1], "window_statistics", None)
            if stats is not None and (result := stats(lo, hi)) is not None:
                self.statistics = result
            else:
                xs, ys = self.samples(entry[1])
                values = ys[np.isfinite(xs) & np.isfinite(ys) & (xs>=lo) & (xs<=hi)]
                if values.size:
                    mean = float(np.mean(values))
                    self.statistics = dict(count=int(values.size), mean=mean,
                        rms=float(np.sqrt(np.mean(values*values))), peak_to_peak=float(np.ptp(values)),
                        minimum=float(np.min(values)), maximum=float(np.max(values)))
                    if self.magnetic_waveform:
                        self.statistics["ac_rms"] = float(np.sqrt(np.mean((values - mean)**2)))
        s = self.statistics
        if s and getattr(self, "envelope", False):
            self.summary.setText(f"峰谷包络 · 最小 {s['minimum']:.6g} · 最大 {s['maximum']:.6g}")
            return
        if s and self.magnetic_waveform:
            scope = "区间" if self.region_button.isChecked() else "窗口"
            self.summary.setText(f"{scope} · 点数 {s['count']} · 直流均值 {s['mean']:.6g} G"
                                 f" · 交流有效值 {s['ac_rms']:.6g} G · 峰峰值 {s['peak_to_peak']:.6g} G")
            return
        self.summary.setText(("区间" if self.region_button.isChecked() else "窗口") +
            (f" · 点数 {s['count']} · 峰峰 {s['peak_to_peak']:.6g} · RMS {s['rms']:.6g} · 均值 {s['mean']:.6g} · 最小 {s['minimum']:.6g} · 最大 {s['maximum']:.6g}" if s else " · 点数 0"))

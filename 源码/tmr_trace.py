"""Full-resolution TMR traces. Cache painted pixels, never reduced samples."""
import math
import numpy as np
from PyQt5 import QtCore, QtGui
from sensor_waveform_viewer import pg
from tmr_rolling import samples


def statistics(parts, lo=-math.inf, hi=math.inf):
    rows = []
    for b, i, n in parts:
        if lo == -math.inf and hi == math.inf:
            row = b.statistics(i, n)
            if row:
                rows.append(row)
            continue
        if b.x[n-1] < lo or b.x[i] > hi:
            continue
        if b.x[i] < lo:
            i = int(b.x[:n].searchsorted(lo))
        if b.x[n-1] > hi:
            n = int(b.x[:n].searchsorted(hi, side="right"))
        row = b.statistics(i, n)
        if row:
            rows.append(row)
    if not rows:
        return {}
    count = sum(r[0] for r in rows)
    mean = sum(k*m for k,m,*_ in rows) / count
    variance = sum(ss + k*(m-mean)**2 for k,m,ss,_,_ in rows) / count
    low, high = min(r[3] for r in rows), max(r[4] for r in rows)
    return dict(count=count, mean=mean, rms=math.sqrt(variance + mean*mean),
                minimum=low, maximum=high, peak_to_peak=high-low, ac_rms=math.sqrt(variance))


def raster(x, y, width, height, color):
    """Rasterize every vertex and adjacent finite segment in device coordinates."""
    image = QtGui.QImage(width, height, QtGui.QImage.Format_ARGB32_Premultiplied)
    image.fill(0)
    finite = np.isfinite(y)
    col = np.floor(x).astype(np.int32)
    row = np.floor(np.where(finite, y, -1)).clip(-1, height).astype(np.int32)
    connected = finite[:-1] & finite[1:]
    same = col[:-1] == col[1:]
    vertical = connected & same
    # Each vertical stroke contributes +1 at entry and -1 after exit.
    # Scan-convert all overlapping strokes without looping over their pixels.
    # Missing intervals do not contribute any stroke, even in a single column.
    stride = height + 3  # include a stop slot after the bottom clip row
    pos = col * stride + row + 1
    a, b = pos[:-1][vertical], pos[1:][vertical]
    size = width * stride
    coverage = np.bincount(np.minimum(a, b), minlength=size)
    coverage -= np.bincount(np.maximum(a, b)+1, minlength=size)
    mask = np.cumsum(coverage.reshape(width, stride), axis=1)[:,1:height+1].T > 0
    visible = finite & (row >= 0) & (row < height)
    mask[row[visible], col[visible]] = True
    ptr = image.bits()
    ptr.setsize(image.byteCount())
    np.frombuffer(ptr, dtype=np.uint32).reshape(height, width)[mask] = color.rgba()
    # The ordinary Qt line rasterizer handles every non-vertical segment.
    cross = np.flatnonzero(connected & ~same)
    if cross.size:
        edges = np.column_stack((cross, cross+1)).ravel()
        painter = QtGui.QPainter(image)
        try:
            painter.setPen(color)
            polygon = pg.functions.arrayToQPolygonF(x[edges], y[edges])
            painter.drawLines(polygon)
        finally:
            painter.end()
    return image


class TraceLayer(pg.GraphicsObject):
    """Each cached image covers one immutable slice at a particular zoom."""
    def __init__(self, parent):
        super().__init__()
        self.setParentItem(parent)
        self.parts = []
        self.cache = {}
        self.bounds = QtCore.QRectF()
        self.stats = {}

    def assign(self, parts):
        self.prepareGeometryChange()
        self.parts = parts
        self.stats = statistics(parts)
        self.bounds = QtCore.QRectF()
        if parts:
            first, i, _ = parts[0]
            last, _, n = parts[-1]
            self.bounds = QtCore.QRectF(first.x[i], self.stats['minimum'],
                                       last.x[n-1]-first.x[i], max(1e-10, self.stats['peak_to_peak']))
        else:
            self.cache.clear()
        self.update()

    def boundingRect(self):
        return self.bounds

    def paint(self, painter, option, widget=None):
        if not self.parts:
            return
        tr = painter.worldTransform()
        sx, sy = tr.m11(), tr.m22()
        vb = self.parentItem().getViewBox()
        if not vb or sx <= 0 or sy == 0:
            return
        (left, right), (bottom, top) = vb.viewRange()
        color = self.parentItem().opts['pen'].color()
        # A small pan of the auto Y axis changes only screen placement.
        # Anchor the cached pixels in data space and cover the extra margin.
        # Never stretch an old raster across a change in axis scale.
        sy = float(f"{sy:.12g}")
        height = math.ceil(round(abs(sy)*(top-bottom), 7))+66
        if not hasattr(self, "tile_top") or abs(self.tile_top-top)*abs(sy)>31:
            self.tile_top = top
        top = self.tile_top
        scale = (round(sx, 8), sy, top, height, color.rgba())
        cache = {}
        painter.save()
        painter.setPen(pg.mkPen(color, width=1))
        previous = None
        try:
            for block, i, n in self.parts:
                # Grouped blocks always start with a gap. A cached block can
                # be painted without expanding any of its ADC codes again.
                grouped = getattr(block, "grouped", False)
                key = (block, i, n, scale)
                if grouped and key in self.cache:
                    origin, image = self.cache[key]
                    cache[key] = origin, image
                    painter.save()
                    painter.resetTransform()
                    painter.drawImage(QtCore.QPointF(origin+tr.dx(), tr.map(QtCore.QPointF(0, top)).y()-33), image)
                    painter.restore()
                    previous = None
                    continue
                x, y = block.x[i:n], block.y[i:n]
                if x[-1] < left:
                    previous = x[-1], y[-1]
                    continue
                if previous and np.isfinite(y[0]):
                    painter.drawLine(QtCore.QPointF(*previous), QtCore.QPointF(x[0], y[0]))
                if x[0] > right:
                    break
                previous = x[-1], y[-1]
                # Zoomed detail uses native vector paths, clipped to the viewport.
                if (sx > 1600 or height > 8192 or (x[-1]-x[0])*sx > 8192
                        or (x[-1]-x[0])*sx*height > 4_000_000):
                    start = max(0, int(x.searchsorted(left))-1)
                    end = int(x.searchsorted(right))+1
                    painter.drawPath(pg.functions.arrayToQPath(x[start:end], y[start:end], connect='finite'))
                    continue
                origin = math.floor(x[0]*sx)
                width = math.floor(x[-1]*sx)-origin+2
                if not grouped:
                    key = (block, i, n, origin, scale)
                image = self.cache.get(key)
                if image is None:
                    image = raster(x*sx-origin, (y-top)*sy+33, width, height, color)
                cache[key] = (origin, image) if grouped else image
                painter.save()
                painter.resetTransform()
                painter.drawImage(QtCore.QPointF(origin+tr.dx(), tr.map(QtCore.QPointF(0, top)).y()-33), image)
                painter.restore()
        finally:
            painter.restore()
        self.cache = cache


class PointCurve(pg.PlotDataItem):
    """Expose full xData/yData for inspection without rebuilding them at 25 Hz."""
    layer = None

    def __init__(self, plot, pen):
        super().__init__(pen=pen, autoDownsample=False, downsample=1)
        self.layer = TraceLayer(self)
        plot.addItem(self)

    def setData(self, *args, **kwargs):
        if self.layer is not None and self.layer.parts:
            self.layer.assign([])
        super().setData(*args, **kwargs)

    def show_stream(self, history, seconds):
        parts, left, right = history.window(seconds)
        if sum(n-i for _,i,n in parts) <= 96000:
            self.setData(samples(parts, 'x'), samples(parts, 'y'), connect='finite',
                         autoDownsample=False, downsample=1)
        else:
            if not self.layer.parts:
                super().setData([], [])
            self.layer.assign(parts)
            self.informViewBoundsChanged()
            self.sigPlotChanged.emit(self)
        return left, right

    @property
    def xData(self):
        return samples(self.layer.parts, 'x') if self.layer and self.layer.parts else super().xData

    @property
    def yData(self):
        return samples(self.layer.parts, 'y') if self.layer and self.layer.parts else super().yData

    def getData(self):
        if self.layer and self.layer.parts:
            return self.xData, self.yData
        return super().getData()

    def dataBounds(self, ax, frac=1., orthoRange=None):
        if self.layer and self.layer.parts:
            r = self.layer.bounds
            return (r.top(), r.bottom()) if ax else (r.left(), r.right())
        return super().dataBounds(ax, frac, orthoRange)

    def window_statistics(self, lo, hi):
        if self.layer and self.layer.parts:
            if lo <= self.layer.bounds.left()+1e-10 and hi >= self.layer.bounds.right()-1e-10:
                return self.layer.stats
            return statistics(self.layer.parts, lo, hi)
        return None

    def visible_samples(self, left, right):
        """Inspect even an hour of data without allocating full-window copies."""
        if not self.layer.parts:
            if self.xData is not None:
                yield self.xData, self.yData
            return
        for block, i, n in self.layer.parts:
            if block.x[n-1] >= left and block.x[i] <= right:
                yield block.x[i:n], block.y[i:n]

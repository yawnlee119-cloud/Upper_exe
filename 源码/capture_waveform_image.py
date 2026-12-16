"""Render a captured waveform to PNG without opening a plot window."""

import numpy as np
from PyQt5 import QtCore, QtGui


def draw_samples(painter, chart, samples, low, high):
    scale = chart.height() / (high - low)
    left, bottom = chart.left(), chart.bottom()
    columns = int(chart.width())
    if len(samples) <= columns:
        xs = left + np.arange(len(samples)) * chart.width() / len(samples)
        ys = bottom - (samples - low) * scale
        painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in zip(xs, ys)]))
        return

    # Preserve the extremes in each image column. CSV retains the original samples.
    starts = np.arange(columns) * len(samples) // columns
    ends = np.append(starts[1:] - 1, len(samples) - 1)
    xs = left + np.arange(columns) + 0.5
    min_y = bottom - (np.minimum.reduceat(samples, starts) - low) * scale
    max_y = bottom - (np.maximum.reduceat(samples, starts) - low) * scale
    first_y = bottom - (samples[starts] - low) * scale
    last_y = bottom - (samples[ends] - low) * scale
    spans = [QtCore.QLineF(x, y1, x, y2) for x, y1, y2 in zip(xs, min_y, max_y)]
    joins = [QtCore.QLineF(x1, y1, x2, y2)
             for x1, y1, x2, y2 in zip(xs[:-1], last_y[:-1], xs[1:], first_y[1:])]
    painter.save()
    try:
        painter.setRenderHint(QtGui.QPainter.Antialiasing, False)
        painter.drawLines(spans)
        painter.drawLines(joins)
    finally:
        painter.restore()


def waveform_png(samples, rate, axis_label, title, subtitle):
    width, height = 1200, 540
    chart = QtCore.QRectF(115, 96, width - 153, height - 184)
    left, right, top, bottom = chart.left(), chart.right(), chart.top(), chart.bottom()
    duration_ms = len(samples) * 1000 / rate
    minimum, maximum = float(np.min(samples)), float(np.max(samples))
    spread = maximum - minimum
    padding = spread * 0.06 if spread else max(abs(minimum) * 0.05, 0.001)
    low, high = minimum - padding, maximum + padding

    image = QtGui.QImage(width, height, QtGui.QImage.Format_RGB32)
    image.fill(QtGui.QColor("#ffffff"))
    painter = QtGui.QPainter(image)
    try:
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
        ink = QtGui.QColor("#0f172a")
        grid = QtGui.QColor("#dce5ef")
        labels = QtGui.QFont("Microsoft YaHei")
        labels.setPixelSize(15)

        heading = QtGui.QFont(labels)
        heading.setPixelSize(23)
        heading.setBold(True)
        painter.setFont(heading)
        painter.setPen(ink)
        painter.drawText(QtCore.QPointF(left, 39), title)
        painter.setFont(labels)
        painter.setPen(QtGui.QColor("#475569"))
        painter.drawText(QtCore.QPointF(left, 67), subtitle)
        painter.fillRect(chart, QtGui.QColor("#f8fafc"))

        for part in np.linspace(0, 1, 9):
            x = left + chart.width() * part
            painter.setPen(grid)
            painter.drawLine(QtCore.QPointF(x, top), QtCore.QPointF(x, bottom))
            painter.setPen(ink)
            painter.drawText(QtCore.QRectF(x - 40, bottom + 7, 80, 25), QtCore.Qt.AlignCenter,
                             f"{duration_ms * part:g}")
        for part in np.linspace(0, 1, 6):
            y = bottom - chart.height() * part
            painter.setPen(grid)
            painter.drawLine(QtCore.QPointF(left, y), QtCore.QPointF(right, y))
            painter.setPen(ink)
            painter.drawText(QtCore.QRectF(28, y - 12, left - 38, 24),
                             QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                             f"{low + (high - low) * part:.6g}")

        painter.setPen(QtGui.QColor("#94a3b8"))
        painter.drawRect(chart)
        painter.setPen(QtGui.QPen(QtGui.QColor("#0369a1"), 1))
        draw_samples(painter, chart, samples, low, high)

        painter.setPen(ink)
        painter.drawText(QtCore.QRectF(left, bottom + 38, chart.width(), 27), QtCore.Qt.AlignCenter,
                         "组内时间（ms）")
        painter.translate(27, chart.center().y())
        painter.rotate(-90)
        painter.drawText(QtCore.QRectF(-chart.height() / 2, -18, chart.height(), 24),
                         QtCore.Qt.AlignCenter, axis_label)
    finally:
        painter.end()

    buffer = QtCore.QBuffer()
    buffer.open(QtCore.QIODevice.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise OSError("波形 PNG 生成失败")
    return bytes(buffer.data())

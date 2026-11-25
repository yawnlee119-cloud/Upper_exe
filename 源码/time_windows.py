"""Shared display-window presets, stored in seconds."""
from PyQt5 import QtCore, QtWidgets


WINDOW_PRESETS = (
    ("1 s", 1), ("2 s", 2), ("5 s", 5), ("10 s", 10), ("30 s", 30),
    ("1 min", 60), ("5 min", 300), ("10 min", 600), ("30 min", 1800),
    ("1 h", 3600), ("5 h", 18000), ("10 h", 36000),
)


def configure_window_combo(combo):
    combo.setEditable(False)
    combo.clear()
    for label, seconds in WINDOW_PRESETS:
        combo.addItem(label, seconds)
    combo.setCurrentIndex(1)


class TimeWindowSelector(QtWidgets.QComboBox):
    valueChanged = QtCore.pyqtSignal(float)

    def __init__(self):
        super().__init__()
        configure_window_combo(self)
        self.currentIndexChanged.connect(lambda: self.valueChanged.emit(self.value()))

    def value(self):
        return float(self.currentData())

    def setValue(self, seconds):
        index = self.findData(seconds)
        if index < 0:
            raise ValueError("Unknown display-window preset")
        self.setCurrentIndex(index)

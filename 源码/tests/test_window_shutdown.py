"""Exercise the actual Qt event loop and application exit in separate processes."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


class WindowShutdown(unittest.TestCase):
    def test_close_and_reset_then_close(self):
        for resets, finish in ((0, "close"), (1, "close"), (3, "close"), (1, "quit")):
            with self.subTest(resets=resets, finish=finish):
                result = subprocess.run(
                    [sys.executable, "-B", __file__, "--exercise", str(resets), finish],
                    env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
                    capture_output=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))


def exercise(resets, finish):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from PyQt5 import sip
    from utc_delivery import DeliveryWindow, QtCore, QtWidgets, main
    from test_dc_channel_controls import MemoryPort

    windows, ports = [], []
    original_show = DeliveryWindow.show

    def show(window):
        original_show(window)
        windows.append(window)
        port = MemoryPort()
        ports.append(port)
        window.worker.port = port
        window.on_serial_state(True, "模拟串口")
        window.time_button.click()
        window.dac_scan.show()
        window.debug_log_window.show()
        action = window.session_reset_button.click if len(windows) <= resets else (
            window.close if finish == "close" else QtWidgets.QApplication.quit)
        QtCore.QTimer.singleShot(30, action)

    sys.argv = sys.argv[:1]
    with patch.object(DeliveryWindow, "show", show):
        try:
            main()
        except SystemExit as exc:
            assert exc.code == 0, exc.code
    assert len(windows) == resets + 1
    assert all(port.closed for port in ports)
    assert all(sip.isdeleted(window) for window in windows)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--exercise"]:
        exercise(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()

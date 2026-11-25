"""Replay real link-state transitions through the delivery UI without hardware."""
import os
from pathlib import Path
import struct
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sensor_waveform_viewer import QtWidgets, multi_encode
from utc_delivery import DeliveryWindow


class ConnectionLoggingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.window = DeliveryWindow()
        self.window.plot_timer.stop()
        self.events = []
        self.window.log_event = lambda level, category, message, *args: self.events.append((level, category, message))

    def tearDown(self):
        self.window.close()
        self.app.processEvents()

    def link(self, state, reason=0, stage=1, gatt_error=0):
        payload = struct.pack("<BB6sBBBHBBB", state, int(state != 0),
                              bytes.fromhex("05bb27e18000"), reason, stage, gatt_error,
                              251 if stage == 6 else 23, 1, 5, 4)
        packet = multi_encode(0xA1, 0xBB05, payload=payload)
        for offset in range(0, len(packet), 7):
            self.window.on_bytes(packet[offset:offset+7])
        return self.events[-1]

    def test_two_initial_failures_then_ready_follow_real_log_sequence(self):
        for attempt in range(2):
            level, category, message = self.link(2)
            self.assertEqual((level, category), ("发现", "link"))
            self.assertIn("蓝牙链路初始化中", message)
            self.assertNotIn("已连接", message)
            self.assertFalse(self.window.multi_nodes[0xBB05].online)
            level, category, message = self.link(0, 0x3E)
            self.assertEqual((level, category), ("警告", "link"))
            self.assertIn("建链失败，自动重试", message)
            self.assertIn("HCI 0x3E", message)
            self.assertIn("05:BB:27:E1:80:00", message)
            self.assertIn("ATT MTU 协商", message)
            self.assertFalse(self.window.multi_nodes[0xBB05].online)
        for stage in range(1,6):
            self.link(2, stage=stage)
        level, category, message = self.link(1, stage=6)
        self.assertEqual((level, category), ("连接", "link"))
        self.assertIn("GATT 服务已就绪；ATT MTU=251", message)
        self.assertTrue(self.window.multi_nodes[0xBB05].online)
        self.assertEqual(len([e for e in self.events if e[0] == "警告"]), 2)

    def test_loss_after_ready_remains_error_even_with_same_hci_code(self):
        self.link(1, stage=6)
        level, _, message = self.link(0, 0x3E, stage=6)
        self.assertEqual(level, "错误")
        self.assertIn("蓝牙连接已断开", message)
        self.assertNotIn("建链失败", message)
        self.assertFalse(self.window.multi_nodes[0xBB05].online)

    def test_manual_release_remains_informational(self):
        self.link(2)
        self.window.multi_release_pending[0xBB05] = 17
        level, _, message = self.link(0, 0x3E)
        self.assertEqual(level, "信息")
        self.assertIn("位置已释放，30 s 后有空位时自动重连", message)
        self.assertNotIn("建链失败", message)
        self.assertNotIn(0xBB05, self.window.multi_release_pending)

    def test_other_gatt_or_hci_errors_are_not_hidden_as_initial_retries(self):
        for reason, error in ((0x16,0xE6), (0x3E,0xE6), (0x08,0)):
            with self.subTest(reason=reason, error=error):
                self.link(2)
                level, _, message = self.link(0, reason, gatt_error=error)
                self.assertEqual(level, "错误")
                self.assertNotIn("建链失败", message)
                if error:
                    self.assertIn("错误 0xE6", message)

    def test_reconnect_attempt_uses_current_attempt_not_historical_ready(self):
        self.link(1, stage=6)
        self.link(0, 0x08, stage=6)
        self.link(2)
        level, _, message = self.link(0, 0x3E)
        self.assertEqual(level, "警告")
        self.assertIn("建链失败，自动重试", message)


if __name__ == "__main__":
    unittest.main()

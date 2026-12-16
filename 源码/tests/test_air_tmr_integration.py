"""Regression checks for upstream mode 09 and the TMR workspace sharing one window."""
import csv
from pathlib import Path
import struct
import tempfile
import unittest

from air_status import WIRE
from mode_view import decode_info, decode_measurements
from sensor_waveform_viewer import MultiFrameParser, QtWidgets, multi_encode
from test_seven_modes import wire
from utc_delivery import DeliveryWindow


class AirTmrIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.w = w = DeliveryWindow()
        w.request_write.disconnect(w.worker.write)
        w.pc_time_write.disconnect(w.worker.write_pc_time)
        w.show()
        self.app.processEvents()

    def tearDown(self):
        self.w.close()
        self.app.processEvents()

    def test_mode09_four_nodes_csv_and_switching(self):
        w = self.w
        w.ac_mode.click()
        w.submode_box.setCurrentIndex(w.submode_box.findData(9))
        p = w.mode_panel
        expected = {}
        for n in range(0x3101, 0x3105):
            expected[n] = [0, 32768, 65535, n]
            w.on_bytes(multi_encode(0x96, n, payload=struct.pack("<BBBBIBB", 2, 1, 2, 1, 8000, 9, 1)))
            w.on_bytes(wire(9, node=n, values=expected[n]))
        p.refresh()
        self.assertEqual(set(p.curves), {(n, 9, 0) for n in expected})
        self.assertEqual(p.plot.getAxis("left").labelText, "折算波形码")
        self.assertIn("32768", w.data_note.text())
        for btn in (w.mag_mode, w.current_mode):
            btn.click()
            self.assertTrue(w.in_tmr_workspace())
            self.assertTrue(w.data_note.isHidden())
            self.assertEqual(w.tmr_current_panel.acquisition.mode.currentData(), "stream")
        w.ac_mode.click()
        self.assertEqual(w.submode_box.currentData(), 9)
        self.assertIn("8 kHz", w.data_note.text())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mode09.csv"
            p.write_csv(path)
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 16)
        for n, codes in expected.items():
            samples = [r for r in rows if int(r["node_id"], 16) == n]
            self.assertEqual([int(r["adc_raw"]) for r in samples], codes)
            self.assertTrue(all((r["mode_id"], r["adc_channel"], r["adc_rate_hz"]) == ("9","0","8000") for r in samples))

    def test_mode09_rejects_invalid_metadata_and_flags(self):
        for rate, channels, tail in [(6400,1,b""), (8000,2,b""), (8000,1,b"\x00")]:
            with self.assertRaises(ValueError):
                decode_info(struct.pack("<BBBBIBB", 2, 1, 2, 1, rate, 9, channels) + tail)
        with self.assertRaises(ValueError):
            decode_measurements(MultiFrameParser().feed(wire(9, flags=0x30))[0])

    def test_air_packet_keeps_mixed_tmr_node_selection(self):
        w = self.w
        w.mag_mode.click()
        w.on_serial_state(True, "test")
        w.tmr_wireless_timer.stop()
        for n in (0xDC80, 0xE9F9):
            w.on_bytes(wire(7, node=n))
        m = w.tmr_multi_view
        m.update_nodes([0xDC80, 0xE9F9])
        m.set_field(0xE9F9, False)
        links = dict(m.links)
        payload = WIRE.pack(1,1,1,1,6,5,2000000,312,3,0,2,1)
        w.on_bytes(multi_encode(0xa4, 0, scan_id=0, payload=payload))
        self.assertIs(w.content_stack.currentWidget(), m)
        self.assertEqual(links, m.links)
        self.assertTrue(m.links[0xDC80].field)
        self.assertFalse(m.links[0xE9F9].field)
        self.assertEqual(set(w.multi_nodes), set(links))
        self.assertTrue(w.data_note.isHidden())
        self.assertIn("已连接", w.air_status.text())
        self.assertTrue(w.auto_pc_time)

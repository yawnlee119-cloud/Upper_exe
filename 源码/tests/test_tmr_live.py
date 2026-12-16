"""Regression checks for both receiver transports and the unified TMR workspace."""
import csv
from dataclasses import replace
from pathlib import Path
import struct
import tempfile
import time
import unittest
import numpy as np

from sensor_waveform_viewer import QtWidgets, FRAME_HEADER, FRAME_TRAILER, SampleTime, multi_encode
from magnetic_view import WaveBlock, MAGNETIC_CALIBRATIONS
from tmr_live import Envelope, GroupHistory, group_values
from tmr_current_view import record_voltage
from capture_history import CaptureHistory
from tmr_wireless import (CAPTURE, META, RAW_CAPTURE, REPLY, STATUS, WAVE, Snapshot, TmrWirelessLink)
from utc_delivery import DeliveryWindow
from test_seven_modes import wire


class LiveTransport(unittest.TestCase):
    def test_hour_envelope_keeps_peaks_and_marks_incomplete_columns(self):
        e = Envelope()
        e.add(0, np.array([100, 65000] * 40))
        e.add(160, np.arange(80))
        x, y, _, _ = e.window(0, 0, 240, 30)
        self.assertTrue(np.isnan(y).any())
        self.assertEqual(np.nanmax(y), 65000)
        e.add(80, np.arange(80))
        self.assertFalse(np.isnan(e.window(0, 0, 240, 30)[1]).any())
        e.add(3600*8000, np.array([2, 60000] * 40))
        x, y, left, right = e.window(0, 0, 3600*8000+80, 3600)
        self.assertEqual(right-left, 3600)
        self.assertLess(len(x), 16010)
        self.assertEqual(np.nanmax(y), 60000)

    def test_group_time_is_from_sensor_and_wraps_without_splicing(self):
        h = GroupHistory()
        stamp = SampleTime(0, 0xffffff00, 1, 0, 0, 0)
        frame = Snapshot(stamp, 512, 1450., 4., np.arange(640)+30000, 1.)
        h.append(frame, 0xDC7A, True)
        later = replace(frame, stamp=replace(stamp, mono_ms=244), received_at=80.)
        h.append(later, 0xDC7A, True)
        h.append(later, 0xDC7A, True)
        x, y, _, _ = h.render(1.)
        self.assertEqual(len(y), 1281)
        self.assertTrue(np.isnan(y[640]))
        self.assertAlmostEqual(x[641], .5)
        self.assertEqual(len(h.render(.08)[1]), 640)
        h.append(replace(later, sens=32), 0xDC7A, True)
        self.assertEqual(h.unit, "mV")
        self.assertEqual(len(h.recent), 1)

    def test_raw_field_is_preserved_across_restart(self):
        stamp = SampleTime(0, 300, 1, 0, 0, 0)
        frame = Snapshot(stamp, 512, 1500., 2., np.arange(8192, dtype=np.uint16), 1., 4)
        record = record_voltage("0xDC80", frame, field=True)
        with tempfile.TemporaryDirectory() as d:
            CaptureHistory(d).add("multi", record)
            restored = CaptureHistory(d).entries[0][1]
            values, unit = restored.field_values()
            self.assertEqual(unit, "G")
            self.assertTrue(restored.field)
            np.testing.assert_allclose(values, MAGNETIC_CALIBRATIONS[0xDC80].adc4_to_gauss(frame.codes))
        self.assertEqual(group_values(frame, 0xE9F9, True)[1], "mV")
        self.assertEqual(group_values(frame, 0xE9F9, False)[1], "A")

    def test_preview_is_light_until_a_record_is_requested(self):
        sent = []
        link = TmrWirelessLink(lambda *a: sent.append(a), preview_only=True, raw_chunk_size=12)
        link.bind(0xDC7A)
        link.supported = True
        link.field = True
        link.actual_sens = 512
        link.tick(1.)
        self.assertEqual(sent[-1][-1], bytes([CAPTURE, 255]))
        link.pending = None
        link.want_raw = True
        link.tick(2.)
        self.assertEqual(sent[-1][-1], bytes([RAW_CAPTURE, 0, 12]))


class LiveWorkspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.w = DeliveryWindow()
        self.w.request_write.disconnect(self.w.worker.write)
        self.w.show()
        self.w.mag_mode.click()
        self.app.processEvents()

    def tearDown(self):
        self.w.close()
        self.app.processEvents()

    def test_controls_and_original_big_endian_reassembly(self):
        w = self.w
        p = w.tmr_current_panel
        for view in (p, w.tmr_multi_view):
            self.assertEqual([view.duration.itemData(i) for i in range(view.duration.count())],
                             [.08, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600])
        w.receiver_type.setCurrentIndex(1)
        self.assertEqual(w.baud_combo.currentText(), "460800")
        w.on_serial_state(True, "mock")
        self.assertFalse(w.tmr_wireless_timer.isActive())
        self.assertFalse(w.pc_time_timer.isActive())
        frame = FRAME_HEADER + np.arange(120, dtype=">u2").tobytes() + FRAME_TRAILER
        data = b"bad" + frame * 6
        for i in range(0, len(data), 17):
            w.on_bytes(data[i:i+17])
        p.duration.setValue(.08)
        p.refresh()
        self.assertEqual(w.parser.valid_frames, 6)
        self.assertEqual(len(p.curve.yData), 640)
        np.testing.assert_array_equal(p.curve.yData[-120:], np.arange(120))
        self.assertFalse(p.capture.isEnabled())
        self.assertEqual(w.parser.discarded_bytes, 3)

    def test_online_status_recovers_after_empty_scan(self):
        m = self.w.tmr_multi_view
        m.update_nodes([])
        m.redraw()
        self.assertEqual(m.status.full_text, "等待采集板重新上线")
        m.update_nodes([0xdc80, 0xe9f9])
        m.redraw()
        self.assertEqual(m.status.full_text, "在线 2 块 · 已收波形 0 块")
        m.status.setText("正在等待指令确认")
        m.redraw()
        self.assertEqual(m.status.full_text, "正在等待指令确认")

    def test_mixed_two_nodes_no_cross_talk_and_pause(self):
        mode = self.w.tmr_multi_view.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))  # legacy preview fixture
        w = self.w
        w.on_serial_state(True, "mock")
        w.tmr_wireless_timer.stop()
        nodes = [0xDC7A, 0xE9F9]
        for n in nodes:
            w.on_bytes(wire(7, node=n))
        m = w.tmr_multi_view
        self.assertIs(w.content_stack.currentWidget(), m)
        m.update_nodes(nodes)
        m.change_field(1, False)
        now = time.monotonic()
        m.tick(now)
        for n, sens in zip(nodes, [512, 32]):
            l = m.links[n]
            w.on_bytes(multi_encode(REPLY, n, scan_id=l.pending.ident, seq=0,
                                    payload=struct.pack("<BBH", STATUS, 0x61, sens)))
        m.tick(now+.1)
        for j in [0, 1]:
            if j:
                m.paused.setChecked(True)
                m.tick(now+.6)
            for k in reversed(range(8)):
                for n in nodes:
                    l = m.links[n]
                    self.assertEqual(l.pending.payload[0], CAPTURE)
                    header = META.pack(0, 100+j*500, 1+j, 0, 0, 0, l.actual_sens, 4, 8192*8192,
                                       (8192**2 + 400**2)*8192)
                    y = np.array([32000+100*j, 34000]*40, dtype="<u2")
                    w.on_bytes(multi_encode(WAVE, n, scan_id=l.pending.ident, seq=k, payload=header+y.tobytes()))
            m.redraw()
            if not j:
                old = m.plots[0][1].yData.copy()
        np.testing.assert_array_equal(m.plots[0][1].yData, old)
        self.assertEqual(m.histories[nodes[0]].unit, "G")
        self.assertEqual(m.histories[nodes[1]].unit, "mA")
        m.paused.setChecked(False)
        m.duration.setValue(1)
        self.assertTrue(np.isnan(m.plots[0][1].yData[640]))
        self.assertEqual(len(m.history), 0)
        m.capture_windows()
        m.tick(now+1.1)
        self.assertTrue(all(l.pending.payload[0] == RAW_CAPTURE for l in m.links.values()))

    def test_range_report_does_not_clip_first_packet(self):
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))  # legacy preview fixture
        from test_magnetic_profile import packet
        w = self.w
        w.on_serial_state(True, "mock")
        w.tmr_wireless_timer.stop()
        p = w.tmr_current_panel
        w.on_bytes(packet(node=0xDC7A))
        w.on_bytes(packet(first=96, node=0xDC7A, seq=2))
        p.accept_range(0xDC7A, b"TMR range start=0 count=192 sens=512")
        p.refresh(force=True)
        self.assertEqual(len(p.curve.yData), 192)
        self.assertEqual(p.analysis.track.currentText(), "磁场")

    def test_missing_samples_are_exported_as_index_gaps(self):
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))  # legacy preview fixture
        p = self.w.tmr_current_panel
        for first in [0, 96, 512, 608]:
            stamp = SampleTime(0, first//8, 1, 0, 0, 0)
            p.magnetic.append(0xDC7A, WaveBlock(stamp, 8000, first, np.arange(96)+30000))
        p.accept_range(0xDC7A, b"TMR range start=0 count=704 sens=512")
        p.refresh()
        self.assertEqual(p.magnetic.gaps, 320)
        self.assertEqual(np.isnan(p.curve.yData).sum(), 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"wave.csv"
            p.write_preview_csv(path)
            with path.open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 384)
            self.assertEqual(rows[192]["gap_before"], "320")
            self.assertEqual(rows[0]["unit"], "G")

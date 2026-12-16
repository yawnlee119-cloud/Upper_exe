"""Exercise the V2 probe, physical sampling units and end-to-end trigger controls."""
import csv
import io
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from sensor_waveform_viewer import QtWidgets, MultiFrameParser, multi_encode
from capture_history import CaptureHistory
from utc_delivery import DeliveryWindow
from tmr_current_view import write_wave_csv
from test_magnetic_profile import packet
from test_seven_modes import wire
from test_tmr_lossless import encode
from tmr_wireless import META, STATUS, RAW_WAVE, RAW_CAPTURE, REPLY, RAW_POINTS, RAW_PARTS


def send_reply(w, link, op, result, sens):
    w.on_bytes(multi_encode(REPLY, link.node, scan_id=link.pending.ident, seq=0,
                            payload=struct.pack("<BBH", op, result, sens)))


def send_raw(w, link, center=True, stamp=1000):
    codes = np.full(8192, 8100, dtype="<u2")
    codes[4096 if center else 4097] = 15000
    codes[4098] = 3200
    data = codes.astype(np.int64)
    meta = META.pack(0, stamp, 12, 0, 0, 0, link.actual_sens, 4, int(data.sum()), int(data@data))
    for i in range(RAW_PARTS):
        w.on_bytes(multi_encode(RAW_WAVE, link.node, scan_id=link.pending.ident, seq=i,
                               payload=meta if not i else codes[(i-1)*RAW_POINTS:i*RAW_POINTS].tobytes()))
    return codes


class TriggerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.w = w = DeliveryWindow()
        w.request_write.disconnect(w.worker.write)
        self.sent = []
        w.request_write.connect(self.sent.append)
        w.show()
        w.mag_mode.click()
        self.app.processEvents()
        w.on_serial_state(True, "mock")
        w.tmr_wireless_timer.stop()
        self.p = w.tmr_current_panel
        # The trigger and grouped redraw fixtures exercise full raw transfers.
        self.mode("full")
        self.mode("full", w.tmr_multi_view)

    def tearDown(self):
        self.w.close()
        self.app.processEvents()

    def start(self, caps=0x61):
        w = self.w
        w.on_bytes(packet(node=0xDC7A))
        w.poll_tmr_wireless()
        link = self.p.wireless
        probe = MultiFrameParser().feed(self.sent[-1])[0]
        self.assertEqual(probe.seq, 0x544D)
        send_reply(w, link, STATUS, caps, 512)
        return link

    def mode(self, name, panel=None):
        bar = (panel or self.p).acquisition
        bar.mode.setCurrentIndex(bar.mode.findData(name))
        return bar

    def packed_group(self, link, number, codes=None):
        if codes is None:
            codes = np.tile(np.arange(16, dtype="<u2") + 8100 + number, 512)
        link.next_capture = 0
        link.tick(time.monotonic())
        self.assertEqual(link.pending.payload[0], RAW_CAPTURE)
        data = encode(codes, 4, False)
        words = codes.astype(np.int64)
        meta = META.pack(0, 1000 + 350*number, 1+number, 0, 0, 0, 512, 0xa4,
                         int(words.sum()), int(words@words))
        parts = [meta] + [data[i:i+232] for i in range(0, len(data), 232)]
        self.assertEqual(len(parts), 19)
        self.w.on_bytes(b"".join(multi_encode(RAW_WAVE, link.node, scan_id=link.pending.ident,
                                               seq=i, payload=part) for i, part in enumerate(parts)))
        np.testing.assert_array_equal(link.latest.codes, codes)

    def check_single_refresh(self, link):
        p = self.p
        p.duration.setValue(5)
        p.refresh_rate.setCurrentIndex(p.refresh_rate.findData(5000))
        self.assertTrue(p.timer.isActive())
        self.assertEqual(p.timer.interval(), 5000)
        self.packed_group(link, 0)
        first = p.curve.yData.copy()
        shown = p.export_record()
        self.assertEqual(len(first), 8192)
        p.periodic.setChecked(True)
        for number in range(1, 14):
            self.packed_group(link, number)
        self.assertEqual(len(link.history.recent), 14)
        self.assertTrue(p.record_windows)
        self.assertIsNot(p.record_windows[-1].raw_snapshot, shown.raw_snapshot)
        self.assertIs(p.export_record(), shown)
        p.periodic.setChecked(False)
        np.testing.assert_array_equal(p.curve.yData, first)
        p.timer.timeout.emit()
        self.assertEqual(np.isfinite(p.curve.yData).sum(), 114688)
        self.assertEqual(np.isnan(p.curve.yData).sum(), 13)
        self.assertAlmostEqual(p.curve.xData[8193], .35)
        p.pause.setChecked(True)
        frozen = p.curve.yData.copy()
        self.packed_group(link, 14)
        p.timer.timeout.emit()
        np.testing.assert_array_equal(p.curve.yData, frozen)
        p.pause.setChecked(False)
        self.assertEqual(np.isfinite(p.curve.yData).sum(), 15*8192)
        p.duration.setValue(.08)
        self.assertEqual(len(p.curve.yData), 8192)
        for ms in (1000, 2000, 40):
            p.refresh_rate.setCurrentIndex(p.refresh_rate.findData(ms))
            self.assertEqual(p.timer.interval(), ms)

    def test_single_refresh_direct_06_field(self):
        self.check_single_refresh(self.start())

    def test_single_refresh_shared_07_current(self):
        self.w.current_mode.click()
        self.w.on_bytes(wire(7, node=0xE9F9))
        self.w.poll_tmr_wireless()
        self.w.tmr_workspace_mode.setCurrentIndex(0)
        self.w.request_tmr_workspace(0)
        link = self.p.wireless
        self.assertIs(link, self.w.tmr_multi_view.links[0xE9F9])
        send_reply(self.w, link, STATUS, 0x61, 512)
        self.check_single_refresh(link)

    def test_both_nodes_repaint_even_when_frame_addresses_are_reused(self):
        w, m = self.w, self.w.tmr_multi_view
        nodes = (0xDC80, 0xE9F9)
        for node in nodes:
            w.on_bytes(wire(7, node=node))
        w.poll_tmr_wireless()
        m.set_field(nodes[0], True)
        m.set_field(nodes[1], False)
        m.duration.setValue(5)
        m.refresh_rate.setCurrentIndex(m.refresh_rate.findData(5000))
        for node in nodes:
            send_reply(w, m.links[node], STATUS, 0x61, 512)
        with patch("tmr_multi_view.id", return_value=1, create=True):
            for number in range(3):
                for node in nodes:
                    self.packed_group(m.links[node], number)
            for _, curve in m.plots[:2]:
                self.assertEqual(np.isfinite(curve.yData).sum(), 8192)
            m.tick(m.next_paint + .01)
            for _, curve in m.plots[:2]:
                self.assertEqual(np.isfinite(curve.yData).sum(), 3*8192)

    def test_single_trigger_lease_marker_store_and_csv(self):
        link = self.start()
        p, w = self.p, self.w
        bar = self.mode("trigger")
        bar.arm.click()
        w.poll_tmr_wireless()
        first = MultiFrameParser().feed(self.sent[-1])[0]
        self.assertEqual(first.seq, 0x8000 | 50)
        send_reply(w,link,RAW_CAPTURE,0x62,512)
        link.tick(link.pending.deadline+.001)
        heartbeat = MultiFrameParser().feed(self.sent[-1])[0]
        self.assertEqual((heartbeat.scan_id,heartbeat.seq),(first.scan_id,first.seq))
        codes = send_raw(w,link)
        p.refresh(force=True)
        self.assertEqual(len(p.record_windows),1)
        self.assertEqual(len(p.curve.yData),8192)
        self.assertAlmostEqual(p.curve.xData[4096],.04)
        bar.zoom.setCurrentIndex(3)
        np.testing.assert_allclose(p.plot.viewRange()[0],[.03975,.04025])
        self.assertEqual(len(p.curve.yData),8192)
        r=p.record_windows[0]
        np.testing.assert_array_equal(r.raw_snapshot.codes,codes)
        self.assertEqual(r.raw_snapshot.trigger_step,50)
        self.assertEqual(link.arm_step,0)
        w.poll_tmr_wireless()
        self.assertIsNone(link.pending)
        with tempfile.TemporaryDirectory() as d:
            CaptureHistory(d).add("single", r)
            restored = CaptureHistory(d).entries[0][1]
            buf=io.StringIO()
            write_wave_csv(buf, restored)
            rows=list(csv.DictReader(buf.getvalue().splitlines()))
            self.assertEqual(len(rows),8192)
            self.assertEqual(float(rows[4096]["trigger_relative_us"]),0)
            self.assertEqual(int(rows[4096]["adc_code"]),15000)

    def test_cancel_and_invalid_center_never_record(self):
        link = self.start()
        bar = self.mode("trigger")
        bar.arm.click()
        self.w.poll_tmr_wireless()
        bar.arm.click()
        self.assertIsNone(link.pending)
        self.assertEqual(MultiFrameParser().feed(self.sent[-1])[0].payload,bytes([7,0,0]))
        bar.arm.click()
        self.w.poll_tmr_wireless()
        send_raw(self.w,link,False)
        self.assertIsNone(link.latest)
        self.assertIn("中心点",link.message)
        self.assertFalse(self.p.record_windows)

    def test_legacy_auto_uses_full_raw_and_trigger_is_disabled(self):
        link = self.start(0)
        self.w.poll_tmr_wireless()
        self.assertEqual(link.pending.payload[0],RAW_CAPTURE)
        send_raw(self.w,link)
        self.p.refresh(force=True)
        self.assertEqual(len(self.p.curve.yData),8192)
        self.assertEqual(len(self.p.record_windows),0)
        self.assertTrue(self.p.export.isEnabled())
        bar = self.mode("trigger")
        self.assertFalse(bar.arm.isEnabled())
        self.w.poll_tmr_wireless()
        self.assertIsNone(link.pending)

    def test_both_nodes_independent_trigger_and_no_smoothing(self):
        w = self.w
        nodes=[0xDC7A,0xE9F9]
        for node in nodes:
            w.on_bytes(wire(7,node=node))
        m=w.tmr_multi_view
        m.update_nodes(nodes)
        m.change_field(1,False)
        m.tick(time.monotonic())
        for node,sens in zip(nodes,[512,32]):
            send_reply(w,m.links[node],STATUS,0x61,sens)
        bar=self.mode("trigger",m)
        bar.arm.click()
        m.tick(time.monotonic())
        for node in nodes:
            self.assertEqual(m.links[node].pending.trigger_step,50)
            send_raw(w,m.links[node])
        m.redraw()
        self.assertEqual(len(m.history),2)
        self.assertEqual(m.histories[nodes[0]].unit,"G")
        record=m.history[1]
        np.testing.assert_allclose(m.plots[1][1].yData,record.reading.analysis_ma)
        self.assertEqual(np.argmax(record.reading.wave_ma),4096)
        self.assertEqual(np.argmin(record.reading.wave_ma),4098)
        self.assertEqual(len(record.reading.wave_ma),8192)
        self.assertAlmostEqual(np.ptp(record.reading.wave_ma),record.reading.peak_to_peak_ma)

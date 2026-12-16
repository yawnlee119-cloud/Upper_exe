from dataclasses import replace
from datetime import datetime, timezone
import csv, os, struct, sys, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import sensor_waveform_viewer as v
from capture_history import CaptureHistory
from utc_delivery import DeliveryWindow
from magnetic_view import decode_wave
from tmr_current import FULL_WINDOW, measure_snapshot
from tmr_current_view import VOLTAGE_AXIS, RecordedWindow, record_voltage, write_capture_batch
from tmr_wireless import (CAPTURE, COMMAND, META, POT, RAW_CAPTURE, RAW_PARTS, RAW_POINTS,
                          RAW_WAVE, REPLY, SET_SENS, STATUS, WAVE, Request, Snapshot)
UTC=1794268800000

def packet(first=0,count=96,node=0x2345,state=1,seq=1,kind=0x97,block=None,flags=0x10,value_step=1):
    block = first//320+1 if block is None else block
    payload=struct.pack("<QIIIIBIIBB",UTC+first//8,1000+first//8,block,7,110,state,8000,first,1,count)
    payload+=struct.pack("<"+"H"*count,*[32768+i*value_step for i in range(count)])
    return v.multi_encode(kind,node,flags=flags,seq=seq,payload=payload)

class MagneticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=v.QtWidgets.QApplication.instance() or v.QtWidgets.QApplication([])
    def setUp(self):
        self.w = DeliveryWindow()
        self.w.plot_timer.stop()
        self.w.magnetic_panel.timer.stop()
        # Fixture replies use the simulated transport without a physical serial port.
        self.w.request_write.disconnect(self.w.worker.write)
    def tearDown(self):self.w.close();self.app.processEvents()
    def feed(self,p):
        for i in range(0,len(p),7):self.w.on_bytes(p[i:i+7])

    def test_capture_history_survives_reconnect_reset_and_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            store = CaptureHistory(folder)
            window = DeliveryWindow(store)
            codes = v.np.arange(FULL_WINDOW, dtype="<u2") % 32 + 8000
            raw = Snapshot(v.SampleTime(UTC, 123, 1, 1, 10, 1), 512,
                           1468.0, 2.0, codes, 5.0, 4)
            single = record_voltage("0xDC80", raw)
            reading = measure_snapshot(replace(raw, sens=32), node=0xDC80)
            multi = RecordedWindow("0xDC80", single.clock, reading, replace(raw, sens=32))
            try:
                with patch("capture_history.time.time_ns", return_value=1):
                    window.tmr_current_panel.add_record(single)
                    self.assertTrue(window.tmr_multi_view.add_record(multi))
                window.on_serial_state(True, "mock receiver")
                window.on_serial_state(False, "mock receiver")
                window.on_serial_state(True, "mock receiver")
                self.assertEqual(len(window.tmr_batch_records), 2)
                window.reset_session()
                window = self.app.delivery_window
                self.assertEqual(window.tmr_current_panel.records.rowCount(), 1)
                self.assertEqual(window.tmr_multi_view.table.rowCount(), 1)
            finally:
                window.close()
                self.app.processEvents()

            reopened = DeliveryWindow(CaptureHistory(folder))
            try:
                self.assertEqual(len(list(Path(folder).glob("采集-*.npz"))), 2)
                self.assertEqual(reopened.tmr_current_panel.records.rowCount(), 1)
                self.assertEqual(reopened.tmr_multi_view.table.rowCount(), 1)
                self.assertTrue(reopened.tmr_current_panel.batch_export.isEnabled())
                restored_single, restored_multi = reopened.tmr_batch_records
                self.assertEqual(restored_single.clock, single.clock)
                self.assertEqual(restored_single.raw_snapshot.stamp, raw.stamp)
                v.np.testing.assert_array_equal(restored_single.raw_snapshot.codes, codes)
                v.np.testing.assert_array_equal(restored_multi.reading.analysis_ma, reading.analysis_ma)
                v.np.testing.assert_array_equal(restored_multi.harmonics(), multi.harmonics())
            finally:
                reopened.close()
                self.app.processEvents()

    def test_clear_current_history_leaves_exports_and_starts_a_new_history(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            store = CaptureHistory(directory)
            window = DeliveryWindow(store)
            single, multi = window.tmr_current_panel, window.tmr_multi_view
            raw = Snapshot(v.SampleTime(UTC, 123, 1, 1, 10, 1), 512, 1468.0, 2.0,
                           v.np.full(FULL_WINDOW, 8000, dtype="<u2"), 5.0, 4)
            record = record_voltage("0xE9F9", raw)
            export = directory / "实验.zip"
            export.write_bytes(b"completed export")
            dialog = v.QtWidgets.QMessageBox
            try:
                single.add_record(record)
                multi.add_record(record)
                single.periodic.setChecked(True)
                multi.periodic.setChecked(True)
                pending = Request(1, bytes([RAW_CAPTURE, 0, 1]), 1)
                single.wireless.pending = pending
                with patch.object(dialog, "question", return_value=dialog.Cancel):
                    single.clear_capture.click()
                self.assertEqual(len(store.entries), 2)
                self.assertTrue(single.periodic.isChecked())
                with patch.object(dialog, "question", return_value=dialog.Yes):
                    multi.clear_capture.click()
                self.assertTrue(pending.record_discarded)
                self.assertFalse(single.periodic.isChecked())
                self.assertFalse(multi.periodic.isChecked())
                self.assertEqual(single.records.rowCount() + multi.table.rowCount(), 0)
                self.assertFalse(single.batch_export.isEnabled())
                self.assertFalse(multi.clear_capture.isEnabled())
                self.assertFalse(CaptureHistory(directory).entries)
                self.assertFalse(list(directory.glob("采集-*.npz")))
                self.assertEqual(export.read_bytes(), b"completed export")
                single.add_record(record)
                self.assertEqual(len(CaptureHistory(directory).entries), 1)
            finally:
                window.close()
                self.app.processEvents()

    def test_e9f9_wide_calibration_restores_raw_history_and_exports_current(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            store = CaptureHistory(directory)
            codes = v.np.rint(8190 + 711 * v.np.sin(2 * v.np.pi * v.np.arange(FULL_WINDOW) / 2048)).astype("<u2")
            raw = Snapshot(v.SampleTime(UTC, 123, 1, 1, 10, 1), 512, 1500.0, 92.09, codes, 5.0, 4)
            store.add("single", record_voltage("0xE9F9 · 蓝牙整组", raw))
            window = DeliveryWindow(CaptureHistory(directory))
            try:
                single = window.tmr_current_panel
                single.records.selectRow(0)
                single.show_record_details()
                self.assertEqual(single.records.item(0, 3).text(), "2.968 A")
                self.assertEqual(single.record_plot.getAxis("left").labelText, "交流电流（A）")
                record = window.tmr_batch_records[0]
                v.np.testing.assert_array_equal(codes, record.raw_snapshot.codes)
                destination = directory / "采集.zip"
                write_capture_batch(destination, [record])
                with ZipFile(destination) as archive:
                    rows = list(csv.DictReader(archive.read("waveforms/000001.csv").decode("utf-8-sig").splitlines()))
                    harmonics = list(csv.DictReader(archive.read("harmonics.csv").decode("utf-8-sig").splitlines()))
                    self.assertEqual(len(rows), 8192)
                    self.assertEqual(rows[0]["window_voltage_rms_mv"], "92.090000")
                    self.assertAlmostEqual(float(rows[0]["window_rms_ma"]), 2968.3402225, places=5)
                    self.assertEqual(rows[0]["current_calibration"], "TMR2103 大电流")
                    self.assertEqual(len(harmonics), 20)
            finally:
                window.close()
                self.app.processEvents()

    def test_auto_type_and_waveform(self):
        info=bytes([1,2,2,1])+struct.pack("<I",8000)
        self.feed(v.multi_encode(0x96,0x2345,payload=info));self.feed(packet())
        self.assertEqual(self.w.profile_type,2);self.assertIs(self.w.content_stack.currentWidget(), self.w.tmr_current_panel)
        self.assertTrue(self.w.tmr_current_panel.field)
        self.assertEqual(self.w.total_samples,96);self.assertEqual(self.w.multi_nodes[0x2345].sample_time.utc_ms,UTC)
        self.w.magnetic_panel.refresh();x,y=self.w.magnetic_panel.curve.getData()
        self.assertEqual(len(x),96);self.assertAlmostEqual(x[1]-x[0],.000125);self.assertEqual(int(y[-1]),32863)
    def test_utc_csv(self):
        self.feed(packet())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"wave.csv";self.assertEqual(self.w.magnetic_panel.write_csv(p),96)
            with p.open(encoding="utf-8-sig") as source: rows=list(csv.DictReader(source))
        self.assertEqual(int(rows[1]["sampled_at_utc_us"])-int(rows[0]["sampled_at_utc_us"]),125)
        self.assertEqual(rows[0]["time_sync_id"],"7");self.assertEqual(rows[0]["sensor_type"],"magnetic")

    def test_calibrated_magnetic_nodes_use_gauss_in_waveform_mean_and_csv(self):
        panel = self.w.magnetic_panel
        for node, slope, offset, zero in (
            (0xDC80, 0.0010640793574781388, -34.95558774661056, "0256"),
            (0xDC7A, 0.0009779338157265328, -24.498973518685357, "0064"),
        ):
            with self.subTest(node=node):
                panel.reset()
                self.feed(packet(node=node))
                panel.refresh()
                codes = v.np.arange(32768, 32864)
                expected = codes * slope + offset
                self.assertEqual(panel.plot.getAxis("left").labelUnits, "G")
                v.np.testing.assert_allclose(panel.curve.yData, expected)
                self.assertAlmostEqual(panel.analysis.statistics["mean"], float(expected.mean()))
                self.assertIn(f"窗口均值 {expected.mean():.4f} G", panel.stats.text())
                self.assertIn(f"SENS 0512 / ZERO {zero}", panel.title.text())
                self.assertFalse(panel.sensitivity.isEnabled())
                v.np.testing.assert_array_equal(panel.rolling_waveform()[1], codes)
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "magnetic.csv"
                    self.assertEqual(panel.write_csv(path), len(codes))
                    with path.open(encoding="utf-8-sig", newline="") as stream:
                        rows = list(csv.DictReader(stream))
                self.assertEqual([int(row["sample"]) for row in rows], codes.tolist())
                self.assertTrue(all(row["unit"] == "G" for row in rows))
                v.np.testing.assert_allclose([float(row["converted_value"]) for row in rows], expected)
        panel.reset()
        self.feed(packet())
        panel.refresh()
        self.assertEqual(panel.plot.getAxis("left").labelText, "归一化采样值")
        self.assertTrue(panel.sensitivity.isEnabled())

    def test_no_utc_still_streams(self):
        self.feed(packet(state=0));self.assertEqual(self.w.total_samples,96)
        self.assertFalse(self.w.multi_nodes[0x2345].sample_time.valid)
    def test_duplicate_and_missing_samples(self):
        self.feed(packet());self.feed(packet());self.feed(packet(192,seq=3))
        self.assertEqual(self.w.total_samples,192);self.assertEqual(self.w.magnetic_panel.gaps,96)
        self.assertEqual(self.w.magnetic_panel.duplicates,1)
    def test_tmr_uses_shared_stream_and_requires_new_range_after_reconnect(self):
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))  # legacy preview fixture
        for i in range(8):
            self.feed(packet(i * 96, seq=i + 1))
        panel = self.w.tmr_current_panel
        self.w.current_mode.click()
        panel.set_live_connected(True)
        panel.refresh()
        self.assertIsNone(panel.reading)
        self.assertIsNone(panel.curve.yData)
        self.assertIn("mA", panel.plot.getAxis("left").labelText)
        self.assertFalse(panel.export.isEnabled())
        self.assertEqual(panel.timer.interval(), 40)
        panel.refresh_rate.setCurrentIndex(panel.refresh_rate.findData(1000))
        self.assertEqual(panel.timer.interval(), 1000)
        self.assertFalse(panel.analysis.auto_y.isChecked())
        panel.gain.setCurrentIndex(panel.gain.findData(32))
        for frame in range(5):
            for i in range(8 + frame * 7, 15 + frame * 7):
                self.feed(packet(i * 96, seq=i + 1, value_step=frame + 1))
            panel.refresh()
            if frame < 4:
                self.assertIsNone(panel.reading.average_ma)
            if frame == 0:
                initial_y = panel.plot.viewRange()[1]
            else:
                self.assertEqual(panel.plot.viewRange()[1], initial_y)
        self.assertEqual(panel.reading.sens, 32)
        self.assertEqual(len(panel.curve.yData), 640)
        self.assertIn("mA", panel.plot.getAxis("left").labelText)
        self.assertIsNotNone(panel.reading.average_ma)
        self.assertEqual(self.w.magnetic_panel.received_samples, 43 * 96)
        panel.refit_y()
        self.assertGreater(panel.plot.viewRange()[1][1], initial_y[1])
        self.w.magnetic_panel.session_pending = True
        self.feed(packet())
        panel.refresh()
        self.assertIsNone(panel.gain.currentData())
        self.assertIsNone(panel.reading)

    def test_uncalibrated_stream_waits_for_current_range(self):
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))  # legacy preview fixture
        self.w.current_mode.click()
        self.feed(packet())
        self.feed(packet(192, seq=3))
        panel = self.w.tmr_current_panel
        panel.set_live_connected(True)
        self.assertIsNone(panel.curve.yData)
        self.assertIn("等待采集板确认电流量程", panel.metrics.full_text)
        self.assertIsNone(panel.reading)

    def test_serial_commands_use_original_text_and_preserve_replies(self):
        panel = self.w.tmr_current_panel
        commands = panel.serial_commands
        sent = []
        commands.write.connect(sent.append)
        commands.on_serial_state(True, "COM12 @ 115200")
        self.assertEqual(sent, [b"STATUS\r\n"])
        commands.on_bytes(b"STATUS run=0 sens=")
        commands.on_bytes(b"32\r\nCLOCK valid=0\r\n")
        self.assertTrue(sent[-1].startswith(b"TIME "))
        self.assertIn("sens=32", commands.raw.toPlainText())
        self.assertFalse(commands.send("CAPTURE"))
        commands.on_bytes(b"OK TIME UTC\r\n")
        self.assertFalse(commands.send("HELP\nSTATUS"))
        panel.gain.setCurrentIndex(panel.gain.findData(32))
        commands.command.setText(" SET SENS 512 ")
        commands.command.returnPressed.emit()
        self.assertEqual(sent[-1], b"SET SENS 512\r\n")
        self.assertEqual(commands.command.text(), "")
        self.assertIsNone(panel.gain.currentData())
        commands.on_bytes(b"OK SENS value=512\r\n")
        self.assertEqual(sent[-1], b"STATUS\r\n")
        commands.on_bytes(b"SENS_RDAC value=32\r\nSTATUS run=0 sens=512\r\n")
        self.assertIn("写入未确认", commands.direct_feedback.text())
        commands.direct_sens.setCurrentIndex(commands.direct_sens.findData(512))
        commands.direct_apply.click()
        self.assertEqual(sent[-1], b"SET SENS 0512\r\n")
        commands.on_bytes(b"OK SENS value=512\r\nSENS_RDAC value=512\r\nSTATUS run=0 sens=512\r\n")
        self.assertIn("RDAC 回读一致", commands.direct_feedback.text())
        self.assertFalse(self.w.worker.port)

    def test_serial_wave_response_opens_archived_current(self):
        panel = self.w.tmr_current_panel
        panel.serial_commands.on_serial_state(True, "COM12 @ 115200")
        meta = "META seq=18 fs=102400 samples=8192 adc_sum=1"
        points = "\r\n".join(f"{index},{2048 + index % 20}" for index in range(8192))
        reply = f"BEGIN WAVE\r\n{meta}\r\n{points}\r\nEND WAVE seq=18 count=8192\r\n".encode("ascii")
        for start in range(0, len(reply), 199):
            panel.serial_commands.on_bytes(reply[start:start + 199])
        self.assertIsNotNone(panel.record)
        self.assertIn("第 18 组", panel.record.source)
        self.assertEqual(len(panel.record.reading.wave_ma), 8192)

    def test_command_bar_keeps_wireless_and_direct_modes_in_compact_layout(self):
        self.w.show()
        self.w.current_mode.click()
        self.app.processEvents()
        panel = self.w.tmr_current_panel
        commands = panel.serial_commands
        self.assertTrue(commands.command.isVisible())
        self.assertTrue(commands.send_button.isVisible())
        self.assertFalse(commands.ports.isVisible())
        plot_height = panel.plot.height()

        panel.wireless.bind(0x2345)
        panel.wireless.supported = True
        commands.command.setText("STATUS")
        commands.send_button.click()
        self.assertTrue(panel.wireless.query_status)
        self.assertFalse(commands.command.text())
        panel.wireless.tick(time.monotonic())
        request = panel.wireless.pending
        self.assertTrue(request.manual_status)
        reply = struct.pack("<BBH", STATUS, 0, 32)
        self.feed(v.multi_encode(REPLY, 0x2345, scan_id=request.ident, seq=0, payload=reply))
        self.assertIn("STATUS 回读 · 采集板 SENS 0032", commands.feedback.text())
        self.assertFalse(commands.send("SET BLE 07"))

        with patch("tmr_serial_commands.list_ports.comports", return_value=[]):
            commands.tools_button.click()
        self.app.processEvents()
        self.assertTrue(commands.ports.isVisible())
        self.assertEqual(panel.plot.height(), plot_height)
        sent, closed = [], []
        commands.write.connect(sent.append)
        commands.close_port.connect(lambda: closed.append(True))
        commands.on_serial_state(True, "COM12")
        self.assertEqual(commands.route.text(), "采集板直连")
        self.assertTrue(commands.send("SET BLE 07"))
        self.assertEqual(sent, [b"STATUS\r\n", b"SET BLE 07\r\n"])
        commands.direct_dialog.close()
        self.assertEqual(closed, [True])
        commands.on_serial_state(False, "")
        self.assertEqual(commands.route.text(), "蓝牙")

    def test_wireless_snapshot_retries_only_the_missing_fragment_and_switches_range(self):
        self.w.current_mode.click()
        # Exercise the explicitly selected old-board preview, not auto raw fallback.
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))
        sent = []
        self.w.request_write.connect(sent.append)
        self.w.on_serial_state(True, "mock relay")
        node = 0x2345
        self.feed(packet(node=node))
        self.w.poll_tmr_wireless()
        link = self.w.tmr_current_panel.wireless
        link.automatic_capture = True  # Exercise the grouped compatibility path.
        self.assertEqual(link.pending.payload, bytes([STATUS]))
        ident = link.pending.ident
        self.feed(v.multi_encode(REPLY, node, scan_id=ident, seq=0,
                                 payload=struct.pack("<BBH", STATUS, 0, 32)))
        self.w.poll_tmr_wireless()
        self.assertEqual(link.pending.payload, bytes([RAW_CAPTURE, 0, RAW_PARTS]))
        self.feed(v.multi_encode(v.MULTI_EVT_NACK, node, scan_id=link.pending.ident,
                                 payload=bytes([COMMAND, 3])))
        self.w.poll_tmr_wireless()
        ident = link.pending.ident
        self.assertEqual(link.pending.payload, bytes([CAPTURE, 255]))
        raw_total = 8192 * 8192
        raw_squares = (8192**2 + 1200**2) * 8192
        header = META.pack(UTC, 100, 1, 7, 100, 1, 32, 4, raw_total, raw_squares)
        codes = struct.pack("<80H", *([32768, 37568, 32768, 27968] * 20))
        for fragment in (7, 6, 5, 4, 3, 1, 0):
            self.feed(v.multi_encode(WAVE, node, scan_id=ident, seq=fragment, payload=header + codes))
        self.assertIsNone(self.w.tmr_current_panel.reading)
        link.tick(link.pending.deadline + .01)
        retry = v.MultiFrameParser().feed(sent[-1])[0]
        self.assertEqual((retry.kind, retry.scan_id, retry.payload), (COMMAND, ident, bytes([CAPTURE, 4])))
        self.feed(v.multi_encode(WAVE, node, scan_id=ident, seq=2, payload=header + codes))
        self.assertEqual(len(self.w.tmr_current_panel.reading.wave_ma), 640)
        self.assertAlmostEqual(link.latest.rms_mv, 1200 * 3000 / (4095 * 4))
        self.assertEqual(link.auto_target, 512)
        link.tick(link.next_capture + .01)
        self.assertEqual(link.pending.payload, struct.pack("<BH", SET_SENS, 512))
        self.assertEqual(link.actual_sens, 32)
        self.feed(v.multi_encode(REPLY, node, scan_id=link.pending.ident, seq=0,
                                 payload=struct.pack("<BBH", SET_SENS, 0, 512)))
        self.assertEqual(link.actual_sens, 512)
        self.assertEqual(self.w.tmr_current_panel.reading.sens, 32)
        low_squares = (8192**2 + 80**2) * 8192
        low_header = META.pack(UTC + 1000, 1100, 2, 7, 100, 1, 512, 4, raw_total, low_squares)
        low_codes = struct.pack("<80H", *([33088, 32448] * 40))
        for group in range(2):
            link.tick(link.next_capture + .01)
            self.assertEqual(link.pending.payload, bytes([CAPTURE, 255]))
            ident = link.pending.ident
            self.feed(v.multi_encode(WAVE, node, scan_id=ident, seq=0, payload=low_header + low_codes))
            self.assertEqual(self.w.tmr_current_panel.reading.sens, 32 if group == 0 else 512)
            for fragment in range(1, 8):
                self.feed(v.multi_encode(WAVE, node, scan_id=ident, seq=fragment, payload=low_header + low_codes))
            self.assertEqual(self.w.tmr_current_panel.reading.sens, 512)
        self.assertEqual(link.auto_target, 32)

    def test_continuous_preview_and_manual_raw_capture_with_fragment_retry(self):
        self.w.current_mode.click()
        # Exercise the explicitly selected old-board preview, not auto raw fallback.
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))
        self.w.tmr_workspace_mode.setCurrentIndex(0)
        self.w.request_tmr_workspace(0)
        self.w.on_serial_state(True, "mock relay")
        self.feed(packet(node=0xDC80))
        panel = self.w.tmr_current_panel
        self.w.poll_tmr_wireless()
        link = panel.wireless
        self.feed(v.multi_encode(REPLY, 0xDC80, scan_id=link.pending.ident,
                                 seq=0, payload=struct.pack("<BBH", STATUS, 0, 32)))
        self.w.poll_tmr_wireless()
        self.assertIsNone(link.pending)
        for first in range(96, 768, 96):
            self.feed(packet(node=0xDC80, first=first, seq=first // 96 + 1))
        panel.refresh()
        self.assertEqual(len(panel.curve.yData), 672)
        first_time = panel.curve.xData[0]
        first_value = panel.curve.yData[0]
        self.feed(packet(node=0xDC80, first=864, seq=10, value_step=6))
        panel.refresh()
        self.assertEqual(panel.curve.xData[0], first_time)
        self.assertEqual(panel.curve.yData[0], first_value)
        self.assertTrue(any(value != value for value in panel.curve.yData))
        for first in range(960, 18048, 96):
            self.w.on_bytes(packet(node=0xDC80, first=first, seq=first // 96 + 1))
        panel.refresh()
        left, right = panel.plot.viewRange()[0]
        self.assertGreater(left, 0)
        self.assertAlmostEqual(right - left, 2.0)
        self.assertGreaterEqual(len(panel.curve.yData), 16000)
        self.assertEqual(panel.duration.value(), 2.0)
        panel.duration.setValue(1)
        left, right = panel.plot.viewRange()[0]
        self.assertAlmostEqual(right - left, 1.0)
        self.assertEqual(self.w.magnetic_panel.duration.value(), 2.0)
        panel.duration.setValue(5)
        for first in range(18048, 42048, 96):
            self.w.on_bytes(packet(node=0xDC80, first=first, seq=first // 96 + 1))
        panel.refresh()
        left, right = panel.plot.viewRange()[0]
        self.assertAlmostEqual(right - left, 5.0)
        self.assertGreater(len(panel.curve.yData), 39000)
        self.assertIsNone(panel.reading)
        self.assertEqual(panel.records.rowCount(), 0)
        panel.capture.click()
        self.assertEqual(link.pending.payload, bytes([RAW_CAPTURE, 0, RAW_PARTS]))
        ident = link.pending.ident
        codes = [8175, 8411, 7337, 8857] * 2048
        header = META.pack(UTC, 100, 1, 7, 100, 1, 32, 4, sum(codes), sum(x * x for x in codes))
        parts = [header] + [struct.pack(f"<{len(codes[i:i + RAW_POINTS])}H", *codes[i:i + RAW_POINTS])
                            for i in range(0, len(codes), RAW_POINTS)]
        sent = []
        self.w.request_write.connect(sent.append)

        def receive(part):
            self.feed(v.multi_encode(RAW_WAVE, 0xDC80, scan_id=ident, seq=part, payload=parts[part]))

        for part in reversed(range(RAW_PARTS)):
            if part != 2:
                receive(part)
        self.assertIsNone(panel.reading)
        link.tick(link.pending.deadline + .01)
        retry = v.MultiFrameParser().feed(sent[-1])[0]
        self.assertEqual((retry.scan_id, retry.payload), (ident, bytes([RAW_CAPTURE, 2, 1])))
        receive(2)
        self.assertTrue(link.raw_supported)
        self.assertEqual(list(link.latest.codes), codes)
        self.assertEqual(panel.records.rowCount(), 1)
        self.assertEqual(panel.harmonics.rowCount(), 20)
        self.assertEqual(len(panel.record_curve.yData), 8192)
        self.assertAlmostEqual(panel.record_curve.xData[-1], 8191 / 102400)
        capture_clock = panel.record_windows[0].clock
        local_capture = datetime.fromisoformat(capture_clock).astimezone()
        expected_clock = local_capture.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        self.assertEqual(panel.records.item(0, 1).text(), expected_clock)
        self.assertEqual(panel.records.item(0, 1).toolTip(), f"UTC {capture_clock}")
        self.assertGreater(len(panel.curve.yData), 39000)
        with patch.object(self.w.magnetic_panel, "rolling_waveform") as rolling:
            panel.refresh(force=True)
        rolling.assert_not_called()
        self.assertEqual(panel.reading.analysis_rate, 102400)
        release = v.MultiFrameParser().feed(sent[-1])[0]
        self.assertEqual((release.scan_id, release.payload), (ident, bytes([RAW_CAPTURE, 0, 0])))
        panel.periodic.setChecked(True)
        self.w.poll_tmr_wireless()
        self.assertEqual(link.pending.payload, bytes([RAW_CAPTURE, 0, RAW_PARTS]))
        self.assertFalse(link.pending.manual_record)
        ident = link.pending.ident
        for part in range(RAW_PARTS):
            receive(part)
        self.assertEqual(panel.records.rowCount(), 2)
        self.assertEqual(len(panel.record_windows[-1].raw.codes), 8192)
        panel.periodic.setChecked(False)
        panel.show_record_row(0, 0)
        self.assertEqual(len(panel.curve.yData), 8192)
        self.assertFalse(panel.curve.opts["autoDownsample"])
        self.assertAlmostEqual(panel.curve.xData[-1], 8191 / 102400)
        self.assertEqual(panel.plot.getAxis("bottom").labelText, "组内时间")
        scale = 3.344325193112923 * 3000 / 16380
        self.assertAlmostEqual(panel.curve.yData[1] - panel.curve.yData[0], (codes[1] - codes[0]) * scale)

    def test_wireless_pot_commands_preserve_manual_range_and_validate_saved_reply(self):
        self.w.current_mode.click()
        self.w.on_serial_state(True, "mock relay")
        self.feed(packet(node=0xDC80))
        self.w.poll_tmr_wireless()
        panel = self.w.tmr_current_panel
        link = panel.wireless

        def reply(op, value):
            self.feed(v.multi_encode(REPLY, 0xDC80, scan_id=link.pending.ident, seq=0,
                                     payload=struct.pack("<BBH", op, 0, value)))

        reply(STATUS, 32)
        self.assertFalse(panel.serial_commands.send("CMD+ZERO+W+0256"))
        self.assertTrue(panel.serial_commands.send("CMD+OK"))
        self.assertEqual(link.pending.payload, bytes([POT, 0x10, 0, 0, 0]))
        reply(POT, 0)
        self.assertTrue(link.adjusting)
        self.assertFalse(panel.serial_commands.send("CMD+SENS+W+1024"))
        self.assertTrue(panel.serial_commands.send("CMD+SENS+W+0064"))
        self.assertEqual(link.pending.payload, bytes([POT, 0xB, 1, 64, 0]))
        reply(POT, 64)
        self.assertEqual(link.actual_sens, 64)
        link.tick(max(time.monotonic(), link.next_capture) + 0.01)
        self.assertIsNone(link.pending)
        self.assertTrue(panel.serial_commands.send("CMD+ZERO+SAVE"))
        reply(POT, 256)
        self.assertIn("ZERO 0256 · 已回读保存值", link.pot_message)
        self.assertTrue(panel.serial_commands.send("CMD+EXIT"))
        reply(POT, 0)
        self.assertFalse(link.adjusting)
        self.assertEqual(link.fixed, 32)
        link.tick(max(time.monotonic(), link.next_capture) + 0.01)
        self.assertEqual(link.pending.payload, struct.pack("<BH", SET_SENS, 32))

    def test_unconfirmed_wireless_gain_keeps_current_plot_empty_until_confirmed(self):
        self.w.current_mode.click()
        # Exercise the explicitly selected old-board preview, not auto raw fallback.
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))
        self.w.on_serial_state(True, "mock relay")
        self.feed(packet(node=0xE9F9))
        self.w.poll_tmr_wireless()
        panel = self.w.tmr_current_panel
        link = panel.wireless
        link.automatic_capture = True
        self.assertEqual(link.pending.payload, bytes([STATUS]))

        def reply(op, result, sens):
            self.feed(v.multi_encode(REPLY, 0xE9F9, scan_id=link.pending.ident, seq=0,
                                     payload=struct.pack("<BBH", op, result, sens)))

        reply(STATUS, 0, 0)
        self.w.poll_tmr_wireless()
        self.assertEqual(link.pending.payload, struct.pack("<BH", SET_SENS, 32))
        reply(SET_SENS, 1, 0)
        link.raw_supported = False  # This fixture uses the legacy 640-point protocol.
        first_snapshot = None
        for group in range(2):
            link.tick(link.next_capture + .01)
            self.assertEqual(link.pending.payload, bytes([CAPTURE, 255]))
            ident = link.pending.ident
            header = META.pack(UTC + group * 1000, 100 + group * 1000, 1 + group, 7, 100, 1,
                               0, 4, 9600 * 8192, (9600**2 + 100**2) * 8192)
            codes = [38300 + 10 * group, 39070 + 10 * group] * 40
            for fragment in range(8):
                payload = header + struct.pack("<80H", *codes)
                self.feed(v.multi_encode(WAVE, 0xE9F9, scan_id=ident, seq=fragment, payload=payload))
            self.assertIsNone(panel.curve.yData)
            self.assertIsNone(panel.reading)
            self.assertIn("mA", panel.plot.getAxis("left").labelText)
            self.assertIn("SENS 回读未确认", panel.metrics.full_text)
            self.assertEqual(int(link.latest.codes[0]), codes[0])
            if first_snapshot is None:
                first_snapshot = link.latest
            else:
                self.assertIsNot(link.latest, first_snapshot)

        link.tick(link.range_retry_at + 0.01)
        self.assertEqual(link.pending.payload, struct.pack("<BH", SET_SENS, 32))
        reply(SET_SENS, 0, 32)
        link.tick(link.next_capture + 0.01)
        header = META.pack(UTC + 2000, 2100, 3, 7, 100, 1,
                           32, 4, 9600 * 8192, (9600**2 + 100**2) * 8192)
        for fragment in range(8):
            payload = header + struct.pack("<80H", *codes)
            self.feed(v.multi_encode(WAVE, 0xE9F9, scan_id=link.pending.ident,
                                     seq=fragment, payload=payload))
        self.assertEqual(panel.reading.sens, 32)
        self.assertEqual(len(panel.curve.yData), 640)

    def test_saved_sens_0512_survives_adjustment_exit_and_reconnect(self):
        self.w.current_mode.click()
        # Exercise the explicitly selected old-board preview, not auto raw fallback.
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))
        self.w.tmr_workspace_mode.setCurrentIndex(0)
        self.w.request_tmr_workspace(0)
        self.w.on_serial_state(True, "mock relay")
        self.feed(packet(node=0xDC80))
        self.w.poll_tmr_wireless()
        panel = self.w.tmr_current_panel
        link = panel.wireless

        def reply(op, value):
            self.feed(v.multi_encode(REPLY, 0xDC80, scan_id=link.pending.ident, seq=0,
                                     payload=struct.pack("<BBH", op, 0, value)))

        reply(STATUS, 32)
        self.assertTrue(panel.serial_commands.send("CMD+OK"))
        reply(POT, 0)
        self.assertTrue(panel.serial_commands.send("CMD+SENS+W+0512"))
        reply(POT, 512)
        self.assertTrue(panel.serial_commands.send("CMD+SENS+SAVE"))
        reply(POT, 512)
        self.assertIn("SENS 0512 · 已回读保存值", link.pot_message)
        self.assertTrue(panel.serial_commands.send("CMD+EXIT"))
        reply(POT, 0)
        self.assertEqual((link.actual_sens, link.fixed, panel.gain.currentData()), (512, 512, 512))
        self.assertIn("SENS 0512 · 固定 · 未标定", panel.range_state.text())
        link.tick(max(time.monotonic(), link.next_capture) + .01)
        self.assertIsNone(link.pending)
        panel.capture.click()
        self.assertEqual(link.pending.payload[0], RAW_CAPTURE)


        ident = link.pending.ident
        codes = [8000, 8016] * 4096
        header = META.pack(UTC, 100, 1, 7, 100, 1, 512, 4, sum(codes), sum(x * x for x in codes))
        self.feed(v.multi_encode(RAW_WAVE, 0xDC80, scan_id=ident, seq=0, payload=header))
        for part, offset in enumerate(range(0, len(codes), RAW_POINTS), 1):
            samples = codes[offset:offset + RAW_POINTS]
            self.feed(v.multi_encode(RAW_WAVE, 0xDC80, scan_id=ident, seq=part,
                                     payload=struct.pack(f"<{len(samples)}H", *samples)))
        self.assertIsNone(panel.reading)
        self.assertIn("mV", panel.rms_value.text())
        self.assertTrue(panel.capture.isEnabled())
        self.assertEqual(panel.records.item(0, 3).text(), "未标定")
        self.assertEqual(panel.harmonics.rowCount(), 0)
        self.assertEqual(len(panel.record_curve.yData), 8192)
        self.assertEqual(panel.record_plot.getAxis("left").labelText, VOLTAGE_AXIS)
        self.assertTrue(panel.export.isEnabled())
        captured = panel.record_windows[0]
        original = link.latest
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "0512.csv"
            panel.write_csv(path)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["adc_code"]) for row in rows], codes)
        self.assertEqual(rows[0]["sens"], "0512")
        self.assertEqual(rows[0]["sample_rate_hz"], "102400")
        self.assertEqual(rows[0]["adc_sum_factor"], "4")
        start = datetime.fromtimestamp(UTC / 1000, timezone.utc).isoformat(timespec="milliseconds")
        self.assertEqual(rows[0]["window_start_utc"], start)
        self.assertAlmostEqual(float(rows[-1]["relative_time_ms"]), 8191 * 1000 / 102400)
        self.assertAlmostEqual(float(rows[0]["adc_voltage_mv"]), codes[0] * 3000 / 16380, places=5)
        self.assertEqual(rows[0]["current_ma"], "")
        self.assertEqual(rows[0]["current_calibration"], "未标定")
        panel.show_record_row(0, 0)
        self.assertIs(panel.displayed, captured)
        self.assertEqual(panel.plot.getAxis("left").labelText, VOLTAGE_AXIS)
        self.assertEqual(len(panel.curve.yData), 8192)
        self.assertAlmostEqual(panel.curve.yData[1] - panel.curve.yData[0], 16 * 3000 / 16380)
        self.assertAlmostEqual(panel.curve.xData[-1], 8191 / 102400)
        panel.show_live()

        multi = self.w.tmr_multi_view
        self.w.content_stack.setCurrentWidget(multi)
        self.w.show()
        self.app.processEvents()
        # This fixture checks a full 8192-point group on the live graph.
        multi.acquisition.mode.setCurrentIndex(multi.acquisition.mode.findData("full"))
        multi.update_nodes([0xDC80])
        multi_link = multi.links[0xDC80]
        multi.redraw()
        self.assertTrue(multi.capture.isEnabled())
        multi.capture.click()
        self.assertEqual(multi.table.rowCount(), 0)
        multi_link.send(bytes([RAW_CAPTURE, 0, RAW_PARTS]), time.monotonic())
        ident = multi_link.pending.ident
        parser = v.MultiFrameParser()
        parts = [header] + [original.codes[offset:offset + RAW_POINTS].tobytes()
                            for offset in range(0, len(codes), RAW_POINTS)]
        for part, payload in enumerate(parts):
            frame = parser.feed(v.multi_encode(RAW_WAVE, 0xDC80, scan_id=ident, seq=part, payload=payload))[0]
            multi.accept(frame, time.monotonic())
        multi.redraw()
        self.assertEqual(multi.plot_widgets[0].getAxis("left").labelText, "电压 mV")
        # The compact label still represents the AC component of the original voltage.
        v.np.testing.assert_allclose(multi.plots[0][1].yData,
                                    (v.np.asarray(codes) - 8008) * (3000 / 16380))
        self.assertEqual(len(multi.plots[0][1].yData), 8192)
        self.assertTrue(multi.capture.isEnabled())
        self.assertEqual(multi.table.item(0, 3).text(), "未标定")
        self.assertEqual(len(multi.bars.opts["height"]), 0)
        with tempfile.TemporaryDirectory() as folder:
            archive_path = Path(folder) / "batch.zip"
            with patch.object(v.QtWidgets.QFileDialog, "getSaveFileName",
                              return_value=(str(archive_path), "ZIP (*.zip)")):
                multi.batch_export.click()
            # The worker's image renderer can request font services from the GUI thread.
            loop = v.QtCore.QEventLoop()
            timer = v.QtCore.QTimer()
            timer.timeout.connect(lambda: multi.batch_export.isEnabled() and loop.quit())
            v.QtCore.QTimer.singleShot(20000, loop.quit)
            timer.start(10)
            loop.exec_()
            timer.stop()
            self.assertTrue(multi.batch_export.isEnabled())
            with ZipFile(archive_path) as archive:
                records = list(csv.DictReader(archive.read("records.csv").decode("utf-8-sig").splitlines()))
                harmonics = list(csv.DictReader(archive.read("harmonics.csv").decode("utf-8-sig").splitlines()))
                self.assertEqual(len(records), 2)
                for record in records:
                    self.assertEqual((record["sens"], record["points"]), ("0512", "8192"))
                    self.assertEqual(record["window_start_utc"], start)
                    samples = list(csv.DictReader(archive.read(record["waveform_file"]).decode(
                        "utf-8-sig").splitlines()))
                    self.assertEqual([int(row["adc_code"]) for row in samples], codes)
                    self.assertTrue(all(not row["current_ma"] for row in samples))
                    png = archive.read(record["waveform_image"])
                    self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
                    image = v.QtGui.QImage.fromData(png, "PNG")
                    self.assertEqual((image.width(), image.height()), (1200, 540))
                self.assertEqual([row["unit"] for row in harmonics], ["mV"] * 40)
                self.assertEqual([row["group"] for row in harmonics], ["1"] * 20 + ["2"] * 20)
            path = Path(folder) / "multi-0512.csv"
            multi.write_csv(path)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["adc_code"]) for row in rows], codes)
        self.assertEqual(rows[0]["current_calibration"], "未标定")
        multi.update_nodes(())

        self.w.content_stack.setCurrentWidget(panel)
        self.w.bind_tmr_wireless(0xDC80)
        link.reset()
        link.tick(time.monotonic())
        self.assertEqual(link.pending.payload, bytes([STATUS]))
        reply(STATUS, 512)
        link.tick(time.monotonic())
        self.assertEqual((link.actual_sens, link.fixed), (512, 512))
        self.assertIsNone(link.pending)


    def test_wireless_set_sens_requires_sensor_reply_and_matching_value(self):
        from tmr_wireless import TmrWirelessLink
        sent = []
        link = TmrWirelessLink(lambda *args: sent.append(args))
        link.bind(0xDC80)
        link.supported = True
        link.actual_sens = 32
        self.assertTrue(link.request_gain(512, 1.0))
        node, ident, payload = sent[-1]
        self.assertEqual(payload, struct.pack("<BH", SET_SENS, 512))
        parser = v.MultiFrameParser()
        forwarded = parser.feed(v.multi_encode(v.MULTI_EVT_ACK, node, scan_id=ident,
                                               seq=0, payload=bytes([COMMAND, 0])))[0]
        link.accept(forwarded, 1.1)
        self.assertEqual((link.actual_sens, link.fixed), (32, 32))
        wrong = parser.feed(v.multi_encode(REPLY, node, scan_id=ident, seq=0,
                                          payload=struct.pack("<BBH", SET_SENS, 0, 32)))[0]
        link.accept(wrong, 1.2)
        self.assertEqual(link.fixed, 32)
        self.assertIn("未确认", link.message)
        self.assertTrue(link.request_gain(512, 2.0))
        confirmed = parser.feed(v.multi_encode(REPLY, node, scan_id=sent[-1][1], seq=0,
                                              payload=struct.pack("<BBH", SET_SENS, 0, 512)))[0]
        link.accept(confirmed, 2.1)
        self.assertEqual((link.actual_sens, link.fixed), (512, 512))

    def test_tmr_uses_board_range_and_preserves_wave_across_missing_samples(self):
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))  # legacy preview fixture
        self.w.current_mode.click()
        panel = self.w.tmr_current_panel
        panel.set_live_connected(True)
        self.feed(v.multi_encode(0xa0, 0x2345, payload=b"TMR range start=0 count=768 sens=512"))
        for i in range(8):
            self.feed(packet(i * 96, seq=i + 1))
        panel.refresh()
        self.assertEqual(panel.reading.sens, 512)
        self.assertFalse(panel.gain.isEnabled())
        prior = panel.reading
        self.feed(packet(864, seq=10))
        panel.refresh()
        self.assertIs(panel.reading, prior)
        self.assertIn("未补缺点 96", panel.metrics.text())

    def test_tmr_displays_local_time_only_after_board_timestamp(self):
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))  # legacy preview fixture
        self.w.current_mode.click()
        self.w.on_serial_state(True, "mock COM")
        clock = self.w.tmr_current_panel.clock_state
        self.assertIn("等待接收器确认", clock.text())
        status = struct.pack("<QIIIIB", UTC, 123, 0, 7, 100, 1)
        self.feed(v.multi_encode(0x95, 0, flags=0x40, payload=status))
        self.assertIn("等待采集板", clock.text())
        self.feed(packet())
        local_time = datetime.fromtimestamp(UTC / 1000, timezone.utc).astimezone()
        expected = f"已对时 · {local_time:%Y-%m-%d %H:%M:%S}（本地）"
        self.assertEqual(clock.text(), expected)
        self.assertEqual(self.w.sample_time_label.text(), f"0x2345 · {expected}")
        utc_time = local_time.astimezone(timezone.utc).isoformat(timespec="milliseconds")
        self.assertIn(f"UTC {utc_time}", self.w.sample_time_label.toolTip())
        self.w.tmr_current_panel.refresh()
        self.assertIn("等待确认档位", self.w.tmr_current_panel.link_state.text())
        self.w.multi_nodes[0x2345].last_seen = time.time() - 6
        self.w.check_input_health()
        self.assertIn("等待采集板", clock.text())
        self.assertIn("等待采集板", self.w.sample_time_label.text())
        self.assertEqual(self.w.sample_time_label.toolTip(), "")

    def test_automatic_time_is_scoped_to_tmr(self):
        requests = []
        self.w.pc_time_write.connect(lambda seq, sync_id, enabled: requests.append(enabled))
        self.w.dc_mode.setChecked(True)
        self.w.on_serial_state(True, "mock COM")
        self.assertFalse(self.w.time_button.isHidden())
        self.assertEqual(self.w.time_button.text(), "授时")
        self.assertFalse(self.w.pc_time_timer.isActive())
        self.w.ac_mode.setChecked(True)
        self.assertFalse(self.w.time_button.isHidden())
        self.assertFalse(self.w.pc_time_timer.isActive())
        self.assertEqual(requests, [])
        self.w.current_mode.click()
        self.assertTrue(self.w.time_button.isHidden())
        self.assertTrue(self.w.pc_time_timer.isActive())
        self.w.refresh_pc_time()
        self.assertEqual(requests, [True])
        self.w.ac_mode.setChecked(True)
        self.assertFalse(self.w.time_button.isHidden())
        self.assertFalse(self.w.pc_time_timer.isActive())
        self.assertEqual(requests, [True, False])

    def test_tmr_keeps_an_existing_manual_session_when_switching_pages(self):
        self.w.dc_mode.setChecked(True)
        self.w.on_serial_state(True, "mock COM")
        self.w.time_button.click()
        manual_session = self.w.pc_time_id
        self.w.current_mode.click()
        self.assertTrue(self.w.time_button.isHidden())
        self.assertFalse(self.w.auto_pc_time)
        self.w.dc_mode.setChecked(True)
        self.assertTrue(self.w.time_button.isChecked())
        self.assertEqual(self.w.time_button.text(), "停止授时")
        self.assertEqual(self.w.pc_time_id, manual_session)
        self.assertTrue(self.w.pc_time_timer.isActive())
    def test_adc4_burst_gap_and_missing_frame(self):
        self.feed(packet(0, block=1, flags=0x30))
        self.feed(packet(8000, seq=2, block=2, flags=0x30))
        self.feed(packet(8192, seq=4, block=2, flags=0x30))
        self.assertEqual(self.w.magnetic_panel.gaps, 96)
        self.w.magnetic_panel.refresh()
        self.assertIn("ADC4 预览", self.w.magnetic_panel.title.text())
        self.assertEqual(self.w.magnetic_panel.capture_gaps,7904)
        self.assertIn("组间空档",self.w.magnetic_panel.stats.text())
    def test_production_continuous_dma_fixture(self):
        import json
        source=Path(__file__).parent/'fixtures/magnetic_continuous_adc4.jsonl'
        for line in source.read_text().splitlines():
            self.feed(bytes.fromhex(json.loads(line)['raw_hex']))
        p=self.w.magnetic_panel;p.refresh()
        x,y=p.curve.getOriginalDataset()
        self.assertEqual((p.received_samples,p.gaps,p.capture_gaps,p.duplicates),(16000,0,0,0))
        self.assertEqual(len(x),16000)
        self.assertEqual(p.analysis.statistics["count"], 16000)
        with patch.object(p, "rolling_waveform", wraps=p.rolling_waveform) as rolling:
            p.refresh()
            rolling.assert_not_called()
            p.unit.setCurrentText("T")
            p.refresh()
            rolling.assert_called_once()
            self.assertIn(" T", p.stats.text())
        import numpy as np
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue(np.allclose(np.diff(x),1/8000))
        self.assertIn('连续波形',p.title.text())
        states={b.stamp.state for _,b in p.blocks}
        self.assertEqual(states,{0,1})
    def test_continuous_loss_remains_a_real_gap(self):
        self.feed(packet(0,block=1));self.feed(packet(192,block=2,seq=2))
        p=self.w.magnetic_panel;p.refresh()
        self.assertEqual(p.gaps,96)
        self.assertEqual(p.capture_gaps,0)
        import numpy as np
        self.assertEqual(np.isnan(p.curve.yData).sum(),1)
    def test_mixed_types_rejected(self):
        self.feed(packet());self.feed(v.multi_encode(0x93,0x3456,payload=b"\x00"))
        self.assertEqual(self.w.profile_type,2);self.assertNotIn(0x3456,self.w.multi_nodes)
    def test_second_magnetic_node_rejected(self):
        self.feed(packet());self.feed(packet(96,node=0x3456));self.assertEqual(self.w.total_samples,96)
        self.assertNotIn(0x3456,self.w.multi_nodes)
    def test_physical_disconnect_allows_mode_switch(self):
        self.feed(packet())
        payload=bytes([0,0])+bytes(12)
        self.feed(v.multi_encode(0xA1,0x2345,payload=payload))
        p=bytes([1])+struct.pack("<HHIH",1,200,1234,2048)
        self.feed(v.multi_encode(0x93,1,flags=8,payload=p))
        self.assertEqual(self.w.profile_type,1)
        self.assertNotIn(0x2345,self.w.multi_nodes)
    def test_bad_frame_and_bad_payload(self):
        p=bytearray(packet());p[-1]^=1;self.feed(p);self.assertEqual(self.w.total_samples,0)
        frame=v.MultiFrameParser().feed(packet())[0]
        frame=replace(frame,payload=frame.payload[:-2])
        with self.assertRaises(ValueError):decode_wave(frame)
    def test_reconnect_resets_sample_sequence(self):
        self.feed(packet(960));self.w.magnetic_panel.session_pending=True;self.feed(packet(0))
        self.assertEqual(self.w.magnetic_panel.received_samples,96)
    def test_old_electric_data_remains_supported(self):
        p=bytes([1])+struct.pack("<HHIH",1,200,1234,2048)
        self.feed(v.multi_encode(0x93,1,flags=8,payload=p))
        self.assertEqual(self.w.profile_type,1);self.assertEqual(self.w.content_stack.currentIndex(),1)
        self.assertEqual(self.w.total_samples,1)
if __name__=="__main__":unittest.main()

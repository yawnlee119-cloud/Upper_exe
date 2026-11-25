"""Protocol-to-widget, export, real indoor log and read-only delivery regressions."""
import csv
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sensor_waveform_viewer as v
from utc_delivery import DeliveryWindow, extract_air_log, read_log


UTC = 1793145600095


def timed_packet(node=0x1234, kind=0x93, state=1, utc=UTC, count=1):
    base = struct.pack("<HHIH", 9, 234, 12345, 2048) if kind == 0x93 else struct.pack("<BHI", 0, 234, 12345)
    tail = struct.pack("<QIIIIB", utc, 115, 1, 4, 1132, state)
    return v.multi_encode(kind, node, flags=0x19, payload=bytes([count]) + (base + tail) * count)


class UtcDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = v.QtWidgets.QApplication.instance() or v.QtWidgets.QApplication([])

    def setUp(self):
        self.w = DeliveryWindow()
        self.w.plot_timer.stop()

    def tearDown(self):
        self.w.close()
        self.app.processEvents()

    def feed(self, packet):
        for pos in range(0, len(packet), 3):
            self.w.on_bytes(packet[pos:pos + 3])

    def csv_rows(self, scan=False):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "readings.csv"
            self.w.write_measurement_csv(path, scan)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))

    def test_timed_realtime_precision_and_utc(self):
        self.feed(timed_packet())
        n = self.w.multi_nodes[0x1234]
        self.assertEqual(n.rows[-1][1:5], (9, 234, 123.45, 2048))
        self.assertEqual(n.sample_time.utc_ms, UTC)
        self.assertEqual(n.sample_time.mono_ms, 115)
        self.assertTrue(n.sample_time.valid)
        self.assertIn("2026-10-28", self.w.sample_time_label.text())
        self.assertEqual(self.w.total_samples, 1)

    def test_indoor_no_utc_keeps_readings(self):
        self.feed(timed_packet(state=0, utc=0))
        self.assertEqual(self.w.total_samples, 1)
        self.assertIn("未授时", self.w.sample_time_label.text())
        self.w.refresh_multi_plot()
        self.assertEqual(len(self.w.multi_curves[0x1234].getData()[0]), 1)
        row = self.csv_rows()[0]
        self.assertEqual(row["sampled_at_utc_ms"], "")
        self.assertEqual(row["sample_time_valid"], "False")
        self.assertEqual(row["sample_mono_ms"], "115")

    def test_gateway_status_and_ack_do_not_occupy_channels(self):
        clock = struct.pack("<QIIIIB", UTC, 115, 0, 4, 1132, 1)
        self.feed(v.multi_encode(0x95, 0, payload=clock))
        self.feed(v.multi_encode(0x80, 0, payload=bytes([0x18, 0])))
        self.assertFalse(self.w.multi_nodes)
        self.assertTrue(self.w.relay_clock_status.valid)
        self.assertIn("已校时", self.w.gateway_time_label.text())

    def test_eight_timed_nodes_have_eight_curves(self):
        for i in range(8):
            self.feed(timed_packet(node=0x5000 + i))
        self.w.refresh_multi_plot()
        self.assertEqual(len(self.w.multi_nodes), 8)
        self.assertEqual(self.w.multi_online_badge.text(), "8 / 8 在线")
        self.assertTrue(all(len(c.getData()[0]) == 1 for c in self.w.multi_curves.values()))

    def test_whole_timed_batch_rejected_on_wrong_length(self):
        packet = timed_packet(count=2)
        frame = v.MultiFrameParser().feed(packet)[0]
        self.feed(v.multi_encode(frame.kind, frame.node_id, flags=frame.flags, payload=frame.payload[:-1]))
        self.assertEqual(self.w.total_samples, 0)
        self.feed(packet)
        self.assertEqual(self.w.total_samples, 2)

    def test_crc_failure_then_recovery(self):
        packet = bytearray(timed_packet())
        packet[-1] ^= 1
        self.feed(packet)
        self.assertEqual(self.w.total_samples, 0)
        self.feed(timed_packet())
        self.assertEqual(self.w.total_samples, 1)

    def test_timed_scan_csv_retains_time(self):
        self.feed(timed_packet())
        self.feed(timed_packet(kind=0x91))
        point = self.w.multi_nodes[0x1234].scan_points[0]
        self.assertEqual(point[:3], (0, 234, 123.45))
        row = self.csv_rows(scan=True)[0]
        self.assertEqual(row["sampled_at_utc_ms"], str(UTC))
        self.assertEqual(row["sample_time_reference"], "last_block_end_in_average")

    def test_live_csv_preserves_received_and_sampled_time(self):
        self.feed(timed_packet())
        row = self.csv_rows()[0]
        self.assertEqual(row["sampled_at_utc_ms"], str(UTC))
        self.assertEqual(row["time_sync_id"], "4")
        self.assertEqual(row["sample_time_uncertainty_ms"], "1132")
        self.assertNotEqual(row["received_at_pc"], "")
        self.assertEqual(row["data_source"], "serial")

    def test_retransmitted_record_preserves_sample_time(self):
        self.feed(timed_packet())
        self.feed(timed_packet())
        rows = self.csv_rows()
        self.assertEqual(rows[0]["sampled_at_utc_ms"], rows[1]["sampled_at_utc_ms"])
        self.assertEqual(rows[0]["sample_block_seq"], rows[1]["sample_block_seq"])

    def test_legacy_v2_remains_compatible(self):
        self.feed(v.multi_encode(0x93, 0x1234, flags=8, payload=struct.pack("<BHHIH", 1, 1, 2, 12345, 2048)))
        self.assertEqual(self.w.multi_nodes[0x1234].rows[-1][3], 123.45)
        self.assertIn("旧格式", self.w.sample_time_label.text())
        self.assertEqual(self.csv_rows()[0]["sample_time_reference"], "legacy_no_timestamp")

    def test_adc_lockin_switch_retains_history(self):
        self.feed(timed_packet())
        for dc in (True, False, True):
            (self.w.dc_mode if dc else self.w.ac_mode).setChecked(True)
            self.assertEqual(self.w.total_samples, 1)
            self.assertEqual(len(self.w.multi_nodes[0x1234].rows), 1)
            self.assertEqual(self.w.multi_curves[0x1234].getData()[1][-1], 123.45 if dc else 2048)

    def test_readonly_commands_never_write(self):
        sent = []
        self.w.request_write.connect(sent.append)
        self.feed(timed_packet())
        self.w.on_serial_state(True, "mock COM")
        for kind in (0x10, 0x11, 0x12, 0x16, 0x17, 0x18):
            self.assertFalse(self.w.send_multi(kind))
        self.assertFalse(self.w.send_dc(0x11))
        self.assertFalse(sent)
        self.assertFalse(self.w.multi_release_button.isEnabled())
        self.assertFalse(self.w.multi_relay_button.isEnabled())

    def test_real_indoor_log_278_frames_150_readings(self):
        path = Path(__file__).parent / "fixtures/indoor_uart.jsonl"
        summary = self.w.import_log_text(read_log(path), "indoor_fixture")
        self.assertEqual(summary, {"frames": 278, "samples": 150, "nodes": 1, "rejected_log_frames": 0})
        node = self.w.multi_nodes[0xCE51]
        self.assertEqual(node.rows[0][3], 21.09)
        self.assertEqual(node.rows[-1][3], 23.16)
        self.assertEqual(node.rows[-1][4], 1977)
        self.assertEqual(len(self.w.multi_curves[0xCE51].getData()[0]), 150)
        self.assertEqual(self.w.multi_parser.discarded_bytes, 0)
        rows = self.csv_rows()
        self.assertEqual(len(rows), 150)
        self.assertTrue(all(row["sample_time_state"] == "0" for row in rows))
        self.assertTrue(all(not row["sampled_at_utc_ms"] and not row["received_at_pc"] for row in rows))
        self.assertEqual(rows[-1]["timeline_source"], "air_received_mono")

    def test_log_rejects_bad_crc_and_ignores_unrelated_json(self):
        raw = timed_packet()
        text = '\n'.join([json.dumps({"raw_hex": raw.hex(), "received_mono_ms": 10}),
                          json.dumps({"raw_hex": (raw[:-1] + b'\x00').hex()}), '{"sensor":123}'])
        entries, rejected = extract_air_log(text)
        self.assertEqual(len(entries), 1)
        self.assertEqual(rejected, 1)

    def test_live_session_clears_imported_history(self):
        self.w.import_log_text(json.dumps({"raw_hex": timed_packet().hex()}), "fixture")
        self.w.on_serial_state(True, "mock COM")
        self.assertIsNone(self.w.log_source)
        self.assertFalse(self.w.multi_nodes)
        self.assertEqual(self.w.total_samples, 0)

    def test_offline_node_history_remains_visible(self):
        self.feed(timed_packet())
        self.feed(v.multi_encode(0xA1, 0x1234, payload=b'\x00'))
        self.w.refresh_multi_plot()
        self.assertFalse(self.w.multi_nodes[0x1234].online)
        self.assertEqual(len(self.w.multi_curves[0x1234].getData()[0]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

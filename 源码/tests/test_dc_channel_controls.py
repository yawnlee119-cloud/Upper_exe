"""Production viewer through a simulated bidirectional serial port."""
import os
import struct
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sensor_waveform_viewer import MultiFrameParser, QtWidgets, multi_encode
from test_seven_modes import wire
from utc_delivery import DeliveryWindow


class MemoryPort:
    def __init__(self):
        self.writes = []
        self.written = threading.Event()

    def write(self, data):
        self.writes.append(data)
        self.written.set()
        return len(data)

    def close(self):
        self.closed = True


class DeliveryChannelControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.w = DeliveryWindow()
        self.w.show()
        self.w.dc_mode.click()
        self.port = MemoryPort()
        self.w.worker.port = self.port
        self.w.on_serial_state(True, "模拟串口")
        self.app.processEvents()

    def tearDown(self):
        self.w.close()
        self.app.processEvents()

    def test_pc_time_button_targets_relay_without_a_node(self):
        import time
        before = time.time_ns() // 1_000_000
        self.w.time_button.click()
        self.assertTrue(self.port.written.wait(1))
        frame = MultiFrameParser().feed(self.port.writes[-1])[0]
        utc, sync_id, budget, life = struct.unpack("<QIII", frame.payload)
        self.assertLessEqual(before, utc)
        self.assertLessEqual(utc, time.time_ns() // 1_000_000)
        self.assertEqual((frame.kind, frame.node_id, frame.scan_id, budget, life), (0x18, 0, 0x5043, 100, 5000))
        status = struct.pack("<QIIIIB", utc, 123, 0, sync_id, budget, 1)
        self.w.on_multi_bytes(multi_encode(0x95, 0, 0x40, frame.scan_id, frame.seq, status))
        self.assertEqual(self.w.pc_time_status.text(), "电脑授时中")
        self.assertIn("电脑", self.w.gateway_time_label.text())
        self.port.written.clear()
        self.w.time_button.click()
        self.assertTrue(self.port.written.wait(1))
        release = MultiFrameParser().feed(self.port.writes[-1])[0]
        self.assertEqual(struct.unpack("<QIII", release.payload), (0, sync_id, 0, 0))
        self.assertFalse(self.w.pc_time_timer.isActive())
        self.w.on_multi_bytes(multi_encode(0x95, 0, 0, 0, 7, status))
        self.assertIn("GNSS", self.w.gateway_time_label.text())
        self.w.on_serial_state(False, "断开")
        self.assertFalse(self.w.time_button.isEnabled())

    def test_pc_time_old_receiver_rejection(self):
        self.w.time_button.click()
        self.assertTrue(self.port.written.wait(1))
        frame = MultiFrameParser().feed(self.port.writes[-1])[0]
        self.feedback(frame, 0x81, bytes((0x18, 1)))
        self.assertFalse(self.w.time_button.isChecked())
        self.assertFalse(self.w.pc_time_timer.isActive())
        self.assertIn("失败", self.w.pc_time_status.text())

    def test_missing_magnetic_samples_recovered_from_real_frames(self):
        import csv
        import tempfile
        node = 0xe9f9
        def wave(first, values, seq, replay=None):
            stamp = struct.pack("<QIIIIB", 0, first//8, 3, 0, 0, 0)
            meta = struct.pack("<IIBB",8000,first & 0xffffffff,1,len(values))
            self.w.on_multi_bytes(multi_encode(0x97,node,0x10 if replay is None else 0x12,
                0 if replay is None else replay,seq,stamp+meta+struct.pack("<"+"H"*len(values),*values)))
        self.w.on_multi_bytes(multi_encode(0xa0,node,payload=b"MAG relay input_missing=0 usb_queue_drop=0 air_queue_drop=0"))
        base=0xffffffc0
        wave(base,range(96),1)
        wave(base+224,range(224,320),4)
        self.assertTrue(self.port.written.wait(1))
        cmd=MultiFrameParser().feed(self.port.writes[-1])[0]
        self.assertEqual((cmd.kind,cmd.node_id,cmd.payload),(0x1a,node,struct.pack("<IH",32,128)))
        panel=self.w.magnetic_panel
        self.assertEqual(panel.gaps,128)
        wave(base+192,range(192,224),3,cmd.seq)
        wave(base+192,range(192,224),3,cmd.seq)
        wave(base+96,range(96,192),2,cmd.seq+1)
        self.assertEqual(panel.gaps,96)
        wave(base+96,range(96,192),2,cmd.seq)
        self.assertEqual((panel.gaps,panel.recovered_samples,panel.received_samples),(0,128,320))
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"wave.csv";panel.write_csv(dest)
            with dest.open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([int(r["sample"]) for r in rows],list(range(320)))
        wave(base+640,range(32),5)
        self.assertEqual(panel.gaps,320)
        self.assertEqual(self.w.multi_nodes[node].sample_time.mono_ms,(base+640)//8)

    def test_corrupt_wave_length_recovers_following_frame(self):
        frame = multi_encode(0x95, 0, payload=bytes(25))
        damaged = bytearray(frame)
        damaged[11] += 5
        parser = MultiFrameParser()
        self.assertEqual(parser.feed(damaged), [])
        self.assertEqual(len(parser.feed(frame)), 1)
        self.assertEqual(parser.discarded_bytes, len(damaged))

    def measurement(self, mode, node, channel=0, **kw):
        self.w.on_bytes(wire(mode, node=node, channel=channel, timed=False, **kw))

    def select(self, node, mode, channel):
        box = self.w.mode_panel.channel_box
        self.w.mode_panel.mode_box.setCurrentIndex(self.w.mode_panel.mode_box.findData(mode))
        index = next(i for i in range(box.count()) if box.itemData(i) == (node, mode, channel))
        box.setCurrentIndex(index)

    def command(self, node, payload):
        self.assertTrue(self.w.multi_relay_button.isVisible())
        self.assertTrue(self.w.multi_relay_button.isEnabled(), self.w.multi_relay_status.text())
        self.port.written.clear()
        self.w.multi_relay_button.click()
        self.assertTrue(self.port.written.wait(1))
        frame = MultiFrameParser().feed(self.port.writes[-1])[0]
        self.assertEqual((frame.kind, frame.node_id, frame.payload), (0x17, node, payload))
        return frame

    def feedback(self, cmd, kind, payload, seq=None, scan=None):
        self.w.on_bytes(multi_encode(kind, cmd.node_id, scan_id=cmd.scan_id if scan is None else scan,
                                     seq=cmd.seq if seq is None else seq, payload=payload))

    def test_two_node_channel_selection_and_feedback_order(self):
        for node in (0xbb01, 0xbb05):
            for channel in range(4):
                self.measurement(5, node, channel)
        self.assertFalse(self.w.multi_relay_button.isEnabled())
        self.select(0xbb05, 5, 2)
        a = self.command(0xbb05, b"\x02")
        self.assertFalse(self.w.start_multi_relay_discharge())
        self.select(0xbb05, 5, 1)
        b = self.command(0xbb05, b"\x01")
        self.feedback(a, 0x80, b"\x17\x00")
        self.feedback(a, 0x94, b"\x01\x02", seq=235)
        self.assertIn("等待确认", self.w.multi_relay_status.text())
        self.feedback(b, 0x81, b"\x17\x06")
        self.assertIn("设备忙", self.w.multi_relay_status.text())
        self.select(0xbb05, 5, 2)
        self.assertIn("放电中", self.w.multi_relay_status.text())
        self.feedback(a, 0x94, b"\x00\x02", seq=236, scan=0)
        self.assertFalse(self.w.multi_relay_button.isEnabled())
        self.feedback(a, 0x94, b"\x00\x02", seq=237)
        self.assertTrue(self.w.multi_relay_button.isEnabled())
        self.select(0xbb01, 5, 3)
        self.command(0xbb01, b"\x03")
        self.w.on_serial_state(False, "模拟断开")
        self.assertFalse(self.w.multi_relay_button.isEnabled())

    def test_single_modes_and_legacy_targeted_discharge(self):
        for mode, node in [(3, 0xaa03), (4, 0xaa04)]:
            self.measurement(mode, node)
            self.select(node, mode, 0)
            req = self.command(node, b"")
            self.feedback(req, 0x94, b"\x01", seq=42)
            self.feedback(req, 0x80, b"\x17\x00")
            self.assertIn("放电中", self.w.multi_relay_status.text())
            self.feedback(req, 0x94, b"\x00", seq=43)
            self.assertIn("已断开", self.w.multi_relay_status.text())
        self.w.on_bytes(multi_encode(0x93, 887, flags=8, payload=struct.pack("<BHHIH",1,1,1,1234,42)))
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData("legacy"))
        self.w.multi_selected_node_id = 887
        self.w.update_multi_target_label()
        self.command(887, b"")
        self.w.mag_mode.click()
        self.assertFalse(self.w.multi_relay_button.isVisible())
        self.assertFalse(self.w.send_multi(0x17))

    def test_older_four_channel_board_never_receives_empty_discharge(self):
        node = 0xbb05
        payload = bytes([4]) + b"".join(struct.pack("<HHIH",1,10,ch+100,2000) for ch in range(4))
        self.w.on_bytes(multi_encode(0x93, node, flags=0x19, payload=payload))
        self.select(node, 5, 2)
        self.assertIn("旧四路", self.w.multi_relay_status.text())
        self.assertFalse(self.w.send_multi(0x17))
        self.assertFalse(self.w.start_multi_relay_discharge())
        self.assertFalse(self.port.writes)

    def test_native_old_mode_five_board_reports_single_state(self):
        self.measurement(5, 55, 3)
        self.select(55, 5, 3)
        self.w.on_bytes(multi_encode(0x94, 55, payload=b"\x00"))
        self.assertIn("旧四路", self.w.multi_relay_status.text())
        self.assertFalse(self.w.start_multi_relay_discharge())
        self.assertFalse(self.port.writes)

    def test_old_mode_five_rejects_channel_opcode_without_retry(self):
        self.measurement(5, 23, 0)
        self.select(23, 5, 0)
        request = self.command(23, b"\x00")
        self.feedback(request, 0x81, b"\x17\x03")
        self.assertIn("旧四路", self.w.multi_relay_status.text())
        self.assertFalse(self.w.start_multi_relay_discharge())
        self.assertEqual(len(self.port.writes), 1)

    def test_hidden_offline_replay_cannot_operate_relay(self):
        self.w.on_serial_state(False, "离线")
        self.w.hide()
        fixture = Path(__file__).parent / "fixtures/seven_modes_uart.jsonl"
        self.w.import_log_text(fixture.read_text(encoding="utf8"))
        self.select(0x1005, 5, 1)
        self.assertFalse(self.w.multi_relay_button.isEnabled())
        self.assertFalse(self.w.start_multi_relay_discharge())
        self.assertFalse(self.w.send_multi(0x17, b"\x01"))
        self.assertFalse(self.port.writes)

    def test_session_reset_releases_port_and_accepts_another_profile(self):
        self.measurement(5, 55, 3)
        self.select(55, 5, 3)
        self.w.mode_panel.duration.setValue(10)
        self.w.mode_panel.pause.setChecked(True)
        self.w.session_reset_button.click()
        self.assertFalse(self.w.worker_thread.isRunning())
        self.w = self.app.delivery_window
        self.app.processEvents()
        self.assertTrue(self.port.closed)
        self.assertFalse(self.port.writes)
        self.assertTrue(self.w.isVisible())
        self.assertFalse(self.w.serial_live or self.w.user_selected_category)
        self.assertFalse(self.w.connect_button.isChecked())
        self.assertFalse(self.w.profile_by_node or self.w.mode_panel.streams or self.w.multi_nodes)
        self.assertFalse(self.w.mode_panel.pause.isChecked())
        self.assertTrue(self.w.ac_mode.isChecked())
        self.assertEqual(self.w.mode_panel.window_for_mode(5), 2)
        self.w.on_serial_state(True, "下一次连接")
        self.measurement(7, 55)
        self.assertTrue(self.w.mag_mode.isChecked())
        self.assertEqual(self.w.mode_panel.selected_keys(), [(55, 7, 0)])
        self.w.on_serial_state(False, "断开")
        fixture = Path(__file__).parent / "fixtures/mode05_slots.jsonl"
        self.w.import_log_text(fixture.read_text(encoding="utf8"))
        self.assertIsNotNone(self.w.last_import_summary)
        self.w.session_reset_button.click()
        self.w = self.app.delivery_window
        self.app.processEvents()
        self.assertIsNone(self.w.last_import_summary)
        self.assertIsNone(self.w.log_source)
        self.assertFalse(self.w.mode_panel.streams)

    def test_lockin_scheduled_frames_plot_and_real_gaps(self):
        panel = self.w.mode_panel
        panel.hold.setChecked(True)
        for mode, max_gap in [(4,8), (5,32), (7,8)]:
            node = 400 + mode
            for idx, when in [(1,1000), (81,2200), (83,2200 + 1000*max_gap),
                              (85,2201 + 2000*max_gap)]:
                self.measurement(mode, node, first=idx, mono=when)
            (self.w.mag_mode if mode == 7 else self.w.dc_mode).click()
            if mode == 7:
                self.w.compatibility_view(7)
            self.select(node, mode, 0)
            panel.duration.setValue(300)
            panel.refresh()
            y = panel.curves[node,mode,0].yData
            self.assertEqual(np.isnan(y).tolist(), [False,False,False,True,False])
        self.w.dc_mode.click()
        for idx, mono in [(0,1000), (80,1010)]:
            self.measurement(3, 303, first=idx, mono=mono)
        self.select(303,3,0)
        panel.refresh()
        self.assertTrue(np.isnan(panel.curves[303,3,0].yData).any())

    def test_direct_current_modes_share_single_adc_window(self):
        panel = self.w.mode_panel
        self.measurement(3, 303)
        self.select(303, 3, 0)
        self.assertEqual(panel.duration.value(), 2)
        self.w.on_bytes(multi_encode(0xa1, 303, payload=bytes(16)))
        self.measurement(4, 304)
        self.w.on_bytes(multi_encode(0xa1, 304, payload=bytes(16)))
        for cycle in range(4):
            for node in range(1, 9):
                for ch in range(4):
                    self.measurement(5, node, ch, first=1000*cycle, mono=16000*cycle+500*node)
        self.select(8, 5, 1)
        self.assertEqual(panel.duration.value(), 2)
        panel.refresh()
        curve = panel.curves[8, 5, 1]
        self.assertEqual(len(curve.yData), 2)  # one older anchor and one visible result
        self.assertTrue(np.isfinite(curve.yData).all())
        left, right = panel.plot.viewRange()[0]
        self.assertAlmostEqual(right - left, 2.0)
        self.assertLess(curve.xData[0], left)
        self.assertAlmostEqual(curve.xData[-1], right)
        panel.duration.setValue(60)
        self.select(303, 3, 0)
        self.assertEqual(panel.duration.value(), 60)
        self.select(304, 4, 0)
        self.assertEqual(panel.duration.value(), 60)
        panel.duration.setValue(1)
        self.select(8, 5, 1)
        self.assertEqual(panel.duration.value(), 1)
        # Rebuilding the node list preserves the common direct-current window.
        panel.populate_modes()
        self.assertEqual(panel.duration.value(), 1)
        self.assertTrue(panel.channel_box.currentData() == (8, 5, 1))

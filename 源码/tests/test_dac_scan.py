"""Exercise four-channel sweeps through the shipping serial reader and writer."""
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
from dac_scan import PARAMETERS
from sensor_waveform_viewer import MultiFrameParser, QtWidgets, multi_encode
from test_dc_channel_controls import MemoryPort
from test_seven_modes import wire
from utc_delivery import DeliveryWindow


class FourChannelScanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.w = DeliveryWindow()
        self.w.show()
        self.w.dc_mode.click()
        self.d = self.w.dac_scan
        self.port = MemoryPort()
        self.w.worker.port = self.port
        self.w.on_serial_state(True, "模拟串口")

    def tearDown(self):
        self.d.close()
        self.w.close()
        self.app.processEvents()

    def open_scan(self, node=0xbb05):
        self.w.on_bytes(wire(5, node=node, timed=False))
        self.assertTrue(self.w.mode_panel.scan_button.isVisible())
        self.w.mode_panel.scan_button.click()
        self.assertTrue(self.d.isVisible())

    def command(self, button):
        self.assertTrue(button.isEnabled(), self.d.status.text())
        self.port.written.clear()
        button.click()
        self.assertTrue(self.port.written.wait(1))
        return MultiFrameParser().feed(self.port.writes[-1])[0]

    @staticmethod
    def event(kind, node, scan, payload, flags=0x41, seq=62):
        return multi_encode(kind, node, scan_id=scan, seq=seq, flags=flags, payload=payload)

    def test_directed_descending_scan_four_curves_duplicate_abort_and_csv(self):
        n1, n2 = 0xbb01, 0xbb05
        self.w.on_bytes(wire(5, node=n1, timed=False))
        self.open_scan(n2)
        self.assertFalse(self.d.start_button.isEnabled())  # multiple nodes require a selection
        self.d.nodes.setCurrentIndex(self.d.nodes.findData(n2))
        args = (1200, 100, 3, 80, 16)
        for spin, value in zip(self.d.fields, args):
            spin.setValue(value)
        start = self.command(self.d.start_button)
        self.assertEqual((start.kind, start.node_id, PARAMETERS.unpack(start.payload)), (0x10, n2, args))
        self.assertFalse(self.d.start_button.isEnabled())
        self.w.on_bytes(self.event(0x80, n2, start.scan_id, b"\x10\x00", 0, start.seq+1 & 65535))
        self.assertIn("等待确认", self.d.status.text())
        self.w.on_bytes(self.event(0x80, n2, start.scan_id, b"\x10\x00", 0, start.seq))
        self.assertIn("已确认", self.d.status.text())
        meta = PARAMETERS.pack(*args) + struct.pack("<H", 1234)
        self.w.on_bytes(self.event(0x90, n2, start.scan_id, meta))
        row1 = struct.pack("<BHIIII", 0, 1200, 12345, 234, 123, 125)
        row2 = struct.pack("<BHIIII", 1, 650, 500, 600, 700, 800)
        p = bytes([2]) + row1 + row2
        self.w.on_bytes(self.event(0x91, n2, start.scan_id, p, 0x49))
        self.w.on_bytes(self.event(0x91, n2, start.scan_id, p, 0x4b))
        self.assertEqual(self.d.curves[0].yData.tolist(), [123.45, 5.0])
        self.assertEqual(self.d.curves[3].xData.tolist(), [1200, 650])
        self.assertEqual(self.d.curves[3].yData.tolist(), [1.25, 8.0])
        self.w.multi_scan_id = (start.scan_id + 51) & 65535
        stop = self.command(self.d.stop_button)
        self.assertEqual((stop.kind, stop.node_id, stop.scan_id, stop.payload), (0x12, n2, start.scan_id, b""))
        self.assertFalse(self.d.stop_button.isEnabled())
        self.w.on_bytes(self.event(0x80, n2, stop.scan_id, b"\x12\x00", 0, stop.seq))
        self.w.on_bytes(self.event(0x92, n2, stop.scan_id, struct.pack("<BHH", 1, 2, 1234)))
        self.assertIn("已停止", self.d.status.text())
        self.assertIn("DAC 1234", self.d.status.text())
        self.assertTrue(self.d.start_button.isEnabled())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"scan.csv"
            self.d.write_csv(path)
            with path.open(encoding="utf-8-sig") as inp:
                rows = list(csv.DictReader(inp))
        self.assertEqual(len(rows), 8)
        self.assertEqual((rows[3]["node_id"], rows[3]["adc_channel"], rows[3]["lockin"]), ("0xBB05","3","1.25"))

    def test_nack_timeout_disconnect_and_passively_monitored_sweep(self):
        self.open_scan()
        start = self.command(self.d.start_button)
        self.w.on_bytes(self.event(0x81, start.node_id, start.scan_id, b"\x10\x06", 0, start.seq))
        self.assertIn("设备忙", self.d.status.text())
        start = self.command(self.d.start_button)
        self.d.selected().deadline = .01
        self.d.tick()
        self.assertIn("超时", self.d.status.text())
        external = (start.scan_id+1) & 65535 or 1
        self.w.on_bytes(self.event(0x90, start.node_id, external, PARAMETERS.pack(0,200,4,20,1)+b"\x00\x00"))
        self.assertFalse(self.d.start_button.isEnabled())
        self.assertFalse(self.d.stop_button.isEnabled())
        self.w.on_bytes(self.event(0xa1, start.node_id, 0, bytes(16), 0))
        self.assertIn("连接中断", self.d.status.text())
        self.assertFalse(self.d.start_button.isEnabled())
        self.assertFalse(self.d.stop_button.isEnabled())

    def test_offline_scan_only_capture_without_live_control(self):
        self.w.on_serial_state(False, "离线")
        node, scan = 45, 78
        packets = (self.event(0x90, node, scan, PARAMETERS.pack(100,200,2,20,1)+b"\x17\x00"),
                   self.event(0x91, node, scan, struct.pack("<BBHIIII",1,0,100,11,21,31,41),0x49),
                   self.event(0x92, node, scan, struct.pack("<BHH",2,1,23)))
        self.w.import_log_text("\n".join(json.dumps({"raw_hex": p.hex()}) for p in packets))
        self.w.mode_panel.scan_button.click()
        self.assertTrue(self.d.isVisible())
        self.assertEqual(self.d.curves[3].yData.tolist(), [.41])
        self.assertIn("扫描异常", self.d.status.text())
        self.assertFalse(self.d.start_button.isEnabled())
        self.assertFalse(self.d.stop_button.isEnabled())
        self.d.start()
        self.d.stop()
        self.assertFalse(self.port.writes)
        self.assertTrue(self.d.export_button.isEnabled())
        self.w.clear_multi_data(reset_nodes=True)
        self.assertFalse(self.d.isVisible())
        self.assertFalse(self.d.runs)

    def test_single_channel_scan_and_independent_discharge_target(self):
        self.w.on_bytes(wire(5, node=0xbb01, timed=False))
        self.open_scan()
        self.d.nodes.setCurrentIndex(self.d.nodes.findData(0xbb05))
        self.d.channels.setCurrentIndex(self.d.channels.findData(2))
        self.assertFalse(self.d.start_button.isEnabled())
        info = struct.pack("<BBBBIBBB", 2, 1, 2, 2, 8000, 5, 4, 3)
        self.w.on_bytes(self.event(0x96, 0xbb05, 0, info, 0))
        self.d.update_buttons()
        start = self.command(self.d.start_button)
        self.assertEqual((start.kind, start.node_id, len(start.payload), start.payload[-1]), (0x10, 0xbb05, 10, 2))
        meta = start.payload[:9] + struct.pack("<H", 999) + b"\x02"
        self.w.on_bytes(self.event(0x90, start.node_id, start.scan_id, meta))
        row = struct.pack("<BBHIIII", 1, 0, 100, 110, 220, 330, 440)
        self.w.on_bytes(self.event(0x91, start.node_id, start.scan_id, row, 0x49))
        self.assertEqual(self.d.curves[2].yData.tolist(), [3.3])
        self.assertFalse(self.d.curves[0].isVisible())
        self.d.channels.setCurrentIndex(self.d.channels.findData(3))
        pulse = self.command(self.d.discharge_button)
        self.assertEqual((pulse.kind, pulse.node_id, pulse.payload), (0x17, 0xbb05, b"\x03"))
        self.assertFalse(self.d.discharge_button.isEnabled())
        self.w.on_bytes(self.event(0x80, pulse.node_id, pulse.scan_id, b"\x17\x00", 0, pulse.seq))
        self.assertIn("已确认", self.d.discharge_status.text())
        self.w.on_bytes(self.event(0x94, pulse.node_id, pulse.scan_id, b"\x01\x03", 1))
        self.assertIn("放电中", self.d.discharge_status.text())
        self.w.on_bytes(self.event(0x94, pulse.node_id, pulse.scan_id, b"\x00\x03", 1, 63))
        self.assertIn("已断开", self.d.discharge_status.text())
        stop = self.command(self.d.stop_button)
        self.assertEqual((stop.node_id, stop.scan_id), (start.node_id, start.scan_id))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"single.csv"
            self.d.write_csv(path)
            with path.open(encoding="utf-8-sig") as inp:
                records = list(csv.DictReader(inp))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["adc_channel"], "2")
        self.d.channels.setCurrentIndex(0)
        self.assertFalse(self.d.discharge_button.isEnabled())
        self.d.channels.setCurrentIndex(1)
        self.w.on_serial_state(False, "断开")
        self.d.discharge()
        self.assertFalse(self.d.discharge_button.isEnabled())

    def test_selected_scan_offline_metadata_and_reset_capabilities(self):
        self.w.on_serial_state(False, "离线")
        node, scan = 45, 78
        packets = (self.event(0x90, node, scan, PARAMETERS.pack(100,200,2,20,1)+b"\x17\x00\x01"),
                   self.event(0x91, node, scan, struct.pack("<BBHIIII",1,0,100,11,21,31,41),0x49),
                   self.event(0x92, node, scan, struct.pack("<BHH",0,1,23)))
        self.w.import_log_text("\n".join(json.dumps({"raw_hex": p.hex()}) for p in packets))
        self.assertEqual(self.d.runs[node, scan].channel, 1)
        self.assertFalse(self.d.discharge_button.isEnabled())
        self.w.node_capabilities[node] = 3
        self.w.clear_multi_data(reset_nodes=True)
        self.assertFalse(self.w.node_capabilities)

    def test_set_save_dac_target_flags_matching_ack_and_busy(self):
        self.w.on_bytes(wire(5, node=0xbb01, timed=False))
        self.open_scan()
        self.d.nodes.setCurrentIndex(self.d.nodes.findData(0xbb05))
        self.d.channels.setCurrentIndex(3)
        self.assertFalse(self.d.set_button.isEnabled())
        info = struct.pack("<BBBBIBBB", 2, 1, 2, 2, 8000, 5, 4, 7)
        self.w.on_bytes(self.event(0x96, 0xbb05, 0, info, 0))
        self.d.update_buttons()
        self.d.dac_value.setValue(12345)
        cmd = self.command(self.d.set_button)
        self.assertEqual((cmd.kind,cmd.node_id,cmd.flags,cmd.payload),(0x11,0xbb05,0,struct.pack('<HB',12345,2)))
        self.assertFalse(self.d.start_button.isEnabled())
        self.assertFalse(self.d.save_button.isEnabled())
        self.w.on_bytes(self.event(0x80,cmd.node_id,cmd.scan_id,b'\x11\x00',0,cmd.seq+1))
        self.assertIn('等待确认',self.d.dac_status.text())
        self.w.on_bytes(self.event(0x80,cmd.node_id,cmd.scan_id,b'\x11\x00',0,cmd.seq))
        self.assertIn('已设置',self.d.dac_status.text())
        self.d.channels.setCurrentIndex(0)
        saved = self.command(self.d.save_button)
        self.assertEqual((saved.flags,saved.payload),(4,struct.pack('<H',12345)))
        self.d.channels.setCurrentIndex(3)
        self.w.on_bytes(self.event(0x80,saved.node_id,saved.scan_id,b'\x11\x00',0,saved.seq))
        self.assertIn('已设置',self.d.dac_status.text())
        self.d.channels.setCurrentIndex(0)
        self.assertIn('已保存',self.d.dac_status.text())
        start=self.command(self.d.start_button)
        self.assertFalse(self.d.set_button.isEnabled())
        self.assertFalse(self.d.save_button.isEnabled())

    def test_dac_save_nack_timeout_disconnect_and_offline(self):
        self.open_scan()
        self.w.node_capabilities[0xbb05]=7
        self.d.update_buttons()
        cmd=self.command(self.d.save_button)
        self.w.on_bytes(self.event(0x81,cmd.node_id,cmd.scan_id,b'\x11\x06',0,cmd.seq))
        self.assertIn('保存失败',self.d.dac_status.text())
        cmd=self.command(self.d.save_button)
        self.d.settings[cmd.node_id,None].deadline=.01
        self.d.tick()
        self.assertIn('确认超时',self.d.dac_status.text())
        cmd=self.command(self.d.save_button)
        self.w.on_serial_state(False,'离线')
        self.assertFalse(self.d.set_button.isEnabled())
        self.assertFalse(self.d.save_button.isEnabled())
        self.assertIn('连接中断',self.d.dac_status.text())

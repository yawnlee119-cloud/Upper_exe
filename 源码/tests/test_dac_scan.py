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
from dac_scan import PARAMETERS, rightmost_dac
from sensor_waveform_viewer import MultiFrameParser, QtWidgets, multi_encode
from test_dc_channel_controls import MemoryPort
from test_mode05_groups import group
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
        info = struct.pack("<BBBBIBBB", 2, 1, 2, 2, 8000, 5, 4, 7)
        for old_info in (info[:-1], info[:-1] + b"\x03"):
            self.w.on_bytes(self.event(0x96, 0xbb05, 0, old_info, 0))
            self.d.update_buttons()
            self.assertFalse(self.d.set_button.isEnabled())
            self.assertFalse(self.d.save_button.isEnabled())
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

    def test_late_serial_attach_allows_targeted_write_and_save(self):
        frames = self.capture_commands()
        node = 0xbb05
        self.w.on_bytes(group(node))
        self.w.mode_panel.scan_button.click()
        self.assertEqual(self.d.nodes.currentData(), node)
        self.assertNotIn(node, self.w.node_capabilities)
        self.d.channels.setCurrentIndex(self.d.channels.findData(2))
        self.d.dac_value.setValue(12345)
        self.assertFalse(frames)
        cmd = self.command(self.d.set_button)
        self.assertEqual((cmd.node_id, cmd.kind, cmd.flags, cmd.payload),
                         (node, 0x11, 0, struct.pack('<HB', 12345, 2)))
        self.batch_feedback(cmd, status=7)
        self.assertIn('不支持', self.d.dac_status.text())
        self.assertEqual(len(frames), 1)
        saved = self.command(self.d.save_button)
        self.assertEqual((saved.node_id, saved.kind, saved.flags, saved.payload),
                         (node, 0x11, 4, cmd.payload))
        self.batch_feedback(cmd)
        self.assertFalse(self.d.save_button.isEnabled())
        self.batch_feedback(saved)
        self.assertIn('已保存', self.d.dac_status.text())

    def test_late_serial_attach_batch_keeps_ack_and_rejection_separate(self):
        for node in (101, 102):
            self.scan_curve(5, node, 1, 100, announce=False)
        self.w.open_dac_scan()
        frames = self.capture_commands()
        self.d.target_y.setValue(.50)
        self.d.uniform_button.click()
        self.assertEqual([f.node_id for f in frames], [101, 102])
        self.batch_feedback(frames[0], status=7)
        for ch in range(4):
            f = frames[1 + ch]
            self.assertEqual((f.node_id, f.kind, struct.unpack('<HB', f.payload)),
                             (102, 0x11, (130 + 2 * ch, ch)))
            self.batch_feedback(f)
        self.assertEqual(len(frames), 5)
        self.assertIn('已确认 4/8 · 异常 4', self.d.batch_status.text())
        self.assertIn('不支持', self.d.batch_status.toolTip())

    def scan_curve(self, mode, node, scan, base, channel=None, reason=0, omit=None, announce=True):
        count = 4 if mode == 5 else 1
        info = struct.pack("<BBBBIBBB", 2, 1, 2, 2, 8000, mode, count, 7)
        if announce:
            self.w.on_bytes(self.event(0x96, node, 0, info, 0))
        self.w.on_bytes(wire(mode, node=node, timed=False))
        flags = 0x41 if mode == 5 else 1
        begin = PARAMETERS.pack(base, base+40, 3, 20, 1) + bytes(2)
        if channel is not None:
            begin += bytes([channel])
        self.w.on_bytes(self.event(0x90, node, scan, begin, flags))
        for i, height in enumerate((0, 100, 0)):
            if i == omit:
                continue
            point = struct.pack("<BBH", 1, i, base + 20*i)
            if count == 4:
                point += struct.pack("<IIII", *(height + 10*ch for ch in range(4)))
            else:
                point += struct.pack("<I", height) + bytes(25)
            self.w.on_bytes(self.event(0x91, node, scan, point, 0x49 if mode == 5 else 0x19))
        self.w.on_bytes(self.event(0x92, node, scan, struct.pack("<BHH", reason, 3, base), flags))

    def capture_commands(self):
        frames = []
        self.w.request_write.connect(lambda raw: frames.extend(MultiFrameParser().feed(raw)))
        return frames

    def batch_feedback(self, frame, status=0, seq=None):
        self.w.on_bytes(self.event(0x81 if status else 0x80, frame.node_id, frame.scan_id,
                                  bytes((frame.kind, status)), 0, frame.seq if seq is None else seq))

    def test_rightmost_interpolation_descending_plateau_and_gap(self):
        for xs in ([10,31,52,73,94], [94,73,52,31,10]):
            points = {i:(x,y) for i,(x,y) in enumerate(zip(xs,(0,100,50,50,0)))}
            self.assertEqual(rightmost_dac(points,0,50), max(xs[2],xs[3],(xs[0]+xs[1]+1)//2))
            self.assertEqual(rightmost_dac(points,0,0),94)
            self.assertIsNone(rightmost_dac(points,0,101))
        self.assertIsNone(rightmost_dac({0:(0,0),2:(100,100)},0,50))

    def test_four_nodes_uniform_dac_and_all_discharge(self):
        nodes = range(500, 504)
        for node in nodes:
            self.scan_curve(5, node, 1, 100*(node-500))
        self.scan_curve(5, 503, 2, 2000, channel=2)
        self.w.open_dac_scan()
        frames = self.capture_commands()
        self.d.target_y.setValue(.50)
        self.d.uniform_button.click()
        self.assertEqual([f.node_id for f in frames], list(nodes))
        self.assertFalse(self.d.discharge_all_button.isEnabled())
        self.batch_feedback(frames[0], seq=frames[0].seq+1)
        self.assertEqual(len(frames),4)
        for i in range(16):
            frame = frames[i]
            ch = i//4
            self.assertEqual((frame.kind,frame.flags,frame.node_id), (0x11,0,nodes[i%4]))
            base = 2000 if ch == 2 and frame.node_id == 503 else 100*(frame.node_id-500)
            self.assertEqual(struct.unpack('<HB',frame.payload),(base+30+2*ch,ch))
            self.batch_feedback(frame)
        self.assertIn("16/16",self.d.batch_status.text())
        frames.clear()
        self.d.discharge_all_button.click()
        self.assertEqual(len(frames),4)
        for i in range(16):
            f=frames[i]
            self.assertEqual((f.kind,f.node_id,f.payload),(0x17,nodes[i%4],bytes([i//4])))
            self.batch_feedback(f)
        self.assertEqual(len({(f.scan_id,f.seq) for f in frames}),16)
        self.assertIn("16/16",self.d.batch_status.text())

    def test_single_mode_batch_and_no_partial_settings(self):
        for node in range(10,18):
            self.scan_curve(4,node,1,100*node,omit=1 if node==17 else None)
        self.w.open_dac_scan()
        frames=self.capture_commands()
        self.d.target_y.setValue(.5)
        self.d.uniform_button.click()
        self.assertFalse(frames)
        self.assertIn("缺少完整扫描",self.d.batch_status.text())
        self.scan_curve(4,17,2,1700)
        self.d.target_y.setValue(2.0)
        self.d.uniform_button.click()
        self.assertFalse(frames)
        self.assertIn("超出",self.d.batch_status.text())
        self.d.target_y.setValue(.5)
        self.d.uniform_button.click()
        self.assertEqual([(f.node_id,struct.unpack('<H',f.payload)[0]) for f in frames],
                         [(n,100*n+30) for n in range(10,18)])
        for f in frames:
            self.batch_feedback(f)
        frames.clear()
        self.d.discharge_all_button.click()
        self.assertEqual([(f.node_id,f.payload) for f in frames],[(n,b'') for n in range(10,18)])

    def test_batch_timeout_disconnect_and_mode_scope(self):
        self.scan_curve(5,100,1,0)
        self.scan_curve(5,101,1,200)
        self.w.open_dac_scan()
        frames=self.capture_commands()
        self.d.target_y.setValue(.50)
        self.d.uniform_button.click()
        self.assertEqual(len(frames),2)
        self.w.on_bytes(self.event(0xa1,100,0,bytes(16),0))
        self.d.batch[4].deadline = 0
        self.d.tick()
        for frame in frames:
            self.batch_feedback(frame)
        self.assertEqual(len(frames),2)
        self.assertIn("异常 8",self.d.batch_status.text())
        self.w.on_bytes(wire(5,node=100,timed=False))
        self.w.node_capabilities[100]=7
        self.d.uniform_button.click()
        self.assertEqual(len(frames),2)
        self.assertIn("缺少完整扫描",self.d.batch_status.text())
        self.w.on_bytes(wire(3,node=103,timed=False))
        self.d.refresh_nodes(103)
        self.assertFalse(self.d.discharge_all_button.isVisible())
        self.d.start_batch(0x17)
        self.assertEqual(len(frames),2)

    def test_batch_uses_last_complete_curve_and_matches_each_device_reply(self):
        self.scan_curve(5,101,1,300)
        self.scan_curve(5,101,2,1000,channel=1,reason=1)
        self.w.open_dac_scan()
        frames=self.capture_commands()
        self.d.target_y.setValue(.50)
        self.w.node_capabilities[101]=3
        self.d.uniform_button.click()
        self.assertFalse(frames)
        self.w.node_capabilities[101]=7
        self.d.uniform_button.click()
        self.batch_feedback(frames[0],status=6)
        self.assertEqual(struct.unpack('<HB',frames[1].payload),(332,1))
        self.batch_feedback(frames[0])
        self.assertEqual(len(frames),2)
        for i in range(1,4):
            self.batch_feedback(frames[i])
        self.assertIn("已确认 3/4 · 异常 1",self.d.batch_status.text())
        self.assertIn("设备忙",self.d.batch_status.toolTip())

"""Cross-check all seven wire formats through the shipping Qt/serial entry point."""
import csv
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sensor_waveform_viewer import QtWidgets, multi_encode, MultiFrameParser
from utc_delivery import DeliveryWindow, SERIAL_BAUD
from mode_view import HEADER, RAW_MODES, decode_measurement

UTC = 1_795_000_000_000


def wire(mode, *, node=None, first=0, channel=0, channels=None, timed=True, state=None,
         mono=1000, values=None, flags=None, epoch=0):
    raw = mode in RAW_MODES
    channels = channels if channels is not None else (4 if mode in (2, 5) else 1)
    values = values or ([120, 2048] if raw else [123456])
    state = (1 if timed else 0) if state is None else state
    stamp = HEADER.pack(UTC if timed else 0, mono, 6, 7, 1132, state, mode, channel, channels,
                        len(values), 8000, first)
    flags = (0x10 if raw else 0x19) if flags is None else flags
    payload = stamp + struct.pack("<" + ("H" if raw else "I") * len(values), *values)
    return multi_encode(0x98 if raw else 0x99, node or (0x1000+mode), flags=flags,
                        seq=(first+epoch) % 65536, payload=payload)


class SevenModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.w = DeliveryWindow()
        self.w.show()
        self.app.processEvents()
        self.w.mode_panel.hold.setChecked(True)

    def tearDown(self):
        self.w.close()
        self.app.processEvents()

    def test_ui_and_baud(self):
        controls = {b.text() for b in self.w.findChildren(QtWidgets.QAbstractButton) if b.isVisible()}
        self.assertTrue({"直流", "交流", "磁场", "Air 调试日志", "蓝牙调试日志"} <= controls)
        self.assertFalse({"粘贴日志", "接线说明", "导出扫描 UTC", "自动检测波特率"} & controls)
        self.assertFalse(self.w.baud_combo.isVisible())
        self.assertTrue(self.w.port_combo.isVisible())
        self.assertGreater(self.w.multi_plot.width(), self.w.width() * .6)
        calls = []
        self.w.request_open.disconnect()
        self.w.request_open.connect(lambda port, baud: calls.append((port, baud)))
        self.w.port_combo.clear()
        self.w.port_combo.addItem("mock","mock")
        self.w.toggle_connection(True)
        self.assertEqual(calls, [("mock", 2_000_000)])

    def test_all_modes_category_selection_and_csv(self):
        self.w.dc_mode.click()
        panel = self.w.mode_panel
        for mode in range(1, 8):
            node = 0x1000 + mode
            channels = 4 if mode in (2, 5) else 1
            info = struct.pack("<BBBBIBB",2, 2 if mode>=6 else 1, 2, 1 if mode in RAW_MODES else 2,
                               8000, mode, channels)
            self.w.on_bytes(multi_encode(0x96, node, payload=info))
            for channel in range(channels):
                frame = wire(mode, channel=channel, timed=False)
                self.w.on_bytes(frame[:11]); self.w.on_bytes(frame[11:])
        self.assertEqual(self.w.current_category(),"直流")
        self.assertEqual(len(panel.streams), 13)
        for category,button,modes in [("交流",self.w.ac_mode,[1,2]), ("直流",self.w.dc_mode,[3,4,5]),
                                      ("磁场",self.w.mag_mode,[6,7])]:
            button.click()
            for mode in modes:
                panel.mode_box.setCurrentIndex(panel.mode_box.findData(mode))
                panel.refresh()
                self.assertEqual(panel.category, category)
                self.assertTrue(panel.curves)
                for key,curve in panel.curves.items():
                    self.assertEqual(key[1], mode)
                    self.assertAlmostEqual(curve.yData[0],120 if mode in RAW_MODES else 1234.56)
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder)/'export.csv'; panel.write_csv(path)
                    with path.open(encoding='utf-8-sig',newline='') as f:rows = list(csv.DictReader(f))
                    self.assertEqual({int(r["mode_id"]) for r in rows}, {mode})
                    self.assertTrue(all(r["sampled_at_utc_us"]=="" for r in rows))
                    self.assertEqual({int(r["adc_channel"]) for r in rows},set(range(4 if mode in (2,5) else 1)))

    def test_timing_reconnect_and_wrapping(self):
        p=self.w.mode_panel
        for first in (0xfffffffe,0,0):
            self.w.on_bytes(wire(6,first=first))
        key=(0x1006,6,0)
        self.assertEqual(len(p.streams[key]),2)
        self.w.on_bytes(multi_encode(0xa1,key[0],payload=bytes(16)))
        self.w.on_bytes(wire(6))
        self.assertEqual(p.streams[key][-1].epoch,1)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'raw.csv';p.write_csv(path)
            with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            self.assertEqual([r["sampled_at_utc_us"] for r in rows[:2]], [str(UTC*1000), str(UTC*1000+125)])
            self.assertEqual([r["adc_raw"] for r in rows[:2]], ["120","2048"])
        self.w.on_bytes(wire(7,node=12));self.w.on_bytes(wire(7,node=13))
        self.assertIn((13,7,0),p.streams)
        self.assertIn((12,7,0),p.streams)

    def test_invalid_semantics_and_four_channel_auxiliary(self):
        for f in [wire(2,channels=1),wire(4,channels=4),wire(1,channel=1),wire(7,flags=0x10),
                  wire(6,flags=0x19),wire(3,state=9),wire(4,values=[1,2])]:
            with self.assertRaises(ValueError):decode_measurement(MultiFrameParser().feed(f)[0])
        for flag in (0x19,0x49):
            self.w.on_bytes(multi_encode(0x91,42,flags=flag,scan_id=flag,
                                         payload=struct.pack("<BBHIIII",1,0,123,10,11,12,13)))
            self.assertEqual(self.w.dac_scan.runs[42, flag].points, {0:(123,10,11,12,13)})
        payload=bytes([4])+b"".join(struct.pack("<HHIH",4,67,3456+i,2300+i) for i in range(4))
        self.w.on_bytes(multi_encode(0x93,42,flags=0x19,payload=payload))
        self.assertEqual(self.w.mode_panel.streams[42,5,3][-1].legacy_adc,2303)

    def test_two_synchronized_nodes_align_despite_different_uplink_slots(self):
        for node, arrival, mono in [(10, 1000.0, 7000), (11, 1002.0, 4000)]:
            self.w.input_timestamp = arrival
            self.w.on_bytes(wire(7, node=node, mono=mono))
        self.w.input_timestamp = None
        panel = self.w.mode_panel
        panel.refresh()
        self.assertAlmostEqual(panel.curves[10, 7, 0].xData[0], panel.curves[11, 7, 0].xData[0])

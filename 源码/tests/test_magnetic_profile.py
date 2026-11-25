from dataclasses import replace
import csv, os, struct, sys, tempfile, unittest
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import sensor_waveform_viewer as v
from utc_delivery import DeliveryWindow
from magnetic_view import decode_wave
UTC=1794268800000

def packet(first=0,count=96,node=0x2345,state=1,seq=1,kind=0x97,block=None,flags=0x10):
    block = first//320+1 if block is None else block
    payload=struct.pack("<QIIIIBIIBB",UTC+first//8,1000+first//8,block,7,110,state,8000,first,1,count)
    payload+=struct.pack("<"+"H"*count,*[32768+i for i in range(count)])
    return v.multi_encode(kind,node,flags=flags,seq=seq,payload=payload)

class MagneticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=v.QtWidgets.QApplication.instance() or v.QtWidgets.QApplication([])
    def setUp(self):self.w=DeliveryWindow();self.w.plot_timer.stop();self.w.magnetic_panel.timer.stop()
    def tearDown(self):self.w.close();self.app.processEvents()
    def feed(self,p):
        for i in range(0,len(p),7):self.w.on_bytes(p[i:i+7])
    def test_auto_type_and_waveform(self):
        info=bytes([1,2,2,1])+struct.pack("<I",8000)
        self.feed(v.multi_encode(0x96,0x2345,payload=info));self.feed(packet())
        self.assertEqual(self.w.profile_type,2);self.assertEqual(self.w.content_stack.currentIndex(),2)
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
    def test_no_utc_still_streams(self):
        self.feed(packet(state=0));self.assertEqual(self.w.total_samples,96)
        self.assertFalse(self.w.multi_nodes[0x2345].sample_time.valid)
    def test_duplicate_and_missing_samples(self):
        self.feed(packet());self.feed(packet());self.feed(packet(192,seq=3))
        self.assertEqual(self.w.total_samples,192);self.assertEqual(self.w.magnetic_panel.gaps,96)
        self.assertEqual(self.w.magnetic_panel.duplicates,1)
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
        x,y=p.curve.getData()
        self.assertEqual((p.received_samples,p.gaps,p.capture_gaps,p.duplicates),(16000,0,0,0))
        self.assertEqual(len(x),16000)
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

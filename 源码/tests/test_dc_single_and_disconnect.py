import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import sys, struct, unittest, tempfile, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utc_delivery import DeliveryWindow
from sensor_waveform_viewer import QtWidgets, MultiFrameParser, multi_encode
from test_dc_channel_controls import MemoryPort
from test_seven_modes import wire


class SingleDcAndDisconnect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.w=DeliveryWindow();self.w.show();self.port=MemoryPort()
        self.w.worker.port=self.port;self.w.on_serial_state(True,'模拟')

    def tearDown(self):self.w.close();self.app.processEvents()

    def command(self,button):
        self.assertTrue(button.isEnabled())
        self.port.written.clear();button.click();self.assertTrue(self.port.written.wait(1))
        return MultiFrameParser().feed(self.port.writes[-1])[0]

    def reply(self,req,kind=0x80,code=0,seq=None):
        self.w.on_bytes(multi_encode(kind,req.node_id,scan_id=req.scan_id,
            seq=req.seq if seq is None else seq,payload=bytes([req.kind,code])))

    def test_both_single_dc_modes_scan_set_save_stop_discharge_and_utc_csv(self):
        w=self.w;d=w.dac_scan
        for mode in (3,4):
            node=300+mode;w.on_bytes(wire(mode,node=node,timed=False));w.dc_mode.click()
            w.mode_panel.mode_box.setCurrentIndex(w.mode_panel.mode_box.findData(mode))
            w.mode_panel.channel_box.setCurrentIndex(1)
            w.open_dac_scan()
            self.assertEqual(d.nodes.currentData(),node)
            self.assertEqual(d.channels.count(),1)
            self.assertIsNone(d.channels.currentData())
            d.dac_value.setValue(1234)
            for save,button in [(False,d.set_button),(True,d.save_button)]:
                req=self.command(button)
                self.assertEqual((req.kind,req.node_id,req.payload,req.flags),(0x11,node,b'\xd2\x04',4 if save else 0))
                self.reply(req,seq=req.seq+1);self.assertFalse(d.start_button.isEnabled())
                self.reply(req);self.assertIn('已保存' if save else '已设置',d.dac_status.text())
            d.fields[2].setValue(2)
            start=self.command(d.start_button)
            self.assertEqual(len(start.payload),9);self.assertEqual(start.node_id,node)
            self.reply(start)
            begin=start.payload+struct.pack('<H',1234)
            w.on_bytes(multi_encode(0x90,node,flags=1,scan_id=start.scan_id,payload=begin))
            stamp=struct.pack('<QIIIIB',1795564800000,100,12,2,10,1)
            p=b'\x01'+struct.pack('<BHI',0,1000,12345)+stamp
            w.on_bytes(multi_encode(0x91,node,flags=0x19,scan_id=start.scan_id,seq=2,payload=p))
            w.on_bytes(multi_encode(0x91,node,flags=0x1b,scan_id=start.scan_id,seq=2,payload=p))
            self.assertEqual(d.curves[0].yData.tolist(),[123.45])
            self.assertEqual([c.isVisible() for c in d.curves],[True,False,False,False])
            self.assertFalse(d.set_button.isEnabled())
            discharge=self.command(d.discharge_button)
            self.assertEqual((discharge.kind,discharge.node_id,discharge.payload),(0x17,node,b''))
            stop=self.command(d.stop_button);self.assertEqual((stop.kind,stop.scan_id),(0x12,start.scan_id))
            self.reply(stop)
            w.on_bytes(multi_encode(0x92,node,flags=1,scan_id=start.scan_id,payload=struct.pack('<BHH',1,1,1234)))
            self.assertIn('已停止',d.status.text());self.assertTrue(d.save_button.isEnabled())
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'scan.csv';d.write_csv(path)
                with path.open(encoding='utf-8-sig') as saved:
                    rows=list(csv.DictReader(saved))
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0]['adc_channel'],'0')
                self.assertEqual(rows[0]['sampled_at_utc_ms'],'1795564800000')
                self.assertEqual(rows[0]['lockin'],'123.45')

    def test_disconnect_target_ack_then_real_disconnect_preserves_other_nodes(self):
        w=self.w
        for node in (501,502):w.on_bytes(wire(5,node=node,timed=False))
        w.dc_mode.click();w.update_disconnect_controls()
        self.assertEqual(w.disconnect_nodes.currentData(),501)
        w.disconnect_nodes.setCurrentIndex(w.disconnect_nodes.findData(502))
        req=self.command(w.disconnect_button)
        self.assertEqual((req.kind,req.node_id,req.payload),(0x16,502,b''))
        self.reply(req,seq=req.seq+1);self.assertEqual(w.disconnect_status.text(),'等待确认')
        self.reply(req);self.assertIn('等待断开',w.disconnect_status.text())
        self.assertTrue(w.multi_nodes[502].online)
        w.on_bytes(multi_encode(0xA1,502,payload=bytes([0,1,0,0,0,0,0,0,0x16])+bytes(7)))
        self.assertEqual(w.disconnect_status.text(),'已断开')
        self.assertFalse(w.multi_nodes[502].online)
        self.assertTrue(w.multi_nodes[501].online)
        self.assertTrue(any(k[0]==502 for k in w.mode_panel.streams))
        self.assertFalse(w.disconnect_button.isEnabled())

    def test_disconnect_all_modes_nack_timeout_and_offline(self):
        w=self.w
        for mode in range(1,8):
            node=600+mode;w.on_bytes(wire(mode,node=node,timed=False))
            (w.ac_mode if mode in (1,2) else w.dc_mode if mode in (3,4,5) else w.mag_mode).click()
            w.disconnect_nodes.setCurrentIndex(w.disconnect_nodes.findData(node))
            req=self.command(w.disconnect_button)
            self.assertEqual(req.node_id,node)
            self.reply(req,kind=0x81,code=6);self.assertIn('断开失败',w.disconnect_status.text())
            self.assertTrue(w.disconnect_button.isEnabled())
        req=self.command(w.disconnect_button)
        w.release_requests[req.node_id]['deadline']=0;w.update_disconnect_controls()
        self.assertEqual(w.disconnect_status.text(),'断开超时')
        self.assertTrue(w.disconnect_button.isEnabled())
        w.on_serial_state(False,'断开');self.assertFalse(w.disconnect_button.isEnabled())

    def test_discovery_node_can_be_disconnected(self):
        w=self.w
        p=bytes([2,1])+bytes(11)+bytes([2,6,1])
        w.on_bytes(multi_encode(0xA1,777,payload=p));w.mag_mode.click()
        w.update_disconnect_controls();w.disconnect_nodes.setCurrentIndex(w.disconnect_nodes.findData(777))
        self.assertFalse(w.multi_nodes[777].online)
        self.assertEqual(self.command(w.disconnect_button).node_id,777)

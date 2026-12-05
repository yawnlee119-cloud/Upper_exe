from dataclasses import replace
from datetime import datetime, timezone
import csv, os, struct, sys, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import sensor_waveform_viewer as v
from utc_delivery import DeliveryWindow
from magnetic_view import decode_wave
from tmr_current_view import TMR_CURRENT_VIEW
from tmr_wireless import CAPTURE, COMMAND, META, POT, REPLY, SET_SENS, STATUS, WAVE
UTC=1794268800000

def packet(first=0,count=96,node=0x2345,state=1,seq=1,kind=0x97,block=None,flags=0x10,value_step=1):
    block = first//320+1 if block is None else block
    payload=struct.pack("<QIIIIBIIBB",UTC+first//8,1000+first//8,block,7,110,state,8000,first,1,count)
    payload+=struct.pack("<"+"H"*count,*[32768+i*value_step for i in range(count)])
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
    def test_tmr_uses_shared_stream_and_requires_new_range_after_reconnect(self):
        for i in range(8):
            self.feed(packet(i * 96, seq=i + 1))
        panel = self.w.tmr_current_panel
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData(TMR_CURRENT_VIEW))
        panel.set_live_connected(True)
        panel.refresh()
        self.assertIsNone(panel.reading)
        self.assertIsNone(panel.curve.yData)
        self.assertIn("mA", panel.plot.getAxis("left").labelText)
        self.assertFalse(panel.export.isEnabled())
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
        self.assertEqual(len(panel.curve.yData), 256)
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
        self.assertEqual(len(panel.record.reading.wave_ma), 256)

    def test_command_bar_keeps_wireless_and_direct_modes_in_compact_layout(self):
        self.w.show()
        if not self.w.mag_mode.isChecked():
            self.w.mag_mode.click()
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData(TMR_CURRENT_VIEW))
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
        self.w.mag_mode.setChecked(True)
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData(TMR_CURRENT_VIEW))
        sent = []
        self.w.request_write.connect(sent.append)
        self.w.on_serial_state(True, "mock relay")
        node = 0x2345
        self.feed(packet(node=node))
        self.w.poll_tmr_wireless()
        link = self.w.tmr_current_panel.wireless
        self.assertEqual(link.pending.payload, bytes([STATUS]))
        ident = link.pending.ident
        self.feed(v.multi_encode(REPLY, node, scan_id=ident, seq=0,
                                 payload=struct.pack("<BBH", STATUS, 0, 32)))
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
        self.assertEqual(len(self.w.tmr_current_panel.reading.wave_ma), 256)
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

    def test_wireless_pot_commands_preserve_manual_range_and_validate_saved_reply(self):
        self.w.mag_mode.setChecked(True)
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData(TMR_CURRENT_VIEW))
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
        self.assertEqual(link.pending.payload[0], CAPTURE)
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
        self.w.mag_mode.setChecked(True)
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData(TMR_CURRENT_VIEW))
        self.w.on_serial_state(True, "mock relay")
        self.feed(packet(node=0xE9F9))
        self.w.poll_tmr_wireless()
        panel = self.w.tmr_current_panel
        link = panel.wireless
        self.assertEqual(link.pending.payload, bytes([STATUS]))

        def reply(op, result, sens):
            self.feed(v.multi_encode(REPLY, 0xE9F9, scan_id=link.pending.ident, seq=0,
                                     payload=struct.pack("<BBH", op, result, sens)))

        reply(STATUS, 0, 0)
        self.w.poll_tmr_wireless()
        self.assertEqual(link.pending.payload, struct.pack("<BH", SET_SENS, 32))
        reply(SET_SENS, 1, 0)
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
            self.assertIn("换档未确认", panel.metrics.full_text)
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
        self.assertEqual(len(panel.curve.yData), 256)

    def test_tmr_uses_board_range_and_preserves_wave_across_missing_samples(self):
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
        self.w.mag_mode.setChecked(True)
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData(TMR_CURRENT_VIEW))
        self.w.on_serial_state(True, "mock COM")
        clock = self.w.tmr_current_panel.clock_state
        self.assertIn("等待接收器确认", clock.text())
        status = struct.pack("<QIIIIB", UTC, 123, 0, 7, 100, 1)
        self.feed(v.multi_encode(0x95, 0, flags=0x40, payload=status))
        self.assertIn("等待采集板", clock.text())
        self.feed(packet())
        local_time = datetime.fromtimestamp(UTC / 1000, timezone.utc).astimezone()
        self.assertEqual(clock.text(), f"已对时 · {local_time:%Y-%m-%d %H:%M:%S}（本地）")
        self.assertIn("+00:00", self.w.sample_time_label.text())
        self.w.tmr_current_panel.refresh()
        self.assertIn("等待确认档位", self.w.tmr_current_panel.link_state.text())
        self.w.multi_nodes[0x2345].last_seen = time.time() - 6
        self.w.check_input_health()
        self.assertIn("等待采集板", clock.text())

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
        self.w.mag_mode.setChecked(True)
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData(TMR_CURRENT_VIEW))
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
        self.w.mag_mode.setChecked(True)
        self.w.submode_box.setCurrentIndex(self.w.submode_box.findData(TMR_CURRENT_VIEW))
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

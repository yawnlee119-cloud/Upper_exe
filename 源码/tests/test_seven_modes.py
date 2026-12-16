"""Cross-check all seven wire formats through the shipping Qt/serial entry point."""
import csv
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sensor_waveform_viewer import QtWidgets, multi_encode, MultiFrameParser
from utc_delivery import DeliveryWindow, LEGACY_VIEW, SERIAL_BAUD
from mode_view import HEADER, RAW_MODES, decode_measurement
from tmr_current_view import TMR_CURRENT_VIEW
from tmr_wireless import (CAPTURE, COMMAND, META, RAW_CAPTURE, RAW_PARTS, RAW_POINTS,
                          RAW_WAVE, REPLY, SET_MODE, STATUS, WAVE)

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
        self.assertTrue({"直流", "交流", "磁场", "电流", "Air 调试日志", "蓝牙调试日志"} <= controls)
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

    def test_send_tmr_ble_mode_from_command_bar_and_lockin_node_menu(self):
        window = self.w
        window.mag_mode.setChecked(True)
        self.select_view(TMR_CURRENT_VIEW)
        window.on_serial_state(True, "mock receiver")
        sent = []
        window.request_write.connect(sent.append)
        window.on_bytes(multi_encode(0x96, 0xDC80, payload=bytes([1, 2, 2, 1]) + struct.pack("<I", 8000)))
        node = window.ensure_multi_node(0xDC80)
        node.online = True
        window.update_disconnect_controls()
        self.assertTrue(window.tmr_workspace_mode.isVisible())
        self.assertTrue(window.tmr_current_panel.serial_commands.send("SET BLE 07"))
        frame = MultiFrameParser().feed(sent[-1])[0]
        self.assertEqual((frame.node_id, frame.kind, frame.payload), (0xDC80, COMMAND, bytes([SET_MODE, 7])))
        window.on_bytes(multi_encode(REPLY, 0xDC80, scan_id=frame.scan_id, seq=0,
                                     payload=struct.pack("<BBH", SET_MODE, 0, 7)))
        self.assertEqual(window.tmr_mode_pending, {})
        self.assertIn("受理模式 07", window.statusBar().currentMessage())

        window.mag_mode.click()
        self.select_view(7)
        window.on_bytes(wire(7, node=0xDC80))
        window.on_bytes(wire(7, node=0xE9F9))
        window.disconnect_nodes.setCurrentIndex(window.disconnect_nodes.findData(0xE9F9))
        self.assertTrue(window.tmr_mode_button.isEnabled())
        window.tmr_mode_button.menu().actions()[0].trigger()
        frame = MultiFrameParser().feed(sent[-1])[0]
        self.assertEqual((frame.node_id, frame.kind, frame.payload), (0xE9F9, COMMAND, bytes([SET_MODE, 6])))
        window.ac_mode.click()
        self.assertFalse(window.tmr_mode_button.isVisible())
        self.assertFalse(window.send_tmr_mode(7))

    def test_tmr_workspace_plots_and_records_each_mode7_node(self):
        mode = self.w.tmr_current_panel.acquisition.mode
        mode.setCurrentIndex(mode.findData("fast"))  # legacy preview fixture
        multi = self.w.tmr_multi_view.acquisition.mode
        multi.setCurrentIndex(multi.findData("fast"))
        window = self.w
        window.mag_mode.setChecked(True)
        self.select_view(TMR_CURRENT_VIEW)
        window.on_serial_state(True, "mock receiver")
        view = window.tmr_multi_view
        for node in (0xDC80, 0xE9F9):
            window.on_bytes(wire(7, node=node))
        self.assertIs(window.content_stack.currentWidget(), view)
        _, nodes = window.online_tmr_nodes()
        self.assertEqual(nodes, [0xDC80, 0xE9F9])
        view.update_nodes(nodes)
        view.periodic.setChecked(True)
        for index, node in enumerate(nodes):
            link = view.links[node]
            link.supported = True
            code = (1200, 1600)[index]
            header = META.pack(UTC, 100, 1, 7, 100, 1, 32, 4, 8192 * 8192,
                               (8192**2 + code**2) * 8192)
            if index == 0:
                link.send(bytes([RAW_CAPTURE, 0, link.raw_chunk_size]), 100.0)
                samples = [8192 + code, 8192 - code] * 4096
                parts = [header]
                for i in range(0, len(samples), RAW_POINTS):
                    values = samples[i:i + RAW_POINTS]
                    parts.append(struct.pack(f"<{len(values)}H", *values))
                kind = RAW_WAVE
            else:
                link.send(bytes([CAPTURE, 255]), 100.0)
                parts = [header + struct.pack("<80H", *([32768 + code, 32768 - code] * 40))] * 8
                kind = WAVE
            for fragment, payload in enumerate(parts):
                view.accept(MultiFrameParser().feed(multi_encode(
                    kind, node, scan_id=link.pending.ident, seq=fragment, payload=payload))[0],
                    100.0 + fragment * 0.1)
        self.assertEqual([len(curve.yData) for _, curve in view.plots], [8192, 640])
        self.assertEqual([record.source for record in view.history], ["0xDC80"])
        self.assertNotIn("0xE9F9 · 已保存", view.record_status.full_text)
        self.assertIsNone(view.links[0xE9F9].raw_supported)
        self.assertAlmostEqual(view.latest[0xDC80].reading.rms_ma,
                               3.344325193112923 * (1200 * 3000 / 16380) - 0.8281115076791841)
        self.assertAlmostEqual(view.latest[0xE9F9].reading.rms_ma,
                               3.452620342341631 * (1600 * 3000 / 16380) - 1.2352550671158327)
        self.assertIn("TMR2103", view.plots[0][0].text())
        self.assertIn("TMR2103", view.plots[1][0].text())
        self.assertEqual(view.links[0xDC80].fixed, 32)
        self.assertIsNone(view.links[0xDC80].auto_target)
        self.assertEqual(view.links[0xE9F9].fixed, 32)
        self.assertIsNone(view.links[0xE9F9].auto_target)
        view.table.selectRow(0)
        self.assertEqual(len(view.bars.opts["height"]), 20)

        sent = []
        window.request_write.connect(sent.append)
        window.disconnect_nodes.setCurrentIndex(window.disconnect_nodes.findData(0xDC80))
        window.tmr_workspace_mode.setCurrentIndex(0)
        window.request_tmr_workspace(0)
        single = window.tmr_current_panel
        self.assertIs(window.content_stack.currentWidget(), single)
        self.assertIs(single.wireless, view.links[0xDC80])
        self.assertEqual(single.reading.rms_ma, view.latest[0xDC80].reading.rms_ma)
        self.assertIn("0xDC80", single.title.full_text)
        self.assertFalse(single.gain.isEnabled())
        self.assertEqual(single.gain.currentData(), 32)
        self.assertEqual(single.wireless.fixed, 32)
        window.disconnect_nodes.setCurrentIndex(window.disconnect_nodes.findData(0xE9F9))
        self.assertEqual(single.reading.rms_ma, view.latest[0xE9F9].reading.rms_ma)
        self.assertIn("0xE9F9", single.title.full_text)
        self.assertEqual(single.range_state.text(), "TMR2103 · SENS 0032 · 固定")
        self.assertFalse(single.gain.isEnabled())
        self.assertEqual(single.gain.currentData(), 32)
        self.assertTrue(single.send_wireless_entry(["STATUS"]))
        self.assertTrue(view.links[0xE9F9].query_status)
        self.assertFalse(view.links[0xDC80].query_status)

        window.tmr_workspace_mode.setCurrentIndex(1)
        window.request_tmr_workspace(1)
        self.assertEqual([len(curve.yData) for _, curve in view.plots], [8192, 640])
        self.assertEqual(sent, [])

        window.tmr_workspace_mode.setCurrentIndex(0)
        window.request_tmr_workspace(0)
        window.disconnect_nodes.setCurrentIndex(window.disconnect_nodes.findData(0xDC80))
        window.multi_nodes[0xDC80].online = False
        window.update_disconnect_controls()
        self.assertIsNone(single.reading)
        self.assertIn("0xDC80", single.title.full_text)
        self.assertEqual(single.link_state.text(), "节点离线")
        self.assertFalse(single.send_wireless_entry(["STATUS"]))

    def test_tmr_multi_recovers_after_a_node_times_out_during_status(self):
        view = self.w.tmr_multi_view
        self.w.content_stack.setCurrentWidget(view)
        dc80, e9f9 = 0xDC80, 0xE9F9
        view.update_nodes([dc80, e9f9])
        missing, live = view.links[dc80], view.links[e9f9]
        view.acquisition.mode.setCurrentIndex(view.acquisition.mode.findData("fast"))
        missing.raw_supported = live.raw_supported = False  # Both fixtures send legacy previews.
        parser = MultiFrameParser()
        meta = META.pack(UTC, 100, 1, 7, 100, 1, 32, 4, 8192 * 8192, (8192**2 + 100**2) * 8192)
        pieces = meta + struct.pack("<80H", *([32868, 32668] * 40))

        def receive(kind, link, now, seq, payload):
            frame = multi_encode(kind, link.node, scan_id=link.pending.ident, seq=seq, payload=payload)
            view.accept(parser.feed(frame)[0], now)

        view.tick(100.0)
        self.assertEqual(missing.pending.payload, bytes([STATUS]))
        self.assertEqual(live.pending.payload, bytes([STATUS]))
        receive(REPLY, live, 100.1, 0, struct.pack("<BBH", STATUS, 0, 32))
        view.tick(100.1)
        self.assertEqual(live.pending.payload, bytes([CAPTURE, 255]))
        for seq in range(8):
            receive(WAVE, live, 100.3, seq, pieces)
        self.assertEqual(len(view.plots[1][1].yData), 640)
        self.assertIsNone(missing.supported)

        view.tick(missing.pending.deadline + 0.01)
        view.tick(missing.pending.deadline + 0.01)
        self.assertIsNone(missing.supported)
        self.assertIn("自动重试", view.plots[0][0].text())

        now = missing.next_capture + 0.01
        view.tick(now)
        self.assertEqual(missing.pending.payload, bytes([STATUS]))
        receive(REPLY, missing, now, 0, struct.pack("<BBH", STATUS, 0, 32))
        view.tick(now)
        for seq in range(8):
            receive(WAVE, missing, now + 0.7, seq, pieces)
        self.assertEqual(len(view.plots[0][1].yData), 640)
        self.assertEqual(set(view.latest), {dc80, e9f9})

    def test_tmr_multi_manual_capture_reports_each_missing_group_without_recording(self):
        view = self.w.tmr_multi_view
        self.w.content_stack.setCurrentWidget(view)
        view.update_nodes([0xDC80, 0xDC7A])
        for link in view.links.values():
            link.supported = True
            link.actual_sens = 512
            link.fixed = 512
        view.links[0xDC7A].raw_supported = False
        view.redraw()
        view.capture.click()
        self.assertEqual(view.manual_nodes, {0xDC80})
        self.assertIn("0xDC7A · 当前只有 640 点预览，本组未保存", view.record_status.full_text)

        link = view.links[0xDC80]
        view.tick(100.0)
        request = link.pending
        self.assertEqual(request.payload, bytes([RAW_CAPTURE, 0, link.raw_chunk_size]))
        frame = multi_encode(RAW_WAVE, link.node, scan_id=request.ident, seq=1,
                             payload=bytes(RAW_POINTS * 2))
        view.accept(MultiFrameParser().feed(frame)[0], 100.1)
        for _ in range(link.capture_retries + 1):
            view.tick(request.deadline + 0.01)

        self.assertEqual(view.history, [])
        self.assertFalse(view.manual_nodes)
        self.assertIn(f"0xDC80 · 原始波形接收超时（1/{RAW_PARTS} 片），本组未保存",
                      view.record_status.full_text)
        self.assertTrue(view.capture.isEnabled())

    def test_tmr_workspace_migrates_legacy_modes_once(self):
        window = self.w
        window.mag_mode.setChecked(True)
        self.select_view(TMR_CURRENT_VIEW)
        window.on_serial_state(True, "mock receiver")
        window.tmr_workspace_mode.setCurrentIndex(1)
        window.request_tmr_workspace(1)
        now = window.tmr_switch_deadline - 50.0
        with patch.object(window, "send_tmr_mode", return_value=True) as send, \
                patch.object(window, "release_node", return_value=True) as release:
            window.advance_tmr_workspace(now, 0xDC80, [])
            send.assert_called_once_with(7, 0xDC80)
            deadline = window.tmr_switch_deadline
            window.content_stack.setCurrentWidget(window.magnetic_panel)
            window.update_tmr_wireless()
            window.update_page()
            self.assertEqual(window.tmr_switch_deadline, deadline)
            self.assertIs(window.content_stack.currentWidget(), window.tmr_multi_view)
            window.advance_tmr_workspace(now, None, [0xDC80])
            release.assert_not_called()
            window.advance_tmr_workspace(now + 1.3, None, [0xDC80])
            release.assert_not_called()
            window.advance_tmr_workspace(now + 2.0, 0xE9F9, [])
            send.assert_called_with(7, 0xE9F9)
            window.advance_tmr_workspace(now + 3.0, None, [0xE9F9])
            release.assert_not_called()
            window.advance_tmr_workspace(now + 4.0, None, [0xDC80, 0xE9F9])
            self.assertEqual(window.tmr_switch_deadline, 0.0)

            window.tmr_workspace_mode.setCurrentIndex(0)
            window.request_tmr_workspace(0)
            window.advance_tmr_workspace(now + 5.0, None, [0xDC80, 0xE9F9])
            self.assertEqual([call.args for call in send.call_args_list],
                             [(7, 0xDC80), (7, 0xE9F9)])
            self.assertIs(window.content_stack.currentWidget(), window.tmr_current_panel)
            self.assertEqual(window.tmr_switch_deadline, 0.0)

    def test_air_status_session_and_expiry(self):
        from air_status import WIRE, TIMEOUT
        a = self.w.air_status
        def report(mqtt, gnss, rx, frames, discarded):
            payload = WIRE.pack(1,mqtt,gnss,1,6,5,2000000,rx,frames,discarded,17,4)
            return multi_encode(0xA4,0,scan_id=0,payload=payload)
        self.w.on_serial_state(True,"test")
        self.w.on_bytes(multi_encode(0xA3,0,scan_id=0,payload=bytes([0,0x18,0,0,0,34,0,0,0])))
        a.refresh()
        self.assertIn("仅见授时报文",a.text())
        self.w.on_bytes(report(1,0,3015,0,3015))
        self.assertIn("无有效帧",a.text())
        self.assertEqual(a.fields["MQTT 连接"].text(),"已连接")
        self.w.on_bytes(report(1,2,4000,15,3015))
        self.assertIn("已连接",a.text())
        self.assertEqual(a.fields["GNSS 授时"].text(),"保持")
        self.assertEqual(a.fields["MQTT 已确认"].text(),"4 批")
        self.assertFalse(self.w.multi_nodes)
        a.received -= TIMEOUT
        a.refresh()
        self.assertIn("状态超时",a.text())
        self.assertEqual(a.fields["MQTT 连接"].text(),"—")
        self.w.on_serial_state(False,"")
        self.assertIn("串口未连接",a.text())
        self.w.import_log_text('{"raw_hex":"'+report(1,1,100,1,0).hex()+'"}')
        self.assertIn("日志回放",a.text())
        self.assertIsNone(a.snapshot)

    def select_view(self, mode):
        if mode == TMR_CURRENT_VIEW:
            self.w.current_mode.click()
            return
        box = self.w.submode_box
        index = 0 if mode is None else box.findData(mode)
        self.assertGreaterEqual(index, 0)
        box.setCurrentIndex(index)

    def test_data_note_follows_visible_format(self):
        w = self.w
        self.assertTrue(w.data_note.isHidden())
        for button, mode, description in (
                (w.ac_mode, 1, "逐点"), (w.ac_mode, 2, "每帧一路"),
                (w.dc_mode, 3, "逐点"), (w.dc_mode, 4, "按节点"),
                (w.dc_mode, 5, "分通道"), (w.mag_mode, 6, "组间空档"),
                (w.mag_mode, 7, "参考频率")):
            button.click()
            self.select_view(mode)
            self.assertTrue(w.data_note.isVisible())
            self.assertIn(description, w.data_note.text())
            self.assertFalse(w.data_note.wordWrap())
        self.select_view(LEGACY_VIEW)
        self.assertIn("8 kHz", w.data_note.text())
        w.dc_mode.click()
        self.select_view(None)
        w.on_bytes(multi_encode(0x93, 0x1234, payload=b'\x01' + struct.pack('<HHHH', 1, 10, 20, 30)))
        self.assertIn("16 位值直接使用", w.data_note.text())
        self.select_view(4)  # The mode 04 selector also accepts legacy single-channel boards.
        self.assertIn("16 位值直接使用", w.data_note.text())
        w.multi_plot_tabs.setCurrentIndex(1)
        self.assertIn("横轴为 DAC 码", w.data_note.text())
        self.select_view(None)
        w.multi_plot_tabs.setCurrentIndex(0)
        w.on_bytes(wire(5, node=0x4567))
        self.assertIn("分通道", w.data_note.text())

    def test_multi_adc_mask_filters_existing_and_incoming_values_by_node(self):
        p = self.w.mode_panel
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wave.csv"
            for mode, category in ((2, self.w.ac_mode), (5, self.w.dc_mode)):
                category.click()
                self.select_view(mode)
                for node in (11, 12):
                    for ch in range(4):
                        self.w.on_bytes(wire(mode, node=node, channel=ch, timed=False))
                p.refresh()
                target = (11, mode, 1)
                i = next(i for i in range(p.analysis.track.count()) if p.analysis.track.itemData(i) == target)
                p.analysis.track.setCurrentIndex(i)
                self.assertTrue(p.mask_button.isVisible())
                p.mask_button.click()
                self.w.on_bytes(wire(mode, node=11, channel=1, first=2, mono=1010, timed=False))
                p.refresh()
                self.assertNotIn(target, p.curves)
                self.assertNotIn(target, p.analysis.traces)
                self.assertIn((12, mode, 1), p.curves)
                self.assertEqual(len(p.curves), 7)
                p.write_csv(path)
                with path.open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual({(int(r["node_id"], 16), int(r["mode_id"]), int(r["adc_channel"]))
                                  for r in rows}, set(p.curves))
                self.assertEqual(len(rows), 7 * (2 if mode == 2 else 1))
                i = next(i for i in range(p.channel_box.count()) if p.channel_box.itemData(i) == target)
                p.channel_box.setCurrentIndex(i)
                self.assertIn("已屏蔽", p.channel_box.currentText())
                self.assertEqual(p.selected_keys(), [])
                self.assertEqual(p.mask_button.text(), "取消屏蔽")
                p.mask_button.click()
                self.assertEqual(len(p.curves), 8)
                p.write_csv(path)
                with path.open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                restored = [r for r in rows if int(r["node_id"],16) == 11 and r["adc_channel"] == "1"]
                self.assertEqual(len(restored), 4 if mode == 2 else 2)
                for node in (11, 12):
                    self.w.on_bytes(multi_encode(0xA1, node, payload=bytes(16)))

    def test_mask_while_paused_restore_all_hidden_and_reset(self):
        p = self.w.mode_panel
        self.w.dc_mode.click()
        self.select_view(5)
        for ch in range(4):
            self.w.on_bytes(wire(5, node=11, channel=ch, timed=False))
        p.refresh()
        p.pause.setChecked(True)
        self.w.on_bytes(wire(5, node=11, channel=0, first=1, mono=1100,
                             values=[555555], timed=False))
        for _ in range(4):
            self.assertTrue(p.mask_button.isEnabled())
            p.mask_button.click()
        self.assertFalse(p.selected_keys())
        self.assertFalse(p.curves)
        self.assertFalse(p.analysis.traces)
        self.assertFalse(p.mask_button.isEnabled())
        p.channel_box.setCurrentIndex(1)
        p.mask_button.click()
        key = (11, 5, 0)
        self.assertEqual(p.curves[key].yData.tolist(), [1234.56])
        p.pause.setChecked(False)
        p.refresh()
        self.assertEqual(p.curves[key].yData.tolist(), [1234.56, 5555.55])
        self.w.ac_mode.click()
        self.select_view(1)
        self.assertFalse(p.mask_button.isVisible())
        self.w.dc_mode.click()
        self.assertEqual(p.selected_keys(), [key])
        p.reset()
        self.assertFalse(p.masked_keys)

    def old_single(self, node=0x9301, seq=1):
        self.w.on_bytes(multi_encode(0x93, node, flags=9,
            payload=struct.pack("<BHHIH", 1, seq, 1234, 15000, 2048)))

    def test_submode_options_before_data_and_per_category_selection(self):
        w = self.w
        for button, modes in ((w.ac_mode, [1, 2, 9]), (w.dc_mode, [3, 4, 5]), (w.mag_mode, [6, 7])):
            button.click()
            self.assertEqual([w.submode_box.itemData(i) for i in range(w.submode_box.count())],
                             [None, *modes, LEGACY_VIEW])
            for mode in modes:
                self.select_view(mode)
                self.assertIs(w.content_stack.currentWidget(), w.mode_panel)
                self.assertEqual(w.mode_panel.mode_box.currentData(), mode)
                self.assertEqual(w.mode_panel.selected_keys(), [])
            self.assertFalse(w.profile_by_node)
        self.select_view(TMR_CURRENT_VIEW)
        self.assertIs(w.content_stack.currentWidget(), w.tmr_current_panel)
        self.assertTrue(w.submode_box.isHidden())
        self.assertTrue(w.tmr_workspace_mode.isVisible())
        w.ac_mode.click()
        self.assertEqual(w.submode_box.currentData(), 9)
        w.dc_mode.click()
        self.assertEqual(w.submode_box.currentData(), 5)
        w.mag_mode.click()
        self.assertEqual(w.submode_box.currentData(), 7)

    def test_manual_old_single_ignores_four_channel_switch_and_resumes_auto(self):
        w = self.w
        w.dc_mode.click()
        self.select_view(LEGACY_VIEW)
        for channel in range(4):
            w.on_bytes(wire(5, channel=channel))
        self.old_single()
        self.assertEqual(w.content_stack.currentIndex(), 1)
        self.assertEqual(len(w.multi_nodes[0x9301].rows), 1)
        self.assertEqual(w.disconnect_nodes.currentData(), 0x9301)
        self.assertEqual(len(w.mode_panel.streams), 4)
        self.select_view(4)
        self.assertEqual(w.content_stack.currentIndex(), 1)
        w.on_bytes(wire(4))
        self.assertIs(w.content_stack.currentWidget(), w.mode_panel)
        self.assertEqual(w.mode_panel.selected_keys(), [(0x1004, 4, 0)])
        w.on_bytes(multi_encode(0xA1, 0x1004, payload=bytes(16)))
        self.select_view(None)
        self.assertIs(w.content_stack.currentWidget(), w.mode_panel)
        self.assertEqual(w.mode_panel.mode_box.currentData(), 5)
        self.assertEqual(len(w.mode_panel.selected_keys()), 4)
        w.on_bytes(multi_encode(0xA1, 0x1005, payload=bytes(16)))
        self.old_single(seq=2)
        self.assertEqual(w.content_stack.currentIndex(), 1)
        self.assertIn("旧单路", w.submode_box.currentText())
        self.assertEqual(len(w.multi_nodes[0x9301].rows), 2)

    def test_manual_single_mode_stays_empty_until_matching_node_arrives(self):
        w = self.w
        w.dc_mode.click()
        self.select_view(3)
        w.on_serial_state(True, "模拟")
        w.on_bytes(wire(5))
        w.on_bytes(wire(2))
        self.assertEqual(w.submode_box.currentData(), 3)
        self.assertEqual(w.mode_panel.selected_keys(), [])
        self.assertFalse(w.single_set_button.isEnabled())
        w.on_bytes(wire(3))
        self.assertEqual(w.mode_panel.selected_keys(), [(0x1003, 3, 0)])
        self.assertEqual(w.disconnect_nodes.currentData(), 0x1003)
        w.on_serial_state(False, "断开")
        w.on_serial_state(True, "重连")
        self.assertEqual(w.submode_box.currentData(), 3)
        self.assertEqual(w.mode_panel.selected_keys(), [])

    def test_magnetic_manual_and_automatic_select_the_correct_waveform_page(self):
        from test_magnetic_profile import packet
        w = self.w
        w.mag_mode.click()
        self.select_view(7)
        w.on_bytes(packet())
        self.assertIs(w.content_stack.currentWidget(), w.mode_panel)
        self.assertEqual(w.mode_panel.mode_box.currentData(), 7)
        self.assertGreater(w.magnetic_panel.received_samples, 0)
        self.select_view(6)
        self.assertIs(w.content_stack.currentWidget(), w.magnetic_panel)
        self.select_view(None)
        self.assertIs(w.content_stack.currentWidget(), w.tmr_current_panel)
        self.assertTrue(w.tmr_current_panel.field)

    def test_magnetic_mode6_scales_adc4_and_reports_dc_and_ac(self):
        self.w.mag_mode.click()
        self.select_view(6)
        node = 0xDC80
        self.w.on_bytes(wire(6, node=node, values=[8190, 8463, 8736]))
        panel = self.w.mode_panel
        panel.refresh()
        self.assertEqual(panel.plot.getAxis("left").labelUnits, "G")
        expected = [(code * 3000 / (4095 * 4)) * 0.02323949316732255 - 34.95558774661056
                    for code in [8190, 8463, 8736]]
        for actual, expected_point in zip(panel.curves[(node, 6, 0)].yData, expected, strict=True):
            self.assertAlmostEqual(actual, expected_point)
        self.assertAlmostEqual(panel.analysis.statistics["mean"], expected[1])
        self.assertAlmostEqual(panel.analysis.statistics["ac_rms"], (expected[2] - expected[1]) * (2 / 3)**0.5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "magnetic-raw.csv"
            panel.write_csv(path)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(rows[1]["adc_raw"], "8463")
        self.assertAlmostEqual(float(rows[1]["magnetic_field_g"]), expected[1])

    def test_magnetic_mode7_scales_each_nodes_lockin_without_dc_offset(self):
        self.w.mag_mode.click()
        self.select_view(7)
        slopes = {0xDC80: 0.02323949316732255, 0xDC7A: 0.021358074535467477}
        for node in slopes:
            self.w.on_bytes(wire(7, node=node, values=[0]))
            self.w.on_bytes(wire(7, node=node, first=1, mono=2000, values=[200]))
        panel = self.w.mode_panel
        panel.refresh()
        self.assertEqual(panel.plot.getAxis("left").labelUnits, "G RMS")
        for node, slope in slopes.items():
            values = panel.curves[(node, 7, 0)].yData
            self.assertEqual(values[0], 0)
            self.assertAlmostEqual(values[1], 2 * 3000 / 4095 * slope)
        self.w.on_bytes(wire(7, node=0x1070, values=[200]))
        panel.refresh()
        self.assertEqual(panel.plot.getAxis("left").labelUnits, "")
        self.assertEqual(panel.curves[(0xDC80, 7, 0)].yData[-1], 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "magnetic-lockin.csv"
            panel.write_csv(path)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        latest = {int(r["node_id"], 16): r for r in rows if r["lockin_centi"] == "200"}
        for node, slope in slopes.items():
            self.assertAlmostEqual(float(latest[node]["magnetic_lockin_rms_g"]), 2 * 3000 / 4095 * slope)
        self.assertEqual(latest[0x1070]["magnetic_lockin_rms_g"], "")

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
        self.w.compatibility_view(7)
        for node, arrival, mono in [(10, 1000.0, 7000), (11, 1002.0, 4000)]:
            self.w.input_timestamp = arrival
            self.w.on_bytes(wire(7, node=node, mono=mono))
        self.w.input_timestamp = None
        panel = self.w.mode_panel
        panel.refresh()
        self.assertAlmostEqual(panel.curves[10, 7, 0].xData[0], panel.curves[11, 7, 0].xData[0])

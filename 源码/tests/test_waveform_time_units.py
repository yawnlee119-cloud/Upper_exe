"""Exercise the visible Qt axis labels and tick text of all shipping waveform views."""
import os
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sensor_waveform_viewer as viewer
from utc_delivery import DeliveryWindow
from time_windows import WINDOW_PRESETS


class WaveformTimeUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = viewer.QtWidgets.QApplication.instance() or viewer.QtWidgets.QApplication([])

    def setUp(self):
        self.window = DeliveryWindow()
        self.window.show()
        self.app.processEvents()
        self.window.plot_timer.stop()
        self.window.mode_panel.timer.stop()
        self.window.magnetic_panel.timer.stop()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()

    def check_ticks(self, plot, unit, factor):
        axis = plot.getAxis("bottom")
        title = axis.label.toPlainText()
        self.assertIn("(" + unit + ")", title)
        lo, hi = plot.getViewBox().viewRange()[0]
        spacing, ticks = axis.tickValues(lo, hi, 680)[0]
        self.assertGreaterEqual(len(ticks), 2)
        # Use the exact scale the pyqtgraph painter passes to tickStrings.
        labels = axis.tickStrings(ticks, axis.autoSIPrefixScale * axis.scale, spacing)
        self.assertEqual(len(labels), len(set(labels)), labels)
        for x, label in zip(ticks, labels):
            self.assertAlmostEqual(float(label), x * factor, delta=abs(spacing * factor) * .01)

    def test_all_waveforms_transition_between_standard_units_on_zoom(self):
        self.window.duration_combo.setCurrentText("10 h")
        plots = {"单节点电场": self.window.plot, "多节点电场": self.window.multi_plot,
                 "旧磁场": self.window.magnetic_panel.plot, "七模式": self.window.mode_panel.plot}
        for page, plot in plots.items():
            for span, unit, factor in [(7200, "h", 1/3600), (60, "min", 1/60), (5, "s", 1),
                                       (.25, "ms", 1e3), (.0002, "μs", 1e6),
                                       (.001, "ms", 1e3), (1, "s", 1), (3600, "h", 1/3600)]:
                with self.subTest(page=page, span=span):
                    plot.setXRange(-span, 0, padding=0)
                    self.check_ticks(plot, unit, factor)
        for plot in (self.window.dc_scan_plot, self.window.multi_scan_plot):
            self.assertIn("DAC", plot.getAxis("bottom").label.toPlainText())

    def test_minute_and_hour_presets_with_newly_started_legacy_stream(self):
        w = self.window
        node = w.ensure_multi_node(42)
        node.online = True
        w.multi_show_all.setChecked(True)
        w.multi_start_time = 100.0
        node.rows.extend([(100., 0, 0, 10., 120), (100.5, 1, 0, 11., 121)])
        for preset, seconds_per_coord in [("30 min", 60), ("1 h", 3600)]:
            with self.subTest(preset=preset):
                w.duration_combo.setCurrentText(preset)
                with patch.object(viewer.time, "time", return_value=101.0):
                    w.multi_plot_dirty = True
                    w.refresh_multi_plot()
                x, y = w.multi_curves[42].getData()
                viewer.np.testing.assert_allclose(x, [0, .5 / seconds_per_coord])
                self.check_ticks(w.multi_plot, "ms", 1000 * seconds_per_coord)

    def test_late_microsecond_zoom_keeps_distinct_tick_text(self):
        plot = self.window.mode_panel.plot
        plot.setXRange(3600., 3600.0002, padding=0)
        self.check_ticks(plot, "μs", 1e6)

    def test_all_display_pages_offer_the_requested_twelve_presets(self):
        w = self.window
        for combo in (w.duration_combo, w.mode_panel.duration, w.magnetic_panel.duration):
            self.assertEqual([combo.itemText(i) for i in range(combo.count())],
                             [label for label, _ in WINDOW_PRESETS])
            self.assertFalse(combo.isEditable())
            self.assertEqual(combo.currentText(), "2 s")
            for label, seconds in WINDOW_PRESETS:
                combo.setCurrentText(label)
                actual = w.duration_seconds() if combo is w.duration_combo else combo.value()
                self.assertEqual(actual, seconds)

    def test_ten_hour_window_keeps_long_history_and_shares_direct_current_setting(self):
        from test_seven_modes import wire
        w = self.window
        w.dc_mode.click()
        w.mode_panel.duration.setCurrentText("10 h")
        w.on_bytes(wire(3, node=303, first=0, mono=1000))
        self.assertEqual(w.mode_panel.duration.currentText(), "10 h")
        self.assertEqual(w.mode_panel.window_for_mode(5), 36000)
        for i, mono in enumerate((1000, 36001000, 36002000)):
            w.on_bytes(wire(5, node=55, first=i, mono=mono))
        w.mode_panel.mode_box.setCurrentIndex(w.mode_panel.mode_box.findData(5))
        self.assertEqual(w.mode_panel.duration.currentText(), "10 h")
        w.mode_panel.refresh()
        lo, hi = w.mode_panel.plot.viewRange()[0]
        self.assertAlmostEqual(hi - lo, 36000)
        self.assertIn("(h)", w.mode_panel.plot.getAxis("bottom").label.toPlainText())
        w.mode_panel.duration.setCurrentText("1 min")
        w.mode_panel.mode_box.setCurrentIndex(w.mode_panel.mode_box.findData(3))
        self.assertEqual(w.mode_panel.duration.currentText(), "1 min")

    def test_cursor_uses_axis_unit_for_short_view_inside_hour_preset(self):
        w = self.window
        w.single_mode.setChecked(True)
        w.dc_mode.setChecked(True)
        w.duration_combo.setCurrentText("1 h")
        w.dc_rows.extend([(100., 0, 0, 2., 120), (100.00025, 1, 0, 3., 121)])
        w.dc_start_time = 100.
        w.plot_dirty = True
        with patch.object(viewer.time, "time", return_value=101.):
            w.refresh_plot()
        w.show_coordinate(w.last_x[1], 3.)
        label = w.cursor_text.toPlainText()
        match = re.search(r"([0-9.]+)\s*μs", label)
        self.assertIsNotNone(match, label)
        self.assertAlmostEqual(float(match[1]), 250)


if __name__ == "__main__":
    unittest.main()

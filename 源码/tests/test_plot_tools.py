import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utc_delivery import DeliveryWindow
from sensor_waveform_viewer import QtWidgets, pg
from test_seven_modes import wire


class PlotToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.w=DeliveryWindow();self.w.show();self.app.processEvents()

    def tearDown(self):
        self.w.close();self.app.processEvents()

    def test_all_seven_modes_point_region_statistics_and_manual_y(self):
        w=self.w;p=w.mode_panel
        for mode in range(1,8):
            p.pause.setChecked(False)
            w.on_bytes(wire(mode,node=100+mode,timed=False))
            (w.ac_mode if mode in (1,2) else w.dc_mode if mode in (3,4,5) else w.mag_mode).click()
            p.mode_box.setCurrentIndex(p.mode_box.findData(mode));p.refresh()
            self.app.processEvents()
            a=p.analysis
            self.assertTrue(a.traces,mode)
            key=next(iter(a.traces));c=a.traces[key][1]
            # Unsampled source arrays, including a gap and a point outside the window.
            c.setData([0,1,2,3,4,5],[999,1,3,float('nan'),5,7])
            p.plot.setXRange(1,5,padding=0)
            a.update_statistics()
            self.assertEqual(a.statistics['count'],4)
            self.assertEqual(a.statistics['mean'],4)
            self.assertEqual(a.statistics['peak_to_peak'],6)
            self.assertAlmostEqual(a.statistics['rms'],np.sqrt(21))
            a.pick(2,3)
            self.assertEqual(a.cursor_point,(key,2.,3.))
            self.assertIn('ADC',a.cursor_text.toPlainText())
            a.select_range(1,2)
            self.assertTrue(p.pause.isChecked())
            self.assertEqual(a.statistics['count'],2)
            self.assertEqual(a.statistics['mean'],2)
            a.auto_y.setChecked(False);p.plot.setYRange(-20,20,padding=0)
            p.pause.setChecked(False);a.region_button.setChecked(False);p.invalidate();p.refresh()
            self.assertEqual(p.plot.viewRange()[1],[-20,20])
            a.auto_y.setChecked(True)
            self.assertTrue(p.plot.getViewBox().state['autoRange'][1])

    def test_overlay_nearest_curve_and_statistics_are_isolated(self):
        a=self.w.dac_scan.analysis;d=self.w.dac_scan
        self.w.dac_scan.show()
        for ch,c in enumerate(d.curves):
            c.setData([300,200,100],[ch*100+1,ch*100+2,ch*100+3])
        a.set_traces({ch:(f'node · ADC {ch}',c) for ch,c in enumerate(d.curves)})
        d.plot.setXRange(100,300,padding=0);d.plot.setYRange(0,400,padding=0)
        a.pick(200,202)
        self.assertEqual(a.cursor_point,(2,200.,202.))
        self.assertEqual(a.statistics['mean'],202)
        self.assertIn('DAC 200',a.cursor_text.toPlainText())
        self.assertNotIn(' s',a.cursor_text.toPlainText())
        a.select_range(100,200)
        self.assertEqual(a.statistics['count'],2)
        self.assertEqual(a.statistics['mean'],202.5)
        a.select_range(400,500);self.assertEqual(a.statistics,{})
        a.reset();self.assertIsNone(a.cursor_point)

    def test_legacy_and_magnetic_views_have_shared_tools(self):
        for a,curve in [(self.w.legacy_analysis,self.w.multi_plot.plot()),
                         (self.w.legacy_scan_analysis,self.w.multi_scan_curve),
                         (self.w.magnetic_panel.analysis,self.w.magnetic_panel.curve)]:
            curve.setData([0,1,2],[2,4,6]);a.set_traces({9:('node',curve)})
            a.plot.setXRange(0,2,padding=0);a.update_statistics()
            self.assertEqual(a.statistics['mean'],4)
            a.pick(1,4);self.assertEqual(a.cursor_point,(9,1.,4.))
            a.select_range(0,1);self.assertEqual(a.statistics['mean'],3)

    def test_point_time_units_follow_axis_and_downsampling_keeps_statistics(self):
        p=self.w.mode_panel;a=p.analysis;c=p.plot.plot()
        c.setDownsampling(ds=10,auto=False,method='peak')
        x=np.arange(100)*.000001;y=np.arange(100,dtype=float)
        c.setData(x,y);a.set_traces({1:('ADC 0',c)})
        p.plot.setXRange(0,.0002,padding=0);self.app.processEvents();a.update_statistics()
        self.assertEqual(a.statistics['count'],100)
        self.assertEqual(a.statistics['mean'],49.5)
        a.pick(50e-6,50);self.assertIn('μs',a.cursor_text.toPlainText())
        a.reset();self.assertEqual(a.statistics,{})

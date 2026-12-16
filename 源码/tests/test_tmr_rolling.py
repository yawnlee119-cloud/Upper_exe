"""Time fidelity of live 06 and 07. No radio, files or system clocks required."""
import struct
import unittest
import numpy as np
from sensor_waveform_viewer import MultiFrameParser, multi_encode
from tmr_wireless import META, CAPTURE, RAW_CAPTURE, WAVE, TmrWirelessLink
from tmr_rolling import START, STOP, RATE, decode


def packet(t, part=0, ident=32, literal=False, bad=False):
    raw = np.rint(8000+500*np.sin(np.arange(4096)*2*np.pi/2048)).astype(np.int64)
    values = raw[part*1024::16][:64 if literal else 128]
    p = bytearray(META.pack(0, t&0xffffffff, 5, 0, 0, 0, 512, 0xd4, int(raw.sum()), int(raw@raw)))
    if literal:
        p.extend(values.astype("<u2").tobytes()+bytes(32))
    else:
        struct.pack_into("<HB",p,37,values[0],1)
        signed = np.diff(values,prepend=values[0])
        p.extend(np.packbits(((signed[:,None]>>np.arange(10))&1).astype("u1"),bitorder="little").tobytes())
    if bad:
        p[39] = 3
    return MultiFrameParser().feed(multi_encode(WAVE,0xe9f9,scan_id=ident,seq=part,payload=bytes(p)))[0], values


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.link = l = TmrWirelessLink(lambda *args:self.sent.append(args))
        l.bind(0xe9f9)
        l.supported = l.peak_capable = True
        l.actual_sens = l.fixed = 512
        l.change_strategy('stream')
        l.ident = 31
        l.tick(0)
        self.assertEqual(self.sent[-1],(0xe9f9,32,bytes([CAPTURE,0]),START))

    def test_exact_decimation_and_raw_escape(self):
        for part in range(4):
            for literal in (True,False):
                if not literal and part%2: continue
                f, expected = packet(1000,part,literal=literal)
                out = decode(f,1.)
                self.assertEqual(out.stamp.mono_ms,1000+part*10)
                np.testing.assert_array_equal(out.codes,expected)
        with self.assertRaises(ValueError):
            decode(packet(200,bad=True)[0],0.)

    def test_exact_second_wrap_and_one_missing_frame(self):
        l = self.link
        for i in range(50):
            f,_ = packet(0xffffff00+(i//2)*40, 2*(i%2))
            self.assertIsNotNone(l.accept_stream(f,i*.02))
        x,y,left,right = l.roll.render(1.)
        self.assertEqual((len(x),left,right),(RATE,0,1))
        self.assertEqual(len(l.roll.render(.08)[0]),512)
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_allclose(x,np.arange(RATE)/RATE,atol=1e-12)
        self.assertIsNone(l.accept_stream(f,1.))
        self.assertIsNone(l.accept_stream(packet(744,ident=28)[0],1.))
        l.accept_stream(packet(744,2)[0],1.02)
        self.assertEqual(l.roll.missing_ms,20)
        for duration in (2,60,3600):
            x,y,*_ = l.roll.render(duration)
            self.assertEqual(np.isnan(y).sum(),1)
            self.assertTrue(np.all(np.diff(x)>=0))
        self.assertEqual(l.roll.max_gap,20)

    def test_lease_and_raw_capture_are_exclusive(self):
        l = self.link
        l.tick(.7)
        self.assertEqual(len(self.sent),1)
        l.tick(1.01)
        self.assertEqual(self.sent[0],self.sent[1])
        l.want_raw = True
        l.tick(1.02)
        self.assertEqual(self.sent[-2][-1],STOP)
        self.assertEqual(l.pending.payload[0],RAW_CAPTURE)
        self.assertFalse(l.roll_id)
        self.assertIsNone(l.accept_stream(packet(0)[0],1.03))


class FullWindowTests(unittest.TestCase):
    def setUp(self):
        self.sample = decode(packet(0)[0], 1.)

    def fill(self, count, field=True, skip=()):
        from dataclasses import replace
        from tmr_live import group_values
        from tmr_rolling import RollingHistory
        hist = RollingHistory()
        expected = []
        for j in range(count):
            if j in skip:
                continue
            codes = (np.arange(128, dtype=np.uint16)*13 + j) % 2000 + 7000
            f = replace(self.sample, stamp=replace(self.sample.stamp, mono_ms=j*20), codes=codes)
            hist.append(f, 0xe9f9, field)
            expected.append(group_values(f, 0xe9f9, field)[0])
        return hist, np.concatenate(expected)

    def test_every_sample_all_window_sizes(self):
        for field in (False, True):
            h, expected = self.fill(3071, field)
            for seconds in (.08, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600):
                x, y, lo, hi = h.render(seconds)
                self.assertAlmostEqual(hi-lo, seconds)
                np.testing.assert_array_equal(y, expected[-round(seconds*RATE):])
                np.testing.assert_allclose(x, (np.arange(y.size)+expected.size-y.size)/RATE,
                                           rtol=0, atol=1e-12)

    def test_long_gap_boundary_and_eviction(self):
        from dataclasses import replace
        h, expected = self.fill(1550, skip={250, 251, 1205})
        x,y,*_ = h.render(60)
        self.assertEqual(np.isnan(y).sum(), 2)
        self.assertEqual(h.missing_ms, 60)
        np.testing.assert_array_equal(y[np.isfinite(y)], expected)
        self.assertTrue(np.all(np.diff(x[np.isfinite(y)])>0))
        h.append(replace(self.sample, stamp=replace(self.sample.stamp, mono_ms=3631000)),
                 0xe9f9, True)
        self.assertEqual(len(h.render(3600)[1]),128)
        self.assertLessEqual(len(h.blocks), 1)

    def test_raster_does_not_connect_across_gaps_or_drop_inner_points(self):
        from PyQt5.QtGui import QColor
        from tmr_trace import raster
        x = np.zeros(7)
        y = np.array([1., 2., np.nan, 5., np.nan, 8., 9.])
        image = raster(x, y, 1, 11, QColor('red'))
        self.assertEqual([j for j in range(11) if image.pixelColor(0, j).alpha()], [1,2,5,8,9])

    def test_clipped_line_does_not_cancel_next_column(self):
        from PyQt5.QtGui import QColor
        from tmr_trace import raster
        x = np.array([0., 0., 1., 1., 1.])
        y = np.array([2., 20., np.nan, 1., 8.])
        image = raster(x, y, 2, 10, QColor('red'))
        self.assertEqual([j for j in range(10) if image.pixelColor(1,j).alpha()], list(range(1,9)))

    def test_full_curve_stats_freeze_zoom_and_reset(self):
        from sensor_waveform_viewer import pg, QtWidgets, QtCore
        from tmr_trace import PointCurve
        from plot_tools import PlotTools
        from sensor_waveform_viewer import SelectionViewBox
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        plot = pg.PlotWidget(viewBox=SelectionViewBox())
        plot.setAttribute(QtCore.Qt.WA_DontShowOnScreen)
        curve = PointCurve(plot, pg.mkPen('c'))
        tools = PlotTools(plot)
        h, expected = self.fill(1510, skip={270})
        try:
            plot.show()
            left, right = curve.show_stream(h, 60)
            plot.setXRange(left, right, padding=0)
            tools.set_traces({0: ('TMR', curve)})
            app.processEvents()
            plot.grab()
            self.assertTrue(curve.layer.cache)
            self.assertEqual(tools.statistics['count'], len(expected))
            y = curve.yData
            np.testing.assert_array_equal(y[np.isfinite(y)], expected)
            self.assertAlmostEqual(tools.statistics['rms'], np.sqrt(np.mean(expected**2)))
            x = curve.xData
            tools.pick(x[400],y[400])
            self.assertEqual(tools.cursor_point[1:],(x[400],y[400]))
            plot.setXRange(1., 1.07999, padding=0)
            plot.grab()
            self.assertEqual(tools.statistics['count'],512)
            h.__init__()
            np.testing.assert_array_equal(curve.yData, y)
            curve.setData([], [])
            self.assertFalse(curve.layer.parts)
        finally:
            plot.close()
            tools.close()

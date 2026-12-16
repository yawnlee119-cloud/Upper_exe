"""TMR retention, raw sample export and separate full waveforms."""
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
from sensor_waveform_viewer import SampleTime, QtWidgets, pg, QtCore
from tmr_rolling import RollingHistory
from tmr_live import GroupHistory, group_values
from tmr_trace import PointCurve
from tmr_wireless import Snapshot
from tmr_current_view import record_voltage
from capture_history import CaptureHistory
from utc_delivery import DeliveryWindow
from tmr_export import Export, freeze, save_export


def frame(t, length=8192):
    stamp = SampleTime(1797000000000+t, t, 2, 0, 0, 1)
    codes = (np.arange(length, dtype='<u2')+t%341) % 4096 + 6000
    return Snapshot(stamp,512,1400.,5.,codes,t/1000,4)


class Waveforms(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_groups_hour_long_history_and_pause(self):
        plot = pg.PlotWidget()
        plot.setAttribute(QtCore.Qt.WA_DontShowOnScreen)
        curve = PointCurve(plot,pg.mkPen('c'))
        plot.show()
        try:
            for field in [False,True]:
                h = GroupHistory()
                expected = []
                for j in range(181):
                    f = frame(j*500)
                    h.append(f,0xe9f9,field)
                    expected.append(group_values(f,0xe9f9,field)[0])
                for seconds, groups in [(0.08,1),(10,20),(30,60),(60,120),(3600,181)]:
                    left,right = curve.show_stream(h,seconds)
                    plot.setXRange(left,right,padding=0)
                    self.app.processEvents()
                    plot.grab()
                    x,y = curve.getData()
                    self.assertEqual(np.isnan(y).sum(),groups-1)
                    np.testing.assert_array_equal(y[np.isfinite(y)],np.concatenate(expected[-groups:]))
                    self.assertAlmostEqual(x[-1],right-1/102400 if seconds!=3600 else 90.08-1/102400)
                    if groups > 1:
                        self.assertTrue(curve.layer.cache)
                        self.assertEqual(curve.layer.stats['count'],8192*groups)
                h.append(frame(91000),0xe9f9,field)
                np.testing.assert_array_equal(curve.yData,y)
                h.append(frame(3700000),0xe9f9,field)
                self.assertEqual(len(h.render(3600)[0]),8192)
        finally:
            plot.close()

    def test_freeze_and_all_formats_with_gap(self):
        h = RollingHistory()
        for t in [0,20,60,80,100]:
            h.append(frame(t,128),0xe9f9,False)
        frozen = freeze({0xe9f9:h})[0xe9f9]
        h.append(frame(120,128),0xe9f9,False)
        a = Export.snapshot(frozen,.1)
        self.assertEqual(a.count,512)
        expected = np.concatenate([frame(t,128).codes for t in (20,60,80,100)])
        with TemporaryDirectory() as d:
            path = Path(d)/'buffer.npz'
            save_export(path,[a,replace(a,name='DC80_field_SENS0512_G')])
            with np.load(path,allow_pickle=False) as npz:
                self.assertEqual(len(npz.files),2)
                data=npz[npz.files[0]]
                np.testing.assert_array_equal(data['adc_code'],expected)
                ys=frozen.render(.1)[1]
                np.testing.assert_array_equal(data['value'],ys[np.isfinite(ys)])
                self.assertEqual(data['utc_ns'][0],1797000000020000000)
                self.assertEqual(data['board_ns'][128],60000000)
            save_export(path.with_suffix('.csv'),[a])
            with path.with_suffix('.csv').open() as f:
                rows=list(csv.reader(f))
                self.assertEqual(len(rows),513)
                self.assertEqual(float(rows[129][0]),.06)
                self.assertEqual(int(rows[-1][3]),expected[-1])
            save_export(path.with_suffix('.zip'),[a])
            with ZipFile(path.with_suffix('.zip')) as z:
                self.assertEqual(z.read(z.namelist()[0]),path.with_suffix('.csv').read_bytes())
            with patch('tmr_export.write_points',side_effect=OSError('test')):
                with self.assertRaises(OSError):save_export(path,[a])
            with np.load(path,allow_pickle=False) as npz:self.assertEqual(len(npz.files),2)

    def test_mixed_history_rotation_and_restart(self):
        with TemporaryDirectory() as d:
            store=CaptureHistory(d)
            w=DeliveryWindow(store)
            try:
                store.configure(0,2)
                single,multi=w.tmr_current_panel,w.tmr_multi_view
                for j in range(5):
                    obj=record_voltage('0xDC80',frame(j*400),True)
                    (multi if j%2 else single).add_record(obj)
                self.assertEqual(len(w.tmr_batch_records),2)
                self.assertEqual(single.records.rowCount(),1)
                self.assertEqual(multi.table.rowCount(),1)
                again=CaptureHistory(d)
                self.assertEqual(again.limit_count,2)
                self.assertEqual([r.raw_snapshot.stamp.mono_ms for _,r in again.entries],[1200,1600])
                w.apply_tmr_evictions(store.configure(0,1))
                self.assertEqual(multi.table.rowCount(),0)
                self.assertEqual(single.records.rowCount(),1)
                self.assertEqual(len(w.tmr_batch_records),1)
                self.assertTrue(single.acquisition.export.text().startswith('导出连续'))
            finally:
                w.close()

    def test_storage_limit_failed_write_and_unknown_files(self):
        with TemporaryDirectory() as d:
            store=CaptureHistory(d)
            store.configure(1,0)
            unrelated=Path(d)/'manual.npz'
            unrelated.write_bytes(b'untouched')
            rng=np.random.default_rng(8)
            for j in range(85):
                f=replace(frame(j), codes=rng.integers(0,16000,8192,dtype=np.uint16))
                store.add("single",record_voltage("0xDC80",f,True))
            self.assertLess(len(store.entries),85)
            self.assertLessEqual(store.stored_bytes,1048576)
            self.assertEqual(unrelated.read_bytes(),b'untouched')
            old=list(store.capture_files())
            with patch('capture_history.write_capture',side_effect=OSError('test')):
                with self.assertRaises(OSError):store.add('single',record_voltage("0xDC80",frame(122),True))
            self.assertEqual(list(store.capture_files()),old)
            self.assertEqual(CaptureHistory(d).limit_mib,1)

import unittest
from types import SimpleNamespace

import numpy as np

from tmr_current import (contiguous_preview, current_rms_ma, harmonic_rms, latest_preview,
                         measure_preview, measure_snapshot, preview_adc_trace, read_uart_wave)


def wave_text(sens=None):
    samples = np.rint(8192 + 700 * np.sin(np.arange(8192) * (2 * np.pi / 2048))).astype(int)
    range_field = "" if sens is None else f" sens={sens}"
    return "\n".join([
        "BEGIN WAVE",
        f"META seq=7 fs=102400 samples=8192 adc_sum=4{range_field}",
        "index,adc_code",
        *(f"{index},{code}" for index, code in enumerate(samples)),
        "END WAVE seq=7 count=8192",
    ])


class TmrCurrentTests(unittest.TestCase):
    def test_replay_uses_recorded_range_and_full_rate_rms(self):
        seq, low = read_uart_wave(wave_text())
        _, wide = read_uart_wave(wave_text(512))
        rms_mv = (700 / np.sqrt(2)) * 3000 / 16380
        self.assertEqual((seq, low.sens, wide.sens, len(wide.wave_ma)), (7, 32, 512, 8192))
        self.assertAlmostEqual(low.rms_ma, 0.4107013788812754 * rms_mv, delta=0.02)
        self.assertAlmostEqual(wide.rms_ma, 8.053953362146206 + 3.173405099235895 * rms_mv,
                               delta=0.08)

    def test_replay_rejects_unsupported_range_and_truncated_wave(self):
        with self.assertRaises(ValueError):
            read_uart_wave(wave_text(64))
        with self.assertRaises(ValueError):
            read_uart_wave(wave_text().replace("END WAVE seq=7", "END WAVE seq=8"))

    def test_preview_preserves_every_received_point(self):
        half = np.full(320, 35000, dtype=np.uint16)
        batch = np.r_[half, half + 1000]
        reading = measure_preview(batch, 32)
        self.assertEqual(len(reading.wave_ma), 640)
        np.testing.assert_allclose(np.diff(reading.time_s), 1 / 8000, atol=1e-16)
        self.assertAlmostEqual(reading.rms_ma, current_rms_ma(500 * 3000 / 65520, 32))
        self.assertIsNone(reading.average_ma)
        self.assertIsNone(measure_preview(batch[:639], 32))
        np.testing.assert_array_equal(preview_adc_trace(batch), batch)
        np.testing.assert_array_equal(reading.wave_ma, reading.analysis_ma)
        self.assertAlmostEqual(float(preview_adc_trace(batch).mean()), float(batch.mean()))

    def test_tmr2103_calibrates_waveform_amplitudes_and_frame_rms(self):
        batch = np.rint(32760 + 10000 * np.sin(2 * np.pi * np.arange(640) / 160))
        old = measure_preview(batch, 32, node=0x2345)
        dc80 = measure_preview(batch, 32, node=0xDC80)
        e9f9 = measure_preview(batch, 32, node=0xE9F9)
        waveform_scale = 3.344325193112923 / 0.4107013788812754
        self.assertAlmostEqual(dc80.rms_ma, old.rms_ma * waveform_scale - 0.8281115076791841)
        self.assertAlmostEqual(dc80.peak_to_peak_ma, old.peak_to_peak_ma * waveform_scale)
        np.testing.assert_allclose(dc80.wave_ma, old.wave_ma * waveform_scale)
        np.testing.assert_allclose(harmonic_rms(dc80), harmonic_rms(old) * waveform_scale, atol=1e-11)
        self.assertEqual(dc80.mean_mv, old.mean_mv)
        self.assertEqual(dc80.calibration_name, "TMR2103")
        self.assertTrue(dc80.rms_in_range)
        e9f9_scale = 3.452620342341631 / 0.4107013788812754
        self.assertAlmostEqual(e9f9.rms_ma, old.rms_ma * e9f9_scale - 1.2352550671158327)
        self.assertAlmostEqual(e9f9.peak_to_peak_ma, old.peak_to_peak_ma * e9f9_scale)
        np.testing.assert_allclose(e9f9.wave_ma, old.wave_ma * e9f9_scale)
        np.testing.assert_allclose(harmonic_rms(e9f9), harmonic_rms(old) * e9f9_scale, atol=1e-11)
        self.assertEqual(e9f9.calibration_name, dc80.calibration_name)
        self.assertEqual(current_rms_ma(0.0, 32, node=0xDC80), 0.0)
        with self.assertRaises(ValueError):
            measure_preview(batch, 512, node=0xDC80)

    def test_e9f9_0512_fit_uses_offset_only_for_scalar_rms(self):
        codes = np.rint(8190 + 711 * np.sin(2 * np.pi * np.arange(8192) / 2048)).astype(np.uint16)
        frame = SimpleNamespace(codes=codes, stamp=SimpleNamespace(valid=False), adc_sum=4,
                                sens=512, mean_mv=1500.0, rms_mv=92.09)
        reading = measure_snapshot(frame, node=0xE9F9)
        self.assertAlmostEqual(reading.rms_ma * reading.display_scale, 2.9683402225228193)
        self.assertTrue(reading.rms_in_range)
        self.assertEqual(reading.display_unit, "A")
        self.assertEqual((len(reading.wave_ma), reading.analysis_rate), (8192, 102400))
        self.assertAlmostEqual(float(reading.wave_ma.mean()), 0.0, places=9)
        expected_h1 = codes.std() * 3000 / 16380 * 30.80943701555132
        self.assertAlmostEqual(harmonic_rms(reading)[0], expected_h1, delta=0.003)
        for rms_mv in (29.233762, 158.784551):
            frame.rms_mv = rms_mv
            self.assertTrue(measure_snapshot(frame, node=0xE9F9).rms_in_range)
        for rms_mv in (1.0, 170.0):
            frame.rms_mv = rms_mv
            self.assertIn("超出标定范围", measure_snapshot(frame, node=0xE9F9).calibration_status)

    def test_tmr2103_nodes_use_their_own_calibration_ranges(self):
        frame = SimpleNamespace(codes=np.full(640, 32760), stamp=SimpleNamespace(valid=False),
                                sens=32, mean_mv=1500.0, rms_mv=367.700 / 0.4107013788812754)
        reading = measure_snapshot(frame, node=0xDC80)
        self.assertAlmostEqual(reading.rms_ma, 2993.338542758905)
        self.assertTrue(reading.rms_in_range)
        frame.rms_mv += 1.0
        self.assertFalse(measure_snapshot(frame, node=0xDC80).rms_in_range)
        frame.rms_mv = 866.1921147719759
        reading = measure_snapshot(frame, node=0xE9F9)
        self.assertAlmostEqual(reading.rms_ma, 2989.397, places=3)
        self.assertTrue(reading.rms_in_range)
        frame.rms_mv += 1.0
        self.assertFalse(measure_snapshot(frame, node=0xE9F9).rms_in_range)
        self.assertTrue(measure_snapshot(frame, node=0xDC80).rms_in_range)

    def test_preview_excludes_gap_and_preceding_range(self):
        block = SimpleNamespace(samples=np.arange(80), rate=8000, burst=False)
        blocks = [(0, block), (100, block), (180, block)]
        np.testing.assert_array_equal(contiguous_preview(blocks, 0), np.tile(block.samples, 2))
        np.testing.assert_array_equal(contiguous_preview(blocks, 220), block.samples[40:])

    def test_preview_searches_older_complete_windows_within_the_same_range(self):
        block = SimpleNamespace(samples=np.arange(80), rate=8000, burst=False)
        blocks = [(i * 80, block) for i in range(10)] + [(880, block)]
        end, _, _, samples = latest_preview(blocks, 160)
        self.assertEqual(end, 800)
        np.testing.assert_array_equal(samples, np.tile(block.samples, 8))
        self.assertIsNone(latest_preview(blocks, 240))
        self.assertEqual(latest_preview(blocks, 0, 720)[0], 720)

    def test_harmonics_uses_unsmoothed_full_rate_samples(self):
        _, reading = read_uart_wave(wave_text(32))
        harmonics = harmonic_rms(reading)
        self.assertEqual(len(harmonics), 20)
        self.assertAlmostEqual(harmonics[0], reading.rms_ma, places=3)
        self.assertLess(float(np.max(harmonics[1:])), 0.01)


if __name__ == "__main__":
    unittest.main()

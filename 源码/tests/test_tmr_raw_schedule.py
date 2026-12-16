"""Replay 07 at the old and new rates. Never publish a partial or mixed group."""
import unittest
import numpy as np

from sensor_waveform_viewer import MultiFrameParser, multi_encode
from tmr_wireless import META, RAW_CAPTURE, RAW_PARTS, RAW_POINTS, RAW_WAVE, TmrWirelessLink


class FullWaveSchedule(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.link = link = TmrWirelessLink(lambda *v: self.sent.append(v), raw_chunk_size=24,
                                          adaptive_raw=True, preview_only=True, capture_period_seconds=.2)
        link.bind(0xdc80)
        link.supported = True
        link.actual_sens = 512
        link.change_strategy("full")
        link.tick(0.)
        self.codes = np.random.default_rng(16).integers(0, 16381, 8192, dtype="<u2")
        x = self.codes.astype(np.int64)
        self.meta = META.pack(0, 500, 1, 0, 0, 0, 512, 4, int(x.sum()), int(x @ x))

    def part(self, seq, now, ident=None, corrupt=False):
        data = self.codes[(seq-1)*RAW_POINTS:seq*RAW_POINTS].tobytes() if seq else self.meta
        if corrupt:
            data = bytes([data[0] ^ 1]) + data[1:]
        wire = multi_encode(RAW_WAVE, self.link.node, scan_id=ident or self.link.pending.ident,
                            seq=seq, payload=data)
        return self.link.accept(MultiFrameParser().feed(wire)[0], now)

    def test_fast_then_suddenly_slow(self):
        first = self.link.pending.ident
        for i in range(RAW_PARTS):
            self.part(i, .3 + i*.01)
        np.testing.assert_array_equal(self.link.latest.codes, self.codes)
        self.assertEqual([p[-1][1:] for p in self.sent], [bytes([0, 24]), bytes([24, 48])])
        self.link.tick(1.1)
        self.assertNotEqual(first, self.link.pending.ident)
        self.assertEqual(self.sent[-1][-1], bytes([RAW_CAPTURE, 0, RAW_PARTS]))
        self.part(0, 1.2, first)
        self.assertFalse(self.link.pending.parts)
        self.part(0, 1.3)
        self.part(1, 4.31)
        self.assertIsNone(self.link.pending)
        self.assertEqual(self.sent[-1][-1], bytes([RAW_CAPTURE, 0, 0]))
        self.link.tick(5.)
        self.assertEqual(self.sent[-1][-1], bytes([RAW_CAPTURE, 0, 12]))

    def test_legacy_slow_ranges_and_release(self):
        for i in range(RAW_PARTS):
            self.part(i, .3 + i*.09)
        np.testing.assert_array_equal(self.link.latest.codes, self.codes)
        self.assertGreaterEqual(len(self.sent), 3)
        self.link.change_strategy("fast")
        self.assertEqual(self.sent[-1][-1], bytes([RAW_CAPTURE, 0, 0]))

    def test_missing_piece_and_corrupt_retransmission(self):
        for i in range(RAW_PARTS):
            if i != 66:
                self.part(i, .3 + i*.01)
        self.assertIsNone(self.link.latest)
        self.link.tick(1.39)
        self.assertEqual(self.sent[-1][-1], bytes([RAW_CAPTURE, 66, 1]))
        self.part(66, 1.45, corrupt=True)
        self.assertIsNone(self.link.latest)
        self.assertIsNone(self.link.pending)
        self.assertIn("统计不一致", self.link.message)

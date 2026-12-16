import struct
import unittest
import zlib
import numpy as np
from tmr_wireless import (META, RAW_WAVE, RAW_CAPTURE, PIPE_TAG, PACK_TAG, RAW_PARTS,
                          TmrWirelessLink, packed_parts, decode_packed)
from sensor_waveform_viewer import MultiFrameParser, multi_encode


def encode(samples, width, delta, ahead=False):
    a = samples.astype(np.int32)
    if delta:
        d = np.diff(a, prepend=a[0])
        codes = (d << 1) ^ (d >> 31)
        base = int(a[0])
    else:
        base = int(a.min())
        codes = a - base
    assert codes.max() < 1 << width
    bits = (codes[:, None] >> np.arange(width)) & 1
    header = struct.pack("<BBHI", 76, 16 + delta + 2*ahead, base, zlib.crc32(samples))
    return (header + np.packbits(bits, bitorder="little").tobytes()).ljust(232*(packed_parts(width)-1),b"\0")


class Lossless(unittest.TestCase):
    def test_every_width_spikes_signed_differences_and_damage(self):
        rng = np.random.default_rng(47)
        for width in range(1,15):
            for delta in (False,True):
                a = rng.integers(0, min(16381, 1 << (width-int(delta))),8192,dtype="<u2")
                data = encode(a,width,delta)
                out, ahead = decode_packed(data,width)
                np.testing.assert_array_equal(out,a)
                self.assertFalse(ahead)
                for i in (4,10,len(data)-1):
                    bad = bytearray(data)
                    bad[i] ^= 1
                    with self.assertRaises(ValueError):
                        decode_packed(bytes(bad),width)

    def setUp(self):
        self.sent = []
        l = self.link = TmrWirelessLink(lambda *args:self.sent.append(args),
            adaptive_raw=True, raw_chunk_size=24, preview_only=True, capture_period_seconds=.2)
        l.bind(0xe9f9)
        l.peak_capable = l.supported = True
        l.actual_sens = 512
        l.change_strategy("full")
        self.a = np.tile(np.array([8101,8100,8102,8103],dtype="<u2"),2048)
        x = self.a.astype(np.int64)
        self.meta = META.pack(0,501,1,0,0,0,512,0x94,int(x.sum()),int(x@x))

    def receive(self, part, payload, now):
        l = self.link
        wire = multi_encode(RAW_WAVE,l.node,scan_id=l.pending.ident,seq=part,payload=payload)
        return l.accept(MultiFrameParser().feed(wire)[0],now)

    def test_late_header_missing_part_retry_and_fresh_manual(self):
        l = self.link
        l.tick(0.)
        self.assertEqual(self.sent[-1][-1],PIPE_TAG)
        data = encode(self.a,2,False,True)
        for i in reversed(range(1,packed_parts(2))):
            if i != 3:
                self.receive(i,data[232*(i-1):232*i],.1)
        self.receive(0,self.meta,.2)
        l.tick(.57)
        self.assertEqual(self.sent[-1][2:],(bytes([RAW_CAPTURE,3,1]),PIPE_TAG))
        self.receive(3,data[464:696],.6)
        np.testing.assert_array_equal(l.latest.codes,self.a)
        self.assertTrue(l.latest.prefetched)
        self.assertTrue(l.request_raw(.7,manual=True))
        self.assertEqual(self.sent[-1][-1],PACK_TAG)
        self.receive(0,self.meta,.71)
        for i in range(1,packed_parts(2)):
            self.receive(i,data[232*(i-1):232*i],.75)
        self.assertIn("不允许预采集",l.message)
        self.assertTrue(l.pack_disabled)
        l.tick(2.)
        self.assertEqual(len(self.sent[-1]),3)

    def test_legacy_fallback_and_unsolicited_encoded_reply(self):
        l = self.link
        l.peak_capable=False
        l.tick(0.)
        self.assertEqual(len(self.sent[-1]),3)
        self.receive(0,self.meta,.1)
        self.assertIsNone(l.latest)
        self.assertIsNone(l.pending)
        self.assertIn("格式无效",l.message)

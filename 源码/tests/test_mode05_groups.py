"""Four physical node streams, each carrying four 10 Hz lock-in channels."""
import csv
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mode_view import HEADER, decode_info, decode_measurements
from sensor_waveform_viewer import MultiFrameParser, QtWidgets, multi_encode
from utc_delivery import DeliveryWindow

UTC = 1_795_000_000_000
NODES = (0xBB01, 0xBB02, 0xBB03, 0xBB04)


def group(node=NODES[0], index=0, sample_ms=0, timed=False, flags=0x19, **changes):
    fields = dict(utc=UTC+sample_ms if timed else 0, mono=1000+sample_ms,
                  block=index, sync=7 if timed else 0, uncertainty=25 if timed else 0,
                  state=1 if timed else 0, mode=5, channel=0, channels=4, count=4,
                  rate=8000, first=index)
    fields.update(changes)
    payload = HEADER.pack(*fields.values()) + struct.pack("<4I", *[16000+ch*2000+index for ch in range(4)])
    return multi_encode(0x9A, node, seq=index & 65535, flags=flags, payload=payload)


def replay_records():
    info = struct.pack("<BBBBIBBB", 2, 1, 2, 2, 8000, 5, 4, 1)
    for node in NODES:
        yield dict(received_mono_ms=1000, raw_hex=multi_encode(0x96, node, payload=info).hex())
    for cycle in range(100):
        for slot, node in enumerate(NODES):
            # ADC processing completes on its existing 15 ms window boundaries.
            sample = ((cycle*100 + slot*25 + 14)//15)*15
            index = sample//15
            record = group(node, index, sample, timed=cycle >= 30)
            yield dict(received_mono_ms=1000+sample+10, raw_hex=record.hex())
            if cycle == 40:
                retry = group(node, index, sample, timed=True, flags=0x1B)
                yield dict(received_mono_ms=1000+sample+11, raw_hex=retry.hex())


class FourNodeGroups(unittest.TestCase):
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

    def test_group_decoding_and_capability(self):
        wire = group(index=900, sample_ms=13500, timed=True)
        self.assertEqual(len(wire), 67)
        ms = decode_measurements(MultiFrameParser().feed(wire)[0])
        self.assertEqual([m.channel for m in ms], [0, 1, 2, 3])
        self.assertEqual([int(m.values[0]) for m in ms], [16900, 18900, 20900, 22900])
        self.assertTrue(all(m.first == 900 and m.stamp is ms[0].stamp for m in ms))
        info = struct.pack("<BBBBIBB", 2, 1, 2, 2, 8000, 5, 4)
        for suffix in (b"", b"\x01", b"\x81"):
            self.assertEqual(decode_info(info+suffix), (5, 4, 8000))

    def test_invalid_group_rejected_before_any_channel_is_inserted(self):
        for change in (dict(mode=4), dict(channel=1), dict(channels=3), dict(count=1),
                       dict(rate=0), dict(state=1), dict(utc=1), dict(state=3)):
            wire = group(**change)
            with self.assertRaises(ValueError):
                decode_measurements(MultiFrameParser().feed(wire)[0])
            self.w.on_bytes(wire)
            self.assertFalse(self.w.mode_panel.streams)
        for flags in (0x10, 0x1D, 0x39):
            self.w.on_bytes(group(flags=flags))
            self.assertFalse(self.w.mode_panel.streams)

    def test_four_nodes_1600_values_utc_transition_and_retry_deduplication(self):
        for record in replay_records():
            self.w.input_timestamp = record["received_mono_ms"] / 1000
            wire = bytes.fromhex(record["raw_hex"])
            self.w.on_bytes(wire[:17])
            self.w.on_bytes(wire[17:])
        self.w.input_timestamp = None
        panel = self.w.mode_panel
        self.assertEqual(self.w.total_samples, 1600)
        self.assertEqual(len(panel.streams), 16)
        for key, stream in panel.streams.items():
            self.assertEqual(len(stream), 100, key)
            self.assertEqual(sum(m.stamp.valid for m in stream), 70)
            differences = [b.stamp.mono_ms-a.stamp.mono_ms for a, b in zip(stream, list(stream)[1:])]
            self.assertTrue(set(differences) <= {90, 105})
            self.assertAlmostEqual((stream[-1].start-stream[0].start)/99, .1, delta=.0001)
        panel.refresh()
        self.assertEqual(len(panel.curves), 16)
        self.assertTrue(all(19 <= len(c.yData) <= 22 for c in panel.curves.values()))
        for node in NODES:
            for samples in zip(*(panel.streams[node, 5, ch] for ch in range(4))):
                self.assertEqual(len({(m.first, m.stamp.mono_ms, m.start) for m in samples}), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"all16.csv"
            panel.write_csv(path)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1600)
            self.assertEqual(sum(bool(row["sampled_at_utc_us"]) for row in rows), 1120)
            self.assertEqual({row["adc_channel"] for row in rows}, {"0", "1", "2", "3"})
            target = (NODES[0], 5, 2)
            box = panel.channel_box
            box.setCurrentIndex(next(i for i in range(box.count()) if box.itemData(i) == target))
            panel.mask_button.click()
            panel.write_csv(path)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                filtered = list(csv.DictReader(handle))
            self.assertEqual(filtered, [r for r in rows if (r["node_id"], r["adc_channel"]) != ("0xBB01", "2")])
            self.assertEqual((len(panel.curves), len(filtered)), (15, 1500))

    def test_reconnect_allows_new_index_origin(self):
        self.w.on_bytes(group(index=9))
        self.w.on_bytes(group(index=9, flags=0x1B))
        self.assertEqual(self.w.total_samples, 4)
        self.w.on_bytes(multi_encode(0xA1, NODES[0], payload=bytes(16)))
        self.w.on_bytes(group(index=0))
        self.assertEqual(self.w.total_samples, 8)
        self.assertTrue(all(stream[-1].epoch == 1 for stream in self.w.mode_panel.streams.values()))

    def test_shipped_fixture_matches_generator(self):
        actual = [json.loads(line) for line in (Path(__file__).parent/"fixtures/mode05_four_nodes_10hz.jsonl").read_text().splitlines()]
        self.assertEqual(actual, list(replay_records()))

"""Replay the UART fixtures through the packaged Windows EXE without opening a port."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

CASES = {
    "seven_modes_uart": (20, 20, 7),
    "indoor_uart": (278, 150, 1),
    "magnetic_uart": (101, 9600, 1),
    "mode05_slots": (20, 20, 1),
    "mode05_eight_nodes": (136, 128, 8),
    "mode05_dac_scan": (11, 4, 1),
    "mode05_four_nodes_10hz": (408, 1600, 4),
    "mode05_single_channel_scan": (3, 0, 1),
    "single_dc_dac_scan": (8, 0, 2),
    "magnetic_continuous_adc4": (200, 16000, 1),
}


def verify(exe):
    fixtures = Path(__file__).resolve().parent / "fixtures"
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        for name, expected in CASES.items():
            report = Path(folder) / (name + ".json")
            subprocess.run([str(exe), "--log", str(fixtures / (name + ".jsonl")),
                            "--smoke-test", "--report", str(report)],
                           check=True, timeout=90, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
            data = json.loads(report.read_text(encoding="utf8"))
            summary = data["import"]
            assert tuple(summary[k] for k in ("frames", "samples", "nodes")) == expected, name
            assert summary["rejected_log_frames"] == 0 and data["serial_baud"] == 2_000_000, name
            assert data["dc_discharge_enabled"] is False, name
            if name == 'magnetic_continuous_adc4':
                assert data['magnetic_points']==16000 and data['magnetic_gaps']==0, name
                assert data['magnetic_capture_gaps']==0 and data['magnetic_visible_breaks']==0, name
            if name == "mode05_dac_scan":
                assert data["scan_sweeps"] == [
                    {"node": 0xbb05, "scan_id": 0x2345, "points": 5, "expected": 5, "restored": 1500}
                ], name
            if name == "mode05_single_channel_scan":
                assert data["scan_targets"] == {"2345/0009": 2}, name
                assert data["scan_sweeps"] == [
                    {"node": 0x2345, "scan_id": 9, "points": 2, "expected": 2, "restored": 999}
                ], name
            if name == "single_dc_dac_scan":
                assert data['scan_sweeps'] == [
                    {'node':0x3303,'scan_id':3,'points':1,'expected':2,'restored':1234},
                    {'node':0x4404,'scan_id':4,'points':1,'expected':2,'restored':4321},
                ], name
            if name in ("mode05_slots", "mode05_eight_nodes"):
                tracks = data["displayed_tracks"]
                assert data["view_window_s"] == 2, name
                if name == "mode05_slots":
                    assert len(tracks) == 4 and all(t["values"] == 3 for t in tracks.values()), name
                else:
                    # Only channels with an update in the last 2 s are drawn. A
                    # preceding result anchors the visible segment at the left edge.
                    assert len(data["mode_channels"]) == 32, name
                    assert len(tracks) == 20 and all(t["values"] == 2 for t in tracks.values()), name
                assert all(t["breaks"] == 0 for t in tracks.values()), name
            if name == "mode05_four_nodes_10hz":
                tracks = data["displayed_tracks"]
                assert len(data["mode_channels"]) == 16, name
                assert set(data["mode_channels"].values()) == {100}, name
                assert len(tracks) == 16, name
                assert all(19 <= t["values"] <= 22 and t["breaks"] == 0 for t in tracks.values()), name
            results[name] = data
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.exe.resolve()), ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(result + "\n", encoding="utf8")
    else:
        print(result)

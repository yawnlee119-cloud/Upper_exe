"""Verify source regressions and run the actual packaged Qt application."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def main():
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"tests_run": result.testsRun, "failures": len(result.failures),
              "errors": len(result.errors), "source_pass": result.wasSuccessful()}
    out = ROOT / "验证"
    out.mkdir(exist_ok=True)
    executable = ROOT / "传感器波形查看器_UTC交付版.exe"
    if executable.exists():
        smoke = out / "EXE启动与日志验证.json"
        run = subprocess.run([str(executable), "--smoke-test", "--log",
                              str(ROOT / "tests/fixtures/indoor_uart.jsonl"), "--report", str(smoke)],
                             cwd=ROOT, env=os.environ.copy(), timeout=90)
        if run.returncode == 0 and smoke.exists():
            detail = json.loads(smoke.read_text(encoding="utf-8"))
            report["packaged_app"] = detail
            report["exe_pass"] = (detail.get("plot_points") == 150 and
                                   detail.get("import", {}).get("samples") == 150)
        else:
            report["exe_pass"] = False
        magnetic_smoke=out/"EXE磁场验证.json"
        run=subprocess.run([str(executable),"--smoke-test","--log",str(ROOT/"tests/fixtures/magnetic_uart.jsonl"),"--report",str(magnetic_smoke)],cwd=ROOT,env=os.environ.copy(),timeout=90)
        report["magnetic_exe_pass"]=False
        if run.returncode==0 and magnetic_smoke.exists():
            detail=json.loads(magnetic_smoke.read_text(encoding="utf-8"))
            report["magnetic_packaged_app"]=detail
            report["magnetic_exe_pass"]=(detail.get("magnetic_points")==9600 and detail.get("import",{}).get("samples")==9600)
        report["exe_sha256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
    original = ROOT.parent / "SensorWaveformViewer"
    if original.exists():
        baseline = json.loads((ROOT / "原版文件基线.json").read_text(encoding="utf-8"))
        changed = [name for name, digest in baseline.items()
                   if not (original / name).exists() or
                   hashlib.sha256((original / name).read_bytes()).hexdigest() != digest]
        report["original_files_checked"] = len(baseline)
        report["original_files_changed"] = changed
    (out / "验证结果.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["source_pass"] and report.get("exe_pass", True) and report.get("magnetic_exe_pass",True) and not report.get("original_files_changed") else 1


if __name__ == "__main__":
    sys.exit(main())

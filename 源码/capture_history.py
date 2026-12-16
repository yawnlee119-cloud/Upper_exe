"""Persistent acquisition records stored beside the application."""

from dataclasses import asdict, fields
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from sensor_waveform_viewer import SampleTime
from tmr_current import CurrentWindow, current_calibration, measure_snapshot
from tmr_current_view import RecordedWindow
from tmr_wireless import Snapshot


CURRENT_ARRAYS = ("time_s", "wave_ma", "analysis_ma")
CAPTURE_FILE = re.compile(r"采集-(\d{20})-[0-9a-f]{32}\.npz")


def write_capture(stream, view, record):
    metadata = {"version": 1, "view": view, "source": record.source, "clock": record.clock, "field": record.field}
    arrays = {}
    raw = record.raw_snapshot
    if raw is not None:
        metadata["raw"] = {field.name: getattr(raw, field.name)
                           for field in fields(Snapshot) if field.name not in ("stamp", "codes")}
        metadata["raw"]["stamp"] = asdict(raw.stamp)
        arrays["codes"] = raw.codes
    if isinstance(record.reading, CurrentWindow):
        metadata["current"] = {field.name: getattr(record.reading, field.name)
                               for field in fields(CurrentWindow) if field.name not in CURRENT_ARRAYS}
        for name in CURRENT_ARRAYS:
            values = getattr(record.reading, name)
            if values is not None:
                arrays[name] = values
    np.savez_compressed(stream, metadata=json.dumps(metadata, ensure_ascii=False), **arrays)


def read_capture(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata["version"] != 1 or metadata["view"] not in ("single", "multi"):
            raise ValueError("采集记录格式不受支持")
        raw = None
        if "raw" in metadata:
            raw_fields = metadata["raw"]
            raw_fields["stamp"] = SampleTime(**raw_fields["stamp"])
            raw = Snapshot(codes=archive["codes"], **raw_fields)
        if "current" in metadata:
            arrays = {name: archive[name] for name in CURRENT_ARRAYS if name in archive}
            current = CurrentWindow(**metadata["current"], **arrays)
            record = RecordedWindow(metadata["source"], metadata["clock"], current, raw)
        elif raw is not None:
            record = RecordedWindow(metadata["source"], metadata["clock"], raw, field=metadata.get("field", False))
            node_text = record.source.split(" · ", 1)[0]
            if re.fullmatch(r"0x[0-9A-Fa-f]{4}", node_text):
                node = int(node_text, 16)
                if not record.field and current_calibration(node, raw.sens) is not None:
                    record = RecordedWindow(record.source, record.clock, measure_snapshot(raw, node=node), raw)
        else:
            raise ValueError("采集记录缺少波形")
        return metadata["view"], record


class CaptureHistory:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else None
        self.entries = []
        self.skipped = 0
        self.files = {}
        self.limit_mib, self.limit_count = self.read_limits()
        self.cleanup_error = ""
        self.cleared_through_ns = self.read_cutoff()
        self.last_saved_ns = self.cleared_through_ns
        if self.directory is not None and self.directory.is_dir():
            for saved_ns, path in self.capture_files():
                if saved_ns <= self.cleared_through_ns:
                    continue
                try:
                    entry = read_capture(path)
                    self.remember(path, entry[1])
                    self.entries.append(entry)
                    self.last_saved_ns = max(self.last_saved_ns, saved_ns)
                except (OSError, BadZipFile, AttributeError, KeyError, TypeError, ValueError):
                    self.skipped += 1

    def read_limits(self):
        if self.directory:
            try:
                settings = json.loads((self.directory / ".limits.json").read_text(encoding="utf8"))
                mib, count = settings["MiB"], settings["records"]
                if all(type(i) is int and 0 <= i <= 1000000 for i in (mib, count)):
                    return mib, count
            except (OSError, ValueError, TypeError, KeyError):
                pass
        return 0, 0

    def remember(self, path, record):
        info = path.stat()
        self.files[id(record)] = path, info.st_size, info.st_mtime_ns

    @property
    def stored_bytes(self):
        return sum(item[1] for item in self.files.values())

    def configure(self, mib, count):
        if not all(type(i) is int and 0 <= i <= 1000000 for i in (mib, count)):
            raise ValueError("历史容量超出范围")
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
            tmp = None
            try:
                with NamedTemporaryFile(dir=self.directory, delete=False) as file:
                    tmp = Path(file.name)
                    file.write(json.dumps({"MiB":mib,"records":count}).encode())
                tmp.replace(self.directory / ".limits.json")
            finally:
                if tmp:
                    tmp.unlink(missing_ok=True)
        self.limit_mib, self.limit_count = mib, count
        return self.trim()

    def excess(self, mib, count):
        # Skip unrecognized files, failed writes and records outside this history.
        items = [entry for entry in self.entries if id(entry[1]) in self.files or not self.directory]
        total = self.stored_bytes
        victims = []
        for view, record in items[:-1]:
            if not ((count and len(items)-len(victims)>count) or (mib and total > mib*1048576)):
                break
            victims.append((view, record))
            if self.directory:
                total -= self.files[id(record)][1]
        return victims

    def trim(self):
        self.cleanup_error = ""
        removed = []
        if not self.limit_mib and not self.limit_count:
            return removed
        for view, record in self.excess(self.limit_mib, self.limit_count):
            if self.directory:
                path, size, stamp = self.files[id(record)]
                try:
                    if path.exists():
                        info = path.stat()
                        if (path.parent != self.directory or not CAPTURE_FILE.fullmatch(path.name)
                                or path.is_symlink() or (info.st_size,info.st_mtime_ns) != (size,stamp)):
                            raise OSError("记录文件已变化，已停止循环清理")
                        path.unlink()
                except OSError as exc:
                    self.cleanup_error = str(exc)
                    break
                self.files.pop(id(record))
            removed.append((view,record))
        if removed:
            gone = {id(record) for _,record in removed}
            self.entries[:] = [item for item in self.entries if id(item[1]) not in gone]
        return removed

    def capture_files(self):
        for path in sorted(self.directory.glob("采集-*.npz")):
            match = CAPTURE_FILE.fullmatch(path.name)
            if match:
                yield int(match[1]), path

    def read_cutoff(self):
        if self.directory is None:
            return 0
        try:
            return int((self.directory / ".cleared-through").read_text(encoding="ascii"))
        except (OSError, ValueError):
            return 0

    def add(self, view, record):
        self.entries.append((view, record))
        if self.directory is None:
            return self.trim()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.last_saved_ns = max(time.time_ns(), self.last_saved_ns + 1, self.read_cutoff() + 1)
        destination = self.directory / f"采集-{self.last_saved_ns:020d}-{uuid4().hex}.npz"
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                write_capture(stream, view, record)
            temporary.replace(destination)
            self.remember(destination, record)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

        return self.trim()

    def clear(self):
        files_left = 0
        if self.directory is not None and self.directory.is_dir():
            files = list(self.capture_files())
            cutoff = max(self.read_cutoff(), self.last_saved_ns, files[-1][0] if files else 0)
            temporary = None
            try:
                # Commit the clear before removing files, so an interruption cannot restore old rows.
                with NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(str(cutoff).encode("ascii"))
                temporary.replace(self.directory / ".cleared-through")
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            self.cleared_through_ns = cutoff
            for _, path in files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    files_left += 1
        self.entries.clear()
        self.files.clear()
        self.skipped = 0
        return files_left


def history_settings(parent, history):
    from PyQt5 import QtWidgets as q
    dialog = q.QDialog(parent)
    dialog.setWindowTitle("采集历史 · 循环存储")
    form = q.QFormLayout(dialog)
    form.addRow(q.QLabel(f"已载入 {len(history.entries)} 组，文件共 {history.stored_bytes/1048576:.2f} MiB"))
    size, count = q.QSpinBox(), q.QSpinBox()
    for box, value, unit in [(size,history.limit_mib," MiB"),(count,history.limit_count," 组")]:
        box.setRange(0,1000000)
        box.setSpecialValueText("不限")
        box.setSuffix(unit)
        box.setValue(value)
    form.addRow("文件总容量",size)
    form.addRow("记录总组数",count)
    form.addRow(q.QLabel("设为 0 表示不限。任一上限达到后，按保存时间先删最旧的整组。\n"
                         "一对一和一对多共用限额。连续缓存、其他文件和手动导出不受影响。\n"
                         "新记录写入成功后才轮换，至少保留最新一组。"))
    actions = q.QDialogButtonBox(q.QDialogButtonBox.Save | q.QDialogButtonBox.Cancel)
    actions.accepted.connect(dialog.accept)
    actions.rejected.connect(dialog.reject)
    form.addRow(actions)
    if dialog.exec_():
        mib, groups = size.value(),count.value()
        victims = history.excess(mib, groups)
        if victims and q.QMessageBox.question(parent,"确认调整历史容量",
                f"应用新上限会立即删除最旧的 {len(victims)} 组记录，无法撤销。继续吗？",
                q.QMessageBox.Yes | q.QMessageBox.Cancel, q.QMessageBox.Cancel) != q.QMessageBox.Yes:
            return
        try:
            return history.configure(mib, groups)
        except OSError as exc:
            q.QMessageBox.warning(parent,"无法保存历史设置",str(exc))

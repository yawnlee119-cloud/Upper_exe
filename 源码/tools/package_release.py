"""Package this independent viewer with source, executable and verification evidence."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
manifest = ROOT / "交付文件清单.json"
archive = ROOT.parent / "数据中继项目/上位机UTC交付包_20261110.zip"


def included(path):
    relative = path.relative_to(ROOT)
    return not any(part == "__pycache__" or part.startswith("build") or part.startswith(".git")
                   for part in relative.parts)


files = sorted(path for path in ROOT.rglob("*") if path.is_file() and included(path) and path != manifest)
manifest.write_text(json.dumps({str(path.relative_to(ROOT)): {
    "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
} for path in files}, ensure_ascii=False, indent=2), encoding="utf-8")
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
    for path in [*files, manifest]:
        output.write(path, Path(ROOT.name) / path.relative_to(ROOT))
with zipfile.ZipFile(archive) as check:
    assert check.testzip() is None
    for path in [*files, manifest]:
        packaged = check.read(str(Path(ROOT.name) / path.relative_to(ROOT)).replace("\\", "/"))
        assert hashlib.sha256(packaged).digest() == hashlib.sha256(path.read_bytes()).digest()
print(json.dumps({"archive": str(archive), "files": len(files) + 1,
                  "bytes": archive.stat().st_size}, ensure_ascii=False))

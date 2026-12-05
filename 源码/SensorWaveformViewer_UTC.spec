# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import sys

library_bin = Path(sys.base_prefix) / 'Library' / 'bin'
conda_dlls = ('ffi-8.dll', 'libbz2.dll', 'libexpat.dll', 'libssl-3-x64.dll', 'libcrypto-3-x64.dll')
binaries = [(str(library_bin / name), '.') for name in conda_dlls if (library_bin / name).is_file()]
a = Analysis(['launch_utc.py'], pathex=[], binaries=binaries, datas=[], hiddenimports=[],
             hookspath=[], hooksconfig={}, runtime_hooks=[], excludes=[], noarchive=False, optimize=0)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='TMR_Current_Monitor',
          debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
          console=False, disable_windowed_traceback=False,
          argv_emulation=False, target_arch=None, codesign_identity=None, entitlements_file=None)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='TMR_Current_Monitor')

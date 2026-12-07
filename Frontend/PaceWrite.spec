# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for PaceWrite Windows desktop application."""

import os
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

_FRONTEND_DIR = os.path.abspath(SPECPATH)
_BACKEND_DIR = os.path.abspath(os.path.join(_FRONTEND_DIR, "..", "Backend"))

datas = []
datas += collect_data_files("onnx_asr")
datas += collect_data_files("_sounddevice_data")

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "config",
    "pyttsx3.drivers",
    "pyttsx3.drivers.sapi5",
    "pythoncom",
    "pywintypes",
    "onnx_asr.models.whisper",
    "onnx_asr.preprocessors.numpy_preprocessor",
    "onnx_asr.preprocessors.resampler",
    "rapidfuzz",
]
hiddenimports += collect_submodules("pacewrite_backend")
hiddenimports += collect_submodules("comtypes")

excludes = [
    "ctranslate2",
    "faster_whisper",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "tkinter",
]

a = Analysis(
    [os.path.join(_FRONTEND_DIR, "main.py")],
    pathex=[_FRONTEND_DIR, _BACKEND_DIR],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PaceWrite",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PaceWrite",
)

"""PaceWrite desktop application entry point."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Allow Frontend to import sibling Backend package cleanly without altering architecture.
_FRONTEND_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _FRONTEND_DIR.parent / "Backend"
if not getattr(sys, "frozen", False):
    for _dir in (_FRONTEND_DIR, _BACKEND_DIR):
        if str(_dir) not in sys.path:
            sys.path.insert(0, str(_dir))

from PySide6.QtWidgets import QApplication, QMessageBox

from pacewrite_backend.audio.microphone import SoundDeviceMicrophoneBackend
from pacewrite_backend.audio.speech_recognition import create_stt_backend
from pacewrite_backend.audio.text_to_speech import (
    CompositeTTSBackend,
    KokoroOnnxTTSBackend,
    WindowsSAPI5TTSBackend,
)
from pacewrite_backend.storage.settings_store import SettingsStore
from pacewrite_frontend.bridge import SessionBridge
from pacewrite_frontend.ui.main_window import MainWindow


def _configure_logging() -> logging.Logger:
    local_app_data = os.environ.get("LOCALAPPDATA")
    log_dir = (
        Path(local_app_data) / "PaceWrite"
        if local_app_data
        else Path.home() / ".pacewrite"
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "pacewrite.log"
    logging.basicConfig(
        filename=str(log_path),
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return logging.getLogger("pacewrite.main")


def main() -> int:
    """Launch PACE Windows desktop application."""
    logger = _configure_logging()
    logger.info("Starting PACE (frozen=%s)", getattr(sys, "frozen", False))

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("PACE")

    try:
        settings_store = SettingsStore()
        config = settings_store.load()

        tts = CompositeTTSBackend(
            [
                KokoroOnnxTTSBackend(),
                WindowsSAPI5TTSBackend(),
            ]
        )
        stt = create_stt_backend(config)
        mic = SoundDeviceMicrophoneBackend()

        bridge = SessionBridge(
            settings_store=settings_store,
            config=config,
            tts=tts,
            stt=stt,
            microphone=mic,
        )
        window = MainWindow(bridge)
        app.aboutToQuit.connect(bridge.shutdown)
        window.show()
        bridge.preload_stt_async()
        logger.info("MainWindow shown; entering Qt event loop.")
        rc = app.exec()
        logger.info("PACE exited cleanly with code %s.", rc)
        return rc
    except Exception as exc:
        logger.exception("Fatal startup error: %s", exc)
        QMessageBox.critical(None, "PACE Startup Error", str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

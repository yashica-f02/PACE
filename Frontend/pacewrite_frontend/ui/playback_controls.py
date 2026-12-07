"""Playback and manual session control bar."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from pacewrite_backend.models import AppState


class PlaybackControlsWidget(QWidget):
    """Primary dictation controls synchronized strictly with Backend AppState."""

    start_clicked = Signal()
    pause_clicked = Signal()
    resume_clicked = Signal()
    stop_clicked = Signal()
    repeat_clicked = Signal()
    next_clicked = Signal()
    listen_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()
        self.update_for_state(AppState.READY.value)

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.start_button = QPushButton("Start")
        self.pause_button = QPushButton("Pause")
        self.resume_button = QPushButton("Resume")
        self.stop_button = QPushButton("Stop")
        self.repeat_button = QPushButton("Repeat")
        self.next_button = QPushButton("Next")
        self.listen_button = QPushButton("Listen (Mic)")

        self.start_button.setObjectName("PrimaryButton")

        for btn in (
            self.start_button,
            self.pause_button,
            self.resume_button,
            self.stop_button,
            self.repeat_button,
            self.next_button,
            self.listen_button,
        ):
            btn.setMinimumHeight(34)
            layout.addWidget(btn)

        self.start_button.clicked.connect(self.start_clicked.emit)
        self.pause_button.clicked.connect(self.pause_clicked.emit)
        self.resume_button.clicked.connect(self.resume_clicked.emit)
        self.stop_button.clicked.connect(self.stop_clicked.emit)
        self.repeat_button.clicked.connect(self.repeat_clicked.emit)
        self.next_button.clicked.connect(self.next_clicked.emit)
        self.listen_button.clicked.connect(self.listen_clicked.emit)

    def update_for_state(self, state_name: str) -> None:
        """Enable only actions valid in the current Backend state."""
        can_start = state_name in (
            AppState.READY.value,
            AppState.COMPLETED.value,
            AppState.ERROR.value,
        )
        is_paused = state_name == AppState.PAUSED.value
        is_active = state_name in (
            AppState.SPEAKING.value,
            AppState.LISTENING.value,
            AppState.TRANSCRIBING.value,
            AppState.MATCHING.value,
        )
        is_loading = state_name == AppState.LOADING.value

        self.start_button.setEnabled(can_start)
        self.pause_button.setEnabled(is_active)
        self.resume_button.setEnabled(is_paused)
        self.stop_button.setEnabled(is_active or is_paused or is_loading)
        self.repeat_button.setEnabled(
            is_active or is_paused or state_name == AppState.COMPLETED.value
        )
        self.next_button.setEnabled(is_active or is_paused)
        self.listen_button.setEnabled(
            state_name in (AppState.SPEAKING.value, AppState.PAUSED.value)
        )

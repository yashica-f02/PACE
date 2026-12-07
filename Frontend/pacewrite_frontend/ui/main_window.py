"""Clean two-page PySide6 desktop window for PaceWrite."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config import PaceWriteConfig
from pacewrite_backend.core.adaptive_controller import PaceUpdate
from pacewrite_backend.models import AppState, Chunk, CursorSnapshot, STTResult, VoiceInfo
from pacewrite_frontend.bridge import SessionBridge
from pacewrite_frontend.ui.settings_dialog import SettingsDialog
from pacewrite_frontend.ui.text_editor import TextEditorWidget

_STATE_DISPLAY: dict[str, tuple[str, str]] = {
    AppState.READY.value: ("Ready", "#E5E7EB"),
    AppState.LOADING.value: ("Loading Model...", "#DBEAFE"),
    AppState.SPEAKING.value: ("Speaking", "#FEF3C7"),
    AppState.LISTENING.value: ("Listening", "#DCFCE7"),
    AppState.TRANSCRIBING.value: ("Processing...", "#E0E7FF"),
    AppState.MATCHING.value: ("Matching...", "#E0E7FF"),
    AppState.PAUSED.value: ("Paused", "#F3F4F6"),
    AppState.COMPLETED.value: ("Completed", "#D1FAE5"),
    AppState.ERROR.value: ("Error", "#FEE2E2"),
}


class MainWindow(QMainWindow):
    """Two-page distraction-free interface: (1) Content input, (2) Live colored reading."""

    def __init__(self, bridge: SessionBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._voices: list[VoiceInfo] = []
        self._current_state = AppState.READY.value
        self._syncing_voice_bar = False

        self._popup_timer = QTimer(self)
        self._popup_timer.setSingleShot(True)
        self._popup_timer.setInterval(5000)
        self._popup_timer.timeout.connect(self._hide_muted_popup)

        self.setWindowTitle("PACE — Adaptive Voice Dictation")
        self.setMinimumSize(820, 620)

        self._build_ui()
        self._apply_minimal_style()
        self._connect_signals()
        self._bridge.load_voices_async()

    def _build_ui(self) -> None:
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        # ==================== PAGE 1: INPUT / SETUP ====================
        self.input_page = QWidget()
        p1 = QVBoxLayout(self.input_page)
        p1.setContentsMargins(24, 20, 24, 24)
        p1.setSpacing(12)

        top1 = QHBoxLayout()
        self.brand_title_label = QLabel("PACE")
        self.brand_title_label.setObjectName("BrandCalligraphyTitle")
        self.brand_title_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        title_font = QFont("Lucida Calligraphy", 34)
        title_font.setBold(True)
        title_font.setItalic(True)
        self.brand_title_label.setFont(title_font)

        self.input_settings_button = QPushButton("Settings")
        self.input_settings_button.setFixedWidth(90)

        top1.addWidget(self.brand_title_label)
        top1.addStretch()
        top1.addWidget(self.input_settings_button)
        p1.addLayout(top1)

        step_label = QLabel("Paste your content to dictate at your pace")
        step_font = QFont("Segoe UI", 12)
        step_font.setBold(True)
        step_label.setFont(step_font)
        p1.addWidget(step_label)

        # Compact Voice & Speed selector right on the start page
        voice_bar = QHBoxLayout()
        voice_bar.setSpacing(8)
        self.voice_combo = QComboBox()
        self.voice_combo.setMinimumWidth(260)
        self.test_voice_button = QPushButton("Test Voice")
        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(80, 350)
        self.rate_spin.setSingleStep(10)
        self.rate_spin.setSuffix(" WPM")
        self.rate_spin.setValue(self._bridge.config.tts_rate_wpm)
        self.rate_spin.setToolTip("How fast the reader speaks aloud (words per minute)")
        self.speak_punctuation_checkbox = QCheckBox(
            "Speak punctuation & symbols aloud (comma, full stop, etc.)"
        )
        self.speak_punctuation_checkbox.setChecked(self._bridge.config.speak_punctuation)

        voice_bar.addWidget(QLabel("Voice:"))
        voice_bar.addWidget(self.voice_combo)
        voice_bar.addWidget(self.test_voice_button)
        voice_bar.addSpacing(12)
        voice_bar.addWidget(QLabel("Voice Speed:"))
        voice_bar.addWidget(self.rate_spin)
        voice_bar.addStretch()
        p1.addLayout(voice_bar)

        symbol_bar = QHBoxLayout()
        symbol_bar.setSpacing(8)
        symbol_bar.addWidget(self.speak_punctuation_checkbox)
        symbol_bar.addStretch()
        p1.addLayout(symbol_bar)

        self.input_editor = TextEditorWidget(show_header_buttons=True)
        p1.addWidget(self.input_editor, stretch=1)

        # Clear voice command guide shown at the start
        guide_frame = QFrame()
        guide_frame.setObjectName("VoiceGuideFrame")
        guide_layout = QVBoxLayout(guide_frame)
        guide_layout.setContentsMargins(12, 8, 12, 8)
        guide_layout.setSpacing(2)
        guide_title = QLabel("Voice Commands While Writing:")
        guide_title_font = QFont("Segoe UI", 9)
        guide_title_font.setBold(True)
        guide_title.setFont(guide_title_font)
        self.voice_guide_label = QLabel(
            '• Say "hmm" or "next" when you have written the text to hear the next part (learns faster pace).\n'
            '• Say "wait" or "pause" to pause anytime, and "resume" or "start" to continue.\n'
            '• Say the last word you wrote (e.g. "testing") to jump back and slow down to your pace.'
        )
        self.voice_guide_label.setWordWrap(True)
        guide_layout.addWidget(guide_title)
        guide_layout.addWidget(self.voice_guide_label)
        p1.addWidget(guide_frame)

        start_row = QHBoxLayout()
        start_row.addStretch()
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("PrimaryButton")
        self.start_button.setFixedSize(200, 44)
        start_font = QFont("Segoe UI", 12)
        start_font.setBold(True)
        self.start_button.setFont(start_font)
        start_row.addWidget(self.start_button)
        start_row.addStretch()
        p1.addLayout(start_row)

        self.stack.addWidget(self.input_page)

        # ==================== PAGE 2: ACTIVE READING ====================
        self.session_page = QWidget()
        p2 = QVBoxLayout(self.session_page)
        p2.setContentsMargins(20, 16, 20, 18)
        p2.setSpacing(10)

        # Top-left Back button + compact status & progress bar
        top2 = QHBoxLayout()
        top2.setSpacing(10)

        self.back_button = QPushButton("← Back")
        self.back_button.setFixedWidth(90)
        self.back_button.setFixedHeight(30)

        self.state_badge = QLabel("Ready")
        self.state_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state_badge.setMinimumWidth(120)
        self.state_badge.setFixedHeight(28)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(16)

        self.progress_label = QLabel("0 / 0 words (0%)")
        self.pace_label = QLabel(f"Pace: {self._bridge.config.initial_wpm:.0f} WPM")

        self.session_settings_button = QPushButton("Settings")
        self.session_settings_button.setFixedWidth(84)

        top2.addWidget(self.back_button)
        top2.addWidget(self.state_badge)
        top2.addWidget(self.progress_bar, stretch=1)
        top2.addWidget(self.progress_label)
        top2.addWidget(self.pace_label)
        top2.addWidget(self.session_settings_button)
        p2.addLayout(top2)

        # Main live word-colored reading area
        self.reading_view = TextEditorWidget(show_header_buttons=False)
        self.reading_view.set_editable(False)
        p2.addWidget(self.reading_view, stretch=1)

        # Light auto-dismissing popup when Mic is Off and speech is detected
        self.muted_popup = QFrame()
        self.muted_popup.setObjectName("MutedSpeechPopup")
        popup_layout = QHBoxLayout(self.muted_popup)
        popup_layout.setContentsMargins(12, 8, 12, 8)
        popup_layout.setSpacing(10)

        self.muted_popup_label = QLabel(
            "Are you saying something? Or do you wanna repeat?"
        )
        popup_font = QFont("Segoe UI", 10)
        popup_font.setBold(True)
        self.muted_popup_label.setFont(popup_font)

        self.popup_repeat_button = QPushButton("Repeat")
        self.popup_mic_on_button = QPushButton("Turn Mic On")
        self.popup_close_button = QPushButton("×")
        self.popup_close_button.setFixedSize(28, 28)
        self.popup_close_button.setToolTip("Dismiss")

        popup_layout.addWidget(self.muted_popup_label, stretch=1)
        popup_layout.addWidget(self.popup_repeat_button)
        popup_layout.addWidget(self.popup_mic_on_button)
        popup_layout.addWidget(self.popup_close_button)
        self.muted_popup.setVisible(False)
        p2.addWidget(self.muted_popup)

        # Subtle status + optional manual phrase correction row
        rec_row = QHBoxLayout()
        rec_row.setSpacing(8)
        self.feedback_label = QLabel("Say the word you finished to resume from there.")
        self.feedback_label.setMinimumWidth(220)

        self.transcript_input = QLineEdit()
        self.transcript_input.setPlaceholderText(
            "Last heard word/phrase (edit & Confirm if needed)"
        )
        self.confirm_button = QPushButton("Confirm")
        self.confirm_chunk_button = QPushButton("Confirm Chunk")
        self.retry_button = QPushButton("Retry")

        rec_row.addWidget(self.feedback_label, stretch=1)
        rec_row.addWidget(self.transcript_input, stretch=1)
        rec_row.addWidget(self.confirm_button)
        rec_row.addWidget(self.confirm_chunk_button)
        rec_row.addWidget(self.retry_button)
        p2.addLayout(rec_row)

        # Bottom controls: Pause/Resume, Mic On/Off, Mic activity meter, Repeat, Next
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(10)

        self.pause_resume_button = QPushButton("Pause")
        self.pause_resume_button.setObjectName("PrimaryButton")
        self.pause_resume_button.setMinimumSize(130, 38)

        self.mic_toggle_button = QPushButton("Mic: On")
        self.mic_toggle_button.setObjectName("MicToggleButton")
        self.mic_toggle_button.setCheckable(True)
        self.mic_toggle_button.setChecked(True)
        self.mic_toggle_button.setMinimumSize(115, 38)

        self.mic_level_bar = QProgressBar()
        self.mic_level_bar.setRange(0, 100)
        self.mic_level_bar.setValue(0)
        self.mic_level_bar.setTextVisible(False)
        self.mic_level_bar.setFixedSize(90, 14)

        self.repeat_button = QPushButton("Repeat")
        self.repeat_button.setMinimumHeight(38)
        self.next_button = QPushButton("Next")
        self.next_button.setMinimumHeight(38)

        bottom_row.addWidget(self.pause_resume_button)
        bottom_row.addWidget(self.mic_toggle_button)
        bottom_row.addWidget(self.mic_level_bar)
        bottom_row.addStretch()
        bottom_row.addWidget(self.repeat_button)
        bottom_row.addWidget(self.next_button)
        p2.addLayout(bottom_row)

        self.personal_speed_label = QLabel(
            f"Your speed is {self._bridge.config.initial_wpm:.0f} words per min"
        )
        self.personal_speed_label.setObjectName("PersonalSpeedBar")
        self.personal_speed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        speed_font = QFont("Segoe UI", 10)
        speed_font.setBold(True)
        self.personal_speed_label.setFont(speed_font)
        p2.addWidget(self.personal_speed_label)

        self.stack.addWidget(self.session_page)
        self.stack.setCurrentIndex(0)

    def _apply_minimal_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background-color: #F9FAFB; }
            QLabel { color: #1F2937; }
            #BrandCalligraphyTitle {
                font-family: "Lucida Calligraphy", "Segoe Script", "Monotype Corsiva", "Georgia", serif;
                font-size: 38px;
                font-style: italic;
                font-weight: bold;
                color: #1E3A8A;
                letter-spacing: 0px;
                padding: 2px 0px;
            }
            QCheckBox { color: #111827; spacing: 8px; font-weight: 500; }
            QCheckBox::indicator { width: 16px; height: 16px; }
            QCheckBox::indicator:unchecked {
                border: 2px solid #4B5563;
                border-radius: 3px;
                background-color: #FFFFFF;
            }
            QCheckBox::indicator:hover:unchecked { border-color: #2563EB; }
            #PersonalSpeedBar {
                color: #1E3A8A;
                background-color: #EFF6FF;
                border: 1px solid #BFDBFE;
                border-radius: 6px;
                padding: 4px 10px;
            }
            QPlainTextEdit, QLineEdit {
                background-color: #FFFFFF;
                border: 1px solid #D1D5DB;
                border-radius: 6px;
                padding: 6px 8px;
            }
            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #D1D5DB;
                border-radius: 6px;
                padding: 6px 12px;
                color: #111827;
            }
            QPushButton:hover:enabled { background-color: #F3F4F6; }
            QPushButton:disabled { color: #9CA3AF; background-color: #F3F4F6; }
            QPushButton#PrimaryButton {
                background-color: #2563EB;
                border-color: #1D4ED8;
                color: #FFFFFF;
                font-weight: bold;
            }
            QPushButton#PrimaryButton:hover:enabled { background-color: #1D4ED8; }
            QPushButton#PrimaryButton:disabled {
                background-color: #93C5FD;
                border-color: #93C5FD;
            }
            QPushButton#MicToggleButton:checked {
                background-color: #DCFCE7;
                border-color: #16A34A;
                color: #166534;
                font-weight: bold;
            }
            QPushButton#MicToggleButton:!checked {
                background-color: #FEE2E2;
                border-color: #DC2626;
                color: #991B1B;
                font-weight: bold;
            }
            #MutedSpeechPopup {
                background-color: #FFFBEB;
                border: 1px solid #FCD34D;
                border-radius: 8px;
            }
            #VoiceGuideFrame {
                background-color: #EFF6FF;
                border: 1px solid #BFDBFE;
                border-radius: 8px;
            }
            """
        )

    def _connect_signals(self) -> None:
        # Bridge signals -> UI slots
        self._bridge.state_changed.connect(self._on_state_changed)
        self._bridge.chunk_changed.connect(self._on_chunk_changed)
        self._bridge.progress_updated.connect(self._on_progress_updated)
        self._bridge.transcript_received.connect(self._on_transcript_received)
        self._bridge.pace_updated.connect(self._on_pace_updated)
        self._bridge.status_message.connect(self._on_status_message)
        self._bridge.error_occurred.connect(self._on_error_occurred)
        self._bridge.mic_level_changed.connect(self._on_mic_level_changed)
        self._bridge.word_spoken.connect(self._on_word_spoken)
        self._bridge.muted_speech_detected.connect(self._show_muted_popup)
        self._bridge.pause_timer_started.connect(self.reading_view.start_green_countdown)
        self._bridge.pause_timer_stopped.connect(self.reading_view.stop_green_countdown)
        self._bridge.voices_loaded.connect(self._on_voices_loaded)
        self._bridge.config_changed.connect(self._on_config_changed)

        # Page 1 actions
        self.start_button.clicked.connect(self._on_start_clicked)
        self.input_settings_button.clicked.connect(self._on_open_settings)
        self.voice_combo.currentIndexChanged.connect(self._on_voice_changed)
        self.test_voice_button.clicked.connect(self._on_test_voice_clicked)
        self.rate_spin.valueChanged.connect(self._on_rate_changed)
        self.speak_punctuation_checkbox.toggled.connect(self._on_speak_punctuation_toggled)

        # Page 2 actions
        self.back_button.clicked.connect(self._on_back_clicked)
        self.session_settings_button.clicked.connect(self._on_open_settings)
        self.pause_resume_button.clicked.connect(self._on_pause_resume_clicked)
        self.mic_toggle_button.toggled.connect(self._on_mic_toggled)
        self.repeat_button.clicked.connect(self._bridge.repeat_chunk)
        self.next_button.clicked.connect(self._bridge.manual_next)

        # Transcript correction & popup actions
        self.confirm_button.clicked.connect(self._on_confirm_clicked)
        self.confirm_chunk_button.clicked.connect(self._on_confirm_chunk_clicked)
        self.retry_button.clicked.connect(self._bridge.trigger_manual_listen)
        self.popup_repeat_button.clicked.connect(self._on_popup_repeat)
        self.popup_mic_on_button.clicked.connect(self._on_popup_turn_mic_on)
        self.popup_close_button.clicked.connect(self._hide_muted_popup)

    def _on_voices_loaded(self, voices: list[VoiceInfo]) -> None:
        self._voices = list(voices)
        self._syncing_voice_bar = True
        try:
            self.voice_combo.clear()
            english_voices = [
                v
                for v in voices
                if not v.languages
                or any(lang.casefold().startswith("en") for lang in v.languages)
            ]
            display = english_voices if english_voices else voices
            if not display:
                self.voice_combo.addItem("No system voices found", "")
                self.test_voice_button.setEnabled(False)
            else:
                for v in display:
                    self.voice_combo.addItem(v.name, v.voice_id)
                self.test_voice_button.setEnabled(True)
                saved_id = self._bridge.config.tts_voice_id
                idx = self.voice_combo.findData(saved_id) if saved_id else 0
                if idx >= 0:
                    self.voice_combo.setCurrentIndex(idx)
        finally:
            self._syncing_voice_bar = False

    def _on_voice_changed(self) -> None:
        if self._syncing_voice_bar:
            return
        voice_id = str(self.voice_combo.currentData() or "")
        if voice_id:
            self._bridge.set_voice(voice_id)

    def _on_test_voice_clicked(self) -> None:
        voice_id = str(self.voice_combo.currentData() or "")
        self._bridge.test_voice(voice_id, int(self.rate_spin.value()))

    def _on_rate_changed(self, value: int) -> None:
        if not self._syncing_voice_bar:
            self._bridge.set_speech_rate(int(value))

    def _on_speak_punctuation_toggled(self, checked: bool) -> None:
        if not self._syncing_voice_bar:
            self._bridge.set_speak_punctuation(checked)

    def _on_config_changed(self, cfg: PaceWriteConfig) -> None:
        self._syncing_voice_bar = True
        try:
            self.rate_spin.setValue(cfg.tts_rate_wpm)
            self.speak_punctuation_checkbox.setChecked(cfg.speak_punctuation)
            if cfg.tts_voice_id:
                idx = self.voice_combo.findData(cfg.tts_voice_id)
                if idx >= 0:
                    self.voice_combo.setCurrentIndex(idx)
        finally:
            self._syncing_voice_bar = False

    def _on_start_clicked(self) -> None:
        text = self.input_editor.document_text()
        self.transcript_input.clear()
        self._hide_muted_popup()
        self.pace_label.setText(f"Pace: {self._bridge.config.initial_wpm:.0f} WPM")
        self.personal_speed_label.setText(
            f"Your speed is {self._bridge.config.initial_wpm:.0f} words per min"
        )
        self.reading_view.set_document_text(text)
        self.reading_view.set_editable(False)
        if self._bridge.start_session(text):
            self.stack.setCurrentIndex(1)

    def _on_back_clicked(self) -> None:
        self._hide_muted_popup()
        self.reading_view.stop_green_countdown()
        self._bridge.stop_session()
        self.stack.setCurrentIndex(0)

    def _on_pause_resume_clicked(self) -> None:
        if self._current_state == AppState.PAUSED.value:
            self._bridge.resume_session()
        else:
            self._bridge.pause_session()

    def _on_mic_toggled(self, checked: bool) -> None:
        self.mic_toggle_button.setText("Mic: On" if checked else "Mic: Off")
        if checked:
            self._hide_muted_popup()
        else:
            self.mic_level_bar.setValue(0)
        self._bridge.set_mic_enabled(checked)

    def _on_popup_repeat(self) -> None:
        self._hide_muted_popup()
        self._bridge.repeat_chunk()

    def _on_popup_turn_mic_on(self) -> None:
        self._hide_muted_popup()
        if not self.mic_toggle_button.isChecked():
            self.mic_toggle_button.setChecked(True)

    def _show_muted_popup(self) -> None:
        if self.stack.currentIndex() != 1 or self.mic_toggle_button.isChecked():
            return
        self.muted_popup.setVisible(True)
        self._popup_timer.start()

    def _hide_muted_popup(self) -> None:
        self._popup_timer.stop()
        self.muted_popup.setVisible(False)

    def _on_confirm_clicked(self) -> None:
        corrected = self.transcript_input.text().strip()
        self._bridge.confirm_manual_progress(corrected or None)

    def _on_confirm_chunk_clicked(self) -> None:
        self._bridge.confirm_manual_progress(None)

    def _on_open_settings(self) -> None:
        dialog = SettingsDialog(
            self._bridge.config,
            voices=self._voices,
            on_test_voice=self._bridge.test_voice,
            parent=self,
        )
        if dialog.exec():
            self._bridge.save_config(dialog.build_updated_config())

    def _on_state_changed(self, _prev: str, current: str, reason: str) -> None:
        self._current_state = current
        if current == AppState.LISTENING.value and not self.mic_toggle_button.isChecked():
            label, bg = ("Writing Pause", "#DCFCE7")
        else:
            label, bg = _STATE_DISPLAY.get(current, (current, "#E5E7EB"))
        self.state_badge.setText(label)
        self.state_badge.setStyleSheet(
            f"background-color: {bg}; border: 1px solid #D1D5DB; border-radius: 4px; font-weight: bold;"
        )

        is_paused = current == AppState.PAUSED.value
        is_active = current in (
            AppState.SPEAKING.value,
            AppState.LISTENING.value,
            AppState.TRANSCRIBING.value,
            AppState.MATCHING.value,
        )
        is_loading = current == AppState.LOADING.value

        self.pause_resume_button.setText("Resume / Start" if is_paused else "Pause")
        self.pause_resume_button.setEnabled(is_active or is_paused)
        self.repeat_button.setEnabled(
            is_active or is_paused or current == AppState.COMPLETED.value
        )
        self.next_button.setEnabled(is_active or is_paused)

        in_session = is_active or is_paused
        self.transcript_input.setEnabled(in_session)
        self.confirm_button.setEnabled(in_session)
        self.confirm_chunk_button.setEnabled(in_session)
        self.retry_button.setEnabled(
            current in (AppState.SPEAKING.value, AppState.PAUSED.value)
        )
        self.session_settings_button.setEnabled(not is_loading)

        if current != AppState.LISTENING.value:
            self.mic_level_bar.setValue(0)

        if current in (AppState.PAUSED.value, AppState.ERROR.value, AppState.READY.value):
            self.reading_view.stop_green_countdown()

        if current == AppState.COMPLETED.value:
            self._hide_muted_popup()
            self.reading_view.stop_green_countdown()
            self.reading_view.highlight_active_span(None, None)
            self.feedback_label.setText("Completed! Press Back to load new text or Repeat.")
        elif reason and current in (AppState.PAUSED.value, AppState.ERROR.value):
            self.feedback_label.setText(reason)

    def _on_chunk_changed(self, chunk: Chunk | None) -> None:
        if chunk is None:
            self.reading_view.highlight_active_span(None, None)
        else:
            self.reading_view.highlight_active_span(chunk.start_char, chunk.end_char)

    def _on_word_spoken(self, start_char: int, end_char: int) -> None:
        self.reading_view.highlight_spoken_word(start_char, end_char)

    def _on_progress_updated(self, snapshot: CursorSnapshot) -> None:
        pct = int(round(snapshot.progress_ratio * 100))
        self.progress_bar.setValue(pct)
        self.progress_label.setText(
            f"{snapshot.confirmed_cursor} / {snapshot.total_words} words ({pct}%)"
        )
        self.reading_view.set_confirmed_char_end(snapshot.confirmed_char_end)

    def _on_transcript_received(self, result: STTResult) -> None:
        if result.error:
            self.feedback_label.setText(result.error)
            return
        self.transcript_input.setText(result.transcript)
        if not result.transcript:
            self.feedback_label.setText(
                "Did not hear clearly. Speak again or click Confirm Chunk."
            )

    def _on_pace_updated(self, pace: PaceUpdate) -> None:
        mode = (
            f"adaptive ({pace.recommended_chunk_size}w)"
            if pace.adaptive_enabled
            else f"fixed ({pace.recommended_chunk_size}w)"
        )
        self.pace_label.setText(f"Pace: {pace.smoothed_wpm:.0f} WPM | {mode}")
        self.personal_speed_label.setText(
            f"Your speed is {pace.smoothed_wpm:.0f} words per min"
        )

    def _on_status_message(self, message: str) -> None:
        self.feedback_label.setText(message)

    def _on_error_occurred(self, message: str) -> None:
        self.feedback_label.setText(f"Error: {message}")
        if self.isVisible():
            QMessageBox.warning(self, "PACE Notice", message)

    def _on_mic_level_changed(self, level: float) -> None:
        if self.mic_toggle_button.isChecked():
            self.mic_level_bar.setValue(max(0, min(100, int(level * 100))))

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure workers and audio devices shut down cleanly on window close."""
        self._hide_muted_popup()
        self._bridge.shutdown()
        super().closeEvent(event)

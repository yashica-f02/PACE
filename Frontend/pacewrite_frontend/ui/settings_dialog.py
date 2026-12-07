"""Settings dialog for voice, speed, chunk sizing, and recognition thresholds."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from config import PaceWriteConfig
from pacewrite_backend.models import VoiceInfo


class SettingsDialog(QDialog):
    """Dialog for configuring voice, pace, matching thresholds, and Whisper model size."""

    def __init__(
        self,
        config: PaceWriteConfig,
        voices: list[VoiceInfo] | None = None,
        on_test_voice: Callable[[str, int], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_config = config.validated()
        self._voices = list(voices or [])
        self._on_test_voice = on_test_voice
        self.setWindowTitle("PACE Settings")
        self.setMinimumWidth(440)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        self.language_label = QLabel("English (en) — English-only mode")
        form.addRow("Recognition Language:", self.language_label)

        # Voice selection & test
        voice_row = QHBoxLayout()
        self.voice_combo = QComboBox()
        english_voices = [
            v
            for v in self._voices
            if not v.languages
            or any(lang.casefold().startswith("en") for lang in v.languages)
        ]
        display_voices = english_voices if english_voices else self._voices
        if not display_voices:
            self.voice_combo.addItem("No system voices found", "")
        else:
            for v in display_voices:
                self.voice_combo.addItem(v.name, v.voice_id)
            if self._base_config.tts_voice_id:
                idx = self.voice_combo.findData(self._base_config.tts_voice_id)
                if idx >= 0:
                    self.voice_combo.setCurrentIndex(idx)

        self.test_voice_btn = QPushButton("Test")
        self.test_voice_btn.setFixedWidth(64)
        self.test_voice_btn.setEnabled(bool(display_voices) and self._on_test_voice is not None)
        self.test_voice_btn.clicked.connect(self._handle_test_voice)
        voice_row.addWidget(self.voice_combo, stretch=1)
        voice_row.addWidget(self.test_voice_btn)
        form.addRow("English Voice:", voice_row)

        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(80, 350)
        self.rate_spin.setSingleStep(10)
        self.rate_spin.setSuffix(" WPM")
        self.rate_spin.setValue(self._base_config.tts_rate_wpm)
        form.addRow("Speaking Speed:", self.rate_spin)

        self.speak_punctuation_checkbox = QCheckBox(
            "Read punctuation & symbols aloud (comma, full stop, etc.)"
        )
        self.speak_punctuation_checkbox.setChecked(self._base_config.speak_punctuation)
        form.addRow("Punctuation & Symbols:", self.speak_punctuation_checkbox)

        self.adaptive_checkbox = QCheckBox("Adapt chunk size to my writing speed")
        self.adaptive_checkbox.setChecked(self._base_config.adaptive_chunking)
        self.adaptive_checkbox.toggled.connect(
            lambda checked: self.fixed_chunk_spin.setEnabled(not checked)
        )
        form.addRow("Chunk Sizing:", self.adaptive_checkbox)

        self.phrase_checkbox = QCheckBox(
            "Split into natural phrases (clauses & prepositions)"
        )
        self.phrase_checkbox.setChecked(self._base_config.phrase_chunking)
        self.phrase_checkbox.setToolTip(
            "Breaks at commas, prepositions ('to', 'in', 'with'), and complete noun phrases "
            "instead of stopping mid-phrase."
        )
        form.addRow("Phrase Flow:", self.phrase_checkbox)

        self.auto_advance_checkbox = QCheckBox(
            "Automatically read next part after green pause finishes"
        )
        self.auto_advance_checkbox.setChecked(self._base_config.auto_advance_after_pause)
        form.addRow("Auto-Continue:", self.auto_advance_checkbox)

        self.writing_wpm_spin = QDoubleSpinBox()
        self.writing_wpm_spin.setRange(12.0, 80.0)
        self.writing_wpm_spin.setSingleStep(5.0)
        self.writing_wpm_spin.setDecimals(0)
        self.writing_wpm_spin.setSuffix(" WPM")
        self.writing_wpm_spin.setValue(self._base_config.initial_wpm)
        form.addRow("Writing Pause Pace:", self.writing_wpm_spin)

        self.fixed_chunk_spin = QSpinBox()
        self.fixed_chunk_spin.setRange(
            self._base_config.min_chunk_size, self._base_config.max_chunk_size
        )
        self.fixed_chunk_spin.setSuffix(" words")
        self.fixed_chunk_spin.setValue(self._base_config.fixed_chunk_size)
        self.fixed_chunk_spin.setEnabled(not self._base_config.adaptive_chunking)
        form.addRow("Fixed Chunk Size:", self.fixed_chunk_spin)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["tiny", "base", "small"])
        idx = self.model_combo.findText(self._base_config.stt_model_size)
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)
        form.addRow("Whisper ONNX Model:", self.model_combo)

        self.match_threshold_spin = QDoubleSpinBox()
        self.match_threshold_spin.setRange(40.0, 100.0)
        self.match_threshold_spin.setSingleStep(1.0)
        self.match_threshold_spin.setDecimals(1)
        self.match_threshold_spin.setValue(self._base_config.match_threshold)
        form.addRow("Match Threshold (%):", self.match_threshold_spin)

        self.ambiguity_margin_spin = QDoubleSpinBox()
        self.ambiguity_margin_spin.setRange(0.0, 30.0)
        self.ambiguity_margin_spin.setSingleStep(1.0)
        self.ambiguity_margin_spin.setDecimals(1)
        self.ambiguity_margin_spin.setValue(self._base_config.ambiguity_margin)
        form.addRow("Ambiguity Margin (%):", self.ambiguity_margin_spin)

        self.lookback_spin = QSpinBox()
        self.lookback_spin.setRange(0, 30)
        self.lookback_spin.setValue(self._base_config.search_lookback_words)
        form.addRow("Search Lookback (words):", self.lookback_spin)

        self.lookahead_spin = QSpinBox()
        self.lookahead_spin.setRange(1, 40)
        self.lookahead_spin.setValue(self._base_config.search_lookahead_words)
        form.addRow("Search Lookahead (words):", self.lookahead_spin)

        self.overlap_combo = QComboBox()
        self.overlap_combo.addItem("Most recent word (1 word)", 1)
        self.overlap_combo.addItem("Full matched phrase", None)
        for count in (0, 2, 3, 4):
            self.overlap_combo.addItem(f"{count} words", count)
        cur_overlap = self._base_config.checkpoint_overlap_words
        ov_idx = self.overlap_combo.findData(cur_overlap)
        if ov_idx >= 0:
            self.overlap_combo.setCurrentIndex(ov_idx)
        form.addRow("Resume From:", self.overlap_combo)

        self.min_chunk_spin = QSpinBox()
        self.min_chunk_spin.setRange(1, 12)
        self.min_chunk_spin.setValue(self._base_config.min_chunk_size)
        self.min_chunk_spin.setToolTip(
            "Keep Minimum < Maximum (e.g. 3 to 10) so PACE can pause at natural phrases."
        )
        form.addRow("Min Phrase Words:", self.min_chunk_spin)

        self.max_chunk_spin = QSpinBox()
        self.max_chunk_spin.setRange(2, 20)
        self.max_chunk_spin.setValue(self._base_config.max_chunk_size)
        self.max_chunk_spin.setToolTip(
            "Keep Maximum larger than Minimum so complete phrases aren't chopped mid-way."
        )
        form.addRow("Max Phrase Words:", self.max_chunk_spin)

        self.target_sec_spin = QDoubleSpinBox()
        self.target_sec_spin.setRange(2.0, 20.0)
        self.target_sec_spin.setSingleStep(0.5)
        self.target_sec_spin.setValue(self._base_config.target_chunk_seconds)
        form.addRow("Target Chunk Duration (s):", self.target_sec_spin)

        self.silence_ms_spin = QSpinBox()
        self.silence_ms_spin.setRange(300, 4000)
        self.silence_ms_spin.setSingleStep(100)
        self.silence_ms_spin.setValue(self._base_config.silence_timeout_ms)
        form.addRow("Mic Silence Timeout (ms):", self.silence_ms_spin)

        self.settle_ms_spin = QSpinBox()
        self.settle_ms_spin.setRange(0, 1000)
        self.settle_ms_spin.setSingleStep(50)
        self.settle_ms_spin.setValue(self._base_config.post_tts_settle_ms)
        form.addRow("Post-TTS Settle Delay (ms):", self.settle_ms_spin)

        root.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _handle_test_voice(self) -> None:
        if self._on_test_voice is not None:
            voice_id = str(self.voice_combo.currentData() or "")
            self._on_test_voice(voice_id, int(self.rate_spin.value()))

    def build_updated_config(self) -> PaceWriteConfig:
        """Return a validated PaceWriteConfig reflecting dialog selections."""
        return replace(
            self._base_config,
            stt_language="en",
            tts_voice_id=str(self.voice_combo.currentData() or self._base_config.tts_voice_id),
            tts_rate_wpm=int(self.rate_spin.value()),
            speak_punctuation=bool(self.speak_punctuation_checkbox.isChecked()),
            adaptive_chunking=bool(self.adaptive_checkbox.isChecked()),
            phrase_chunking=bool(self.phrase_checkbox.isChecked()),
            auto_advance_after_pause=bool(self.auto_advance_checkbox.isChecked()),
            initial_wpm=float(self.writing_wpm_spin.value()),
            fixed_chunk_size=int(self.fixed_chunk_spin.value()),
            stt_model_size=self.model_combo.currentText(),
            match_threshold=float(self.match_threshold_spin.value()),
            ambiguity_margin=float(self.ambiguity_margin_spin.value()),
            search_lookback_words=int(self.lookback_spin.value()),
            search_lookahead_words=int(self.lookahead_spin.value()),
            checkpoint_overlap_words=self.overlap_combo.currentData(),
            min_chunk_size=int(self.min_chunk_spin.value()),
            max_chunk_size=int(self.max_chunk_spin.value()),
            target_chunk_seconds=float(self.target_sec_spin.value()),
            silence_timeout_ms=int(self.silence_ms_spin.value()),
            post_tts_settle_ms=int(self.settle_ms_spin.value()),
        ).validated()

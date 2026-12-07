"""Document input and live word-colored reading view for PaceWrite."""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class TextEditorWidget(QWidget):
    """Text editor / reader supporting Paste, Clear, and layered word-by-word coloring."""

    text_changed = Signal()

    def __init__(self, show_header_buttons: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._show_header_buttons = show_header_buttons
        self._confirmed_char_end: int = 0
        self._chunk_span: tuple[int, int] | None = None
        self._word_span: tuple[int, int] | None = None
        self._green_countdown_span: tuple[int, int] | None = None
        self._countdown_range: tuple[int, int] | None = None
        self._countdown_started_at: float = 0.0
        self._countdown_duration_s: float = 0.0
        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(40)
        self._countdown_timer.timeout.connect(self._on_green_countdown_tick)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.paste_button = QPushButton("Paste")
        self.clear_button = QPushButton("Clear")
        self.paste_button.setFixedWidth(80)
        self.clear_button.setFixedWidth(80)
        self.paste_status_label = QLabel("0 words")
        self.paste_status_label.setStyleSheet("color: #4B5563; font-weight: 500;")

        if self._show_header_buttons:
            header = QHBoxLayout()
            header.addWidget(self.paste_status_label)
            header.addStretch()
            header.addWidget(self.paste_button)
            header.addWidget(self.clear_button)
            layout.addLayout(header)

        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText(
            "Paste or type your paragraph or document here..."
        )
        self.editor.setFont(QFont("Segoe UI", 13))
        self.editor.setStyleSheet("color: #111827; background-color: #FFFFFF;")
        self.editor.setMinimumHeight(210)

        layout.addWidget(self.editor)

        self.paste_button.clicked.connect(self._on_paste_clicked)
        self.clear_button.clicked.connect(self._on_clear_clicked)
        self.editor.textChanged.connect(self._on_editor_text_changed)

    def document_text(self) -> str:
        """Return exact text inside the editor without mutating punctuation or newlines."""
        return self.editor.toPlainText()

    def set_document_text(self, text: str) -> None:
        """Replace editor text cleanly and reset highlights."""
        self.editor.setPlainText(text)
        self.clear_highlights()

    def set_editable(self, editable: bool) -> None:
        """Lock editor text during an active dictation session."""
        self.editor.setReadOnly(not editable)
        self.paste_button.setEnabled(editable)
        self.clear_button.setEnabled(editable)

    def clear_highlights(self) -> None:
        """Clear all spoken and confirmed word coloring."""
        self.stop_green_countdown()
        self._confirmed_char_end = 0
        self._chunk_span = None
        self._word_span = None
        self.editor.setExtraSelections([])

    def start_green_countdown(
        self, start_char: int, end_char: int, duration_s: float
    ) -> None:
        """Recolor the spoken chunk green letter-by-letter over duration_s."""
        self._word_span = None
        if end_char <= start_char or duration_s <= 0:
            self.stop_green_countdown()
            return
        self._countdown_range = (max(0, start_char), end_char)
        self._countdown_started_at = time.monotonic()
        self._countdown_duration_s = float(duration_s)
        self._green_countdown_span = (max(0, start_char), max(0, start_char))
        self._countdown_timer.start()
        self._refresh_selections()

    def stop_green_countdown(self) -> None:
        """Stop letter-by-letter green recoloring."""
        self._countdown_timer.stop()
        self._countdown_range = None
        self._green_countdown_span = None
        self._refresh_selections()

    def _on_green_countdown_tick(self) -> None:
        if self._countdown_range is None or self._countdown_duration_s <= 0:
            self.stop_green_countdown()
            return
        start_c, end_c = self._countdown_range
        elapsed = time.monotonic() - self._countdown_started_at
        fraction = min(1.0, max(0.0, elapsed / self._countdown_duration_s))
        cur_end = start_c + int(round((end_c - start_c) * fraction))
        self._green_countdown_span = (start_c, cur_end)
        self._refresh_selections()
        if fraction >= 1.0:
            self._countdown_timer.stop()

    def set_confirmed_char_end(self, end_char: int) -> None:
        """Color already confirmed words soft green."""
        self._confirmed_char_end = max(0, end_char)
        self._refresh_selections()

    def highlight_active_span(self, start_char: int | None, end_char: int | None) -> None:
        """Highlight the currently active chunk."""
        if start_char is None or end_char is None or end_char <= start_char:
            self._chunk_span = None
            self._word_span = None
        else:
            self._chunk_span = (max(0, start_char), end_char)
            self._word_span = None
        self._refresh_selections()

    def highlight_spoken_word(self, start_char: int, end_char: int) -> None:
        """Highlight the exact word currently being spoken by TTS."""
        if end_char <= start_char:
            return
        self._word_span = (max(0, start_char), end_char)
        self._refresh_selections()

    def _refresh_selections(self) -> None:
        doc_len = len(self.editor.toPlainText())
        selections: list[QTextEdit.ExtraSelection] = []

        # 1. Confirmed written words -> soft green
        if self._confirmed_char_end > 0 and doc_len > 0:
            end_c = min(self._confirmed_char_end, doc_len)
            sel = QTextEdit.ExtraSelection()
            fmt = QTextCharFormat()
            fmt.setBackground(QColor("#DCFCE7"))
            fmt.setForeground(QColor("#166534"))
            sel.format = fmt
            cur = self.editor.textCursor()
            cur.setPosition(0)
            cur.setPosition(end_c, QTextCursor.MoveMode.KeepAnchor)
            sel.cursor = cur
            selections.append(sel)

        # 2. Active spoken chunk -> warm soft yellow
        if self._chunk_span is not None and doc_len > 0:
            s = min(self._chunk_span[0], doc_len)
            e = min(self._chunk_span[1], doc_len)
            if e > s:
                sel = QTextEdit.ExtraSelection()
                fmt = QTextCharFormat()
                fmt.setBackground(QColor("#FEF9C3"))
                fmt.setForeground(QColor("#111827"))
                sel.format = fmt
                cur = self.editor.textCursor()
                cur.setPosition(s)
                cur.setPosition(e, QTextCursor.MoveMode.KeepAnchor)
                sel.cursor = cur
                selections.append(sel)

        # 2.5 Letter-by-letter green countdown -> crisp green over the spoken yellow chunk
        if self._green_countdown_span is not None and doc_len > 0:
            s = min(self._green_countdown_span[0], doc_len)
            e = min(self._green_countdown_span[1], doc_len)
            if e > s:
                sel = QTextEdit.ExtraSelection()
                fmt = QTextCharFormat()
                fmt.setBackground(QColor("#86EFAC"))
                fmt.setForeground(QColor("#14532D"))
                sel.format = fmt
                cur = self.editor.textCursor()
                cur.setPosition(s)
                cur.setPosition(e, QTextCursor.MoveMode.KeepAnchor)
                sel.cursor = cur
                selections.append(sel)

        # 3. Exact currently spoken word -> vivid amber highlight + bold
        focus_cursor: QTextCursor | None = None
        if self._word_span is not None and doc_len > 0:
            s = min(self._word_span[0], doc_len)
            e = min(self._word_span[1], doc_len)
            if e > s:
                sel = QTextEdit.ExtraSelection()
                fmt = QTextCharFormat()
                fmt.setBackground(QColor("#FACC15"))
                fmt.setForeground(QColor("#111827"))
                fmt.setFontWeight(QFont.Weight.Bold)
                sel.format = fmt
                cur = self.editor.textCursor()
                cur.setPosition(s)
                cur.setPosition(e, QTextCursor.MoveMode.KeepAnchor)
                sel.cursor = cur
                selections.append(sel)
                focus_cursor = cur

        self.editor.setExtraSelections(selections)
        if focus_cursor is not None:
            self.editor.setTextCursor(focus_cursor)
            self.editor.ensureCursorVisible()

    def _on_editor_text_changed(self) -> None:
        words = len(self.editor.toPlainText().split())
        if words > 0:
            self.paste_status_label.setText(f"Content ready ({words} words)")
            self.paste_status_label.setStyleSheet("color: #166534; font-weight: bold;")
        else:
            self.paste_status_label.setText("0 words")
            self.paste_status_label.setStyleSheet("color: #4B5563; font-weight: 500;")
        self.text_changed.emit()

    def _on_paste_clicked(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            text = clipboard.text()
            if text and text.strip():
                self.editor.setPlainText(text)
                cursor = self.editor.textCursor()
                cursor.setPosition(0)
                self.editor.setTextCursor(cursor)
                self.editor.ensureCursorVisible()
                self.editor.setFocus()
                words = len(text.split())
                self.paste_status_label.setText(f"Pasted ✓ ({words} words ready)")
                self.paste_status_label.setStyleSheet("color: #15803D; font-weight: bold;")
                return
        self.paste_status_label.setText("Clipboard has no text to paste.")
        self.paste_status_label.setStyleSheet("color: #B45309; font-weight: bold;")

    def _on_clear_clicked(self) -> None:
        self.editor.clear()
        self.clear_highlights()
        self.paste_status_label.setText("0 words")
        self.paste_status_label.setStyleSheet("color: #4B5563; font-weight: 500;")

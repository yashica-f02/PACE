# PACE — Adaptive Voice Dictation

**PACE** is a 100% offline Windows desktop dictation reader built to speak content at your personal handwriting or typing pace. Instead of forcing you to pause and rewind manually, PACE reads a natural chunk, waits with a visual letter-by-letter green countdown, and listens for voice commands or spoken checkpoints to speed up, slow down, or jump back cleanly.

---

## What PACE Does

- **Offline Adaptive Dictation**: Breaks pasted text into natural phrase/sentence chunks and dynamically adjusts pause duration and chunk length to match your actual writing speed (using local **Kokoro-82M INT8** neural female/male voices or built-in Windows SAPI5/OneCore voices).
- **Vocal Interruption & Re-Anchoring**: Speak the last words you wrote at any checkpoint (e.g., `"I am testing"`), and PACE anchors back to your most recent spoken word using windowed RapidFuzz matching—continuing from right where you left off while slowing down slightly to match your pace.
- **Hands-Free Voice Commands**:
  - `"next"` / `"hmm"` / `"done"` — advance immediately and learn a faster pace.
  - `"wait"` / `"pause"` — pause immediately while listening passively.
  - `"resume"` / `"start"` / `"start again"` — continue from pause without touching the keyboard.
  - `"repeat"` / `"slower"` / `"faster"` — adjust playback on the fly.
- **Punctuation & Symbol Toggle**: Optionally speak punctuation and symbols aloud (`comma`, `full stop`, `question mark`, `exclamation mark`, `slash`, etc.) while keeping live word highlighting aligned to the original text.
- **Live Personal WPM Tracking**: Highlights each spoken word in yellow, animates the writing pause in green letter-by-letter, and displays **`Your speed is _ words per min`** live at the bottom of the reading view.

---

## Quick Setup

### 1. Clone and install dependencies (Python 3.12+)

```powershell
git clone https://github.com/yashica-f02/PACE.git
cd PaceWrite
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Offline Speech Recognition & Kokoro-82M Models

- **Speech Recognition (`onnx-whisper` base INT8)**: Automatically downloaded and cached on first launch to `%LOCALAPPDATA%\PaceWrite\models\whisper-base-int8`.
- **Kokoro-82M Neural Voices (optional, recommended)**: Download `kokoro-v1.0.int8.onnx` and `voices-v1.0.bin` from [`thewh1teagle/kokoro-onnx` (`model-files-v1.0` release)](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) and place them in:
  ```text
  %LOCALAPPDATA%\PaceWrite\models\kokoro-v1.0-int8\
  ├── kokoro-v1.0.int8.onnx
  └── voices-v1.0.bin
  ```
  If Kokoro files are not present, PACE automatically falls back to your local Windows SAPI5/OneCore voices.

### 3. Run PACE

```powershell
python Frontend/main.py
```

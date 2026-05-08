# Audio Transcriber

Local, free audio transcription with speaker labels and timestamps. Runs entirely on your machine using Apple Silicon (M-series) for fast processing.

**Features:**
- Transcribes MP3, AAC, M4A, WAV files
- Speaker identification (SPEAKER_00, SPEAKER_01, …)
- Timestamps on every segment
- Export as `.txt`, `.srt` (subtitles), `.json`
- 1–2 hour audio processed in ~10–15 minutes on M4 Pro

---

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.11+
- Homebrew (for ffmpeg)

---

## Setup (one time)

**1. Install ffmpeg**
```bash
brew install ffmpeg
```

**2. Create the virtual environment and install dependencies**
```bash
cd ~/audio-transcriber
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**3. Set up your HuggingFace token**

The token is free and needed only for speaker identification. Transcription works without it.

- Create a free account at https://huggingface.co/join
- Accept the model terms at these three pages (click "Agree and access repository"):
  - https://huggingface.co/pyannote/speaker-diarization-3.1
  - https://huggingface.co/pyannote/segmentation-3.0
  - https://huggingface.co/pyannote/speaker-diarization-community-1
- Get your token at https://huggingface.co/settings/tokens → New token → Read access

**4. Save your token to `.env`**
```bash
cp .env.example .env
```
Open `.env` and replace `hf_your_token_here` with your actual token:
```
HF_TOKEN=hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ
```
The app loads this automatically — you won't need to paste it in the UI.

---

## Running the app

```bash
cd ~/audio-transcriber
source venv/bin/activate
python app.py
```

Open **http://localhost:7860** in your browser.

> The first run downloads the Whisper model (~3 GB for large-v3). This is cached locally and never downloaded again.

---

## Model selection guide

| Model | Download size | Speed on M4 Pro (2 hr audio) | Use when |
|---|---|---|---|
| `large-v3` | 3 GB | ~10–14 min | Best accuracy (default) |
| `medium` | 1.5 GB | ~6–8 min | Good balance |
| `small` | 500 MB | ~3–5 min | Quick, decent quality |
| `base` | 150 MB | ~2–3 min | Fast draft / testing |
| `tiny` | 75 MB | ~1–2 min | Very fast, lower accuracy |

---

## Output formats

| Format | Contents |
|---|---|
| `.txt` | Human-readable with `[HH:MM:SS → HH:MM:SS] SPEAKER_XX:` headers |
| `.srt` | Subtitle file — import into video editors or players |
| `.json` | Structured data with start, end, speaker, text per segment |

---

## File structure

```
audio-transcriber/
├── app.py           # Gradio UI
├── transcribe.py    # Core pipeline (Whisper + pyannote)
├── requirements.txt
├── setup.sh         # One-command installer
├── .env             # Your token (not committed to git)
└── .env.example     # Token template
```

---

## Troubleshooting

**`ImportError: cannot import name 'HfFolder'`**
Your Python version is too old. Recreate the venv with Python 3.11:
```bash
rm -rf venv && python3.11 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
```

**Diarization fails with 401 Unauthorized**
Your token is invalid or you haven't accepted the model terms. Visit all three pyannote model pages and click "Agree and access repository".

**Diarization fails with 403 Cannot access gated repo (speaker-diarization-community-1)**
You're missing access to a dependency model. Visit https://huggingface.co/pyannote/speaker-diarization-community-1 and click "Agree and access repository", then re-run.

**First run is slow**
Expected — the model is being downloaded. Subsequent runs use the local cache and start immediately.

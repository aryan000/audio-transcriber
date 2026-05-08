# Changelog

## v1.0.0 — 2026-05-08

Initial release of Audio Transcriber — a fully local, free transcription app for Apple Silicon Macs.

### Core pipeline (`transcribe.py`)

- **Audio conversion** — `prepare_audio()` converts MP3 / AAC / M4A to 16 kHz mono WAV via pydub + ffmpeg; WAV files pass through unchanged
- **Whisper transcription** — `run_whisper()` uses `mlx-whisper` (Apple Silicon MLX framework) with word-level timestamps; supports `tiny`, `base`, `small`, `medium`, `large-v3` models
- **Speaker diarization** — `run_diarization()` uses `pyannote/speaker-diarization-3.1` on Metal GPU (MPS); handles both the `token=` and legacy `use_auth_token=` pyannote API variants via try/except
- **Segment merging** — `merge_segments()` joins consecutive same-speaker segments with gaps under 1 s
- **Output formatters** — plain `.txt` (timestamped speaker blocks), `.srt` subtitles, `.json` structured data
- **Terminal progress hook** — `_DiarizationHook` renders a clean per-step ASCII bar for pyannote's internal pipeline steps

### Web UI (`app.py`)

- **Gradio 6 UI** — two-column layout (inputs left, progress + transcript right); custom CSS with indigo/purple gradient theme
- **Model selector** — dropdown for all five Whisper model sizes with size and speed guidance
- **HuggingFace token** — password field pre-filled from `.env` (`HF_TOKEN`); green badge shown when loaded automatically
- **File info card** — shows filename, format, size, and duration on upload

#### Polling architecture

- Background thread runs the full pipeline and writes status to `~/.audio_transcriber/jobs/{uuid}.json`
- `gr.Timer(value=3)` polls the job file every 3 seconds — UI stays live even if the browser tab sleeps or disconnects
- `demo.load` restores in-progress jobs on page refresh

#### UUID-based job tracking

- Every "Transcribe" click generates a UUID4 and creates a dedicated job JSON file
- URL bar updates to `/?job=<uuid>` immediately via `history.replaceState` (JS side-effect on a hidden `url_sync` component)
- Opening `/?job=<uuid>` directly restores that job — JS pre-processor on `demo.load` reads the URL param first, falls back to `gr.BrowserState` (localStorage)
- **New** button resets the UI and clears the URL to `/` without deleting old job files

#### Recent Transcripts panel

- Collapsible accordion in the left panel lists all past jobs sorted newest-first
- Each entry shows: status icon (✓ / ✗ / …), filename, model, audio duration, speaker count, and start time
- **Open** loads any past job's transcript and progress into the main view and updates the URL
- **↻ Refresh** re-reads the jobs directory to pick up jobs completed in other tabs

#### Progress display

- Five-step checklist rendered as HTML with strongly differentiated state colours: pending (grey) → active (indigo with animated progress bar) → done (green) → skipped (muted) → error (red)
- Active transcription step shows elapsed time, estimated time remaining, and projected finish time
- Terminal prints a rich ASCII progress bar with `\r` line-reuse; mlx-whisper's raw tqdm output is suppressed via a `_Silence` stderr redirect

### Setup & docs

- `requirements.txt` — pinned minimum versions for mlx-whisper, pyannote, torch, gradio, pydub, python-dotenv
- `setup.sh` — one-command installer (venv creation + pip install + ffmpeg check)
- `.env.example` — token template; actual `.env` is gitignored
- `.gitignore` — excludes venv, `.env`, audio files, transcript outputs, macOS/editor noise
- `README.md` — full setup guide including all three required HuggingFace model pages, model selection table, output format reference, and troubleshooting section

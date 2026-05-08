import json
import os
import queue
import sys
import threading
import time
import traceback
import uuid as _uuid_mod
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from transcribe import (
    prepare_audio, run_whisper, run_diarization,
    merge_segments, format_as_text, format_as_srt, format_as_json,
    get_audio_duration,
)

load_dotenv()
ENV_TOKEN = os.getenv("HF_TOKEN", "")

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_SIZES = {
    "tiny": "75 MB", "base": "150 MB", "small": "500 MB",
    "medium": "1.5 GB", "large-v3": "3 GB",
}

SPEED_FACTORS = {
    "tiny": 60.0, "base": 30.0, "small": 18.0,
    "medium": 12.0, "large-v3": 7.0,
}

STEP_LABELS = [
    "Convert audio to WAV",
    "Load Whisper model",
    "Transcribe audio",
    "Identify speakers",
    "Save output files",
]

JOBS_DIR = Path.home() / ".audio_transcriber" / "jobs"


# ── Terminal logging ──────────────────────────────────────────────────────────

def _ts() -> str:
    return time.strftime("%H:%M:%S")

def _bar(pct: int, width: int = 20) -> str:
    filled = max(0, min(width, int(width * pct / 100)))
    return "█" * filled + "░" * (width - filled)

def _dur(seconds: float) -> str:
    h, m, s = int(seconds // 3600), int((seconds % 3600) // 60), int(seconds % 60)
    return f"{h}h {m}m" if h else f"{m}m {s}s"

def _log(msg: str):
    print(f"[{_ts()}] {msg}", flush=True)

def _log_step(n: int, label: str):
    print(f"\n[{_ts()}] ▶ {n}/{len(STEP_LABELS)}  {label}", flush=True)

def _log_info(msg: str):
    print(f"           {msg}", flush=True)

def _log_ok(msg: str = "Done"):
    print(f"[{_ts()}]   ✓ {msg}", flush=True)

def _log_err(msg: str):
    print(f"[{_ts()}]   ✗ {msg}", flush=True, file=sys.stderr)

def _log_progress(pct: int, elapsed: float, remaining: float = None):
    r = f"  ~{_dur(remaining)} left" if remaining and remaining > 10 else ""
    print(
        f"\r           [{_bar(pct)}] {pct:3d}%  {_dur(elapsed)} elapsed{r:<25}",
        end="", flush=True,
    )

def _log_progress_done(elapsed: float):
    print(
        f"\r           [{_bar(100)}] 100%  {_dur(elapsed)} ✓{' ' * 30}",
        flush=True,
    )


# ── Job file management ───────────────────────────────────────────────────────

def _job_path(job_uuid: str) -> Path:
    return JOBS_DIR / f"{job_uuid}.json"

def _write_job(job_uuid: str, **kwargs):
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jpath = _job_path(job_uuid)
    try:
        current = json.loads(jpath.read_text()) if jpath.exists() else {}
    except Exception:
        current = {}
    current.update(kwargs)
    current["updated_at"] = time.time()
    jpath.write_text(json.dumps(current, indent=2))

def _read_job(job_uuid: str) -> dict | None:
    if not job_uuid:
        return None
    jpath = _job_path(job_uuid)
    if not jpath.exists():
        return None
    try:
        return json.loads(jpath.read_text())
    except Exception:
        return None

def _list_jobs() -> list[dict]:
    if not JOBS_DIR.exists():
        return []
    jobs = []
    for f in JOBS_DIR.glob("*.json"):
        try:
            j = json.loads(f.read_text())
            jobs.append(j)
        except Exception:
            pass
    return sorted(jobs, key=lambda j: j.get("started_at", 0), reverse=True)


# ── Cache detection ───────────────────────────────────────────────────────────

def _hf_cache() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"

def _whisper_cached(model_size: str) -> bool:
    return (_hf_cache() / f"models--mlx-community--whisper-{model_size}-mlx").exists()

def _pyannote_cached() -> bool:
    return (_hf_cache() / "models--pyannote--speaker-diarization-3.1").exists()

def whisper_cache_status(model_size: str) -> str:
    return "Cached ✓" if _whisper_cached(model_size) \
        else f"Will download {MODEL_SIZES.get(model_size, '~2 GB')} — first run only"

def pyannote_cache_status() -> str:
    return "Cached ✓" if _pyannote_cached() \
        else "Will download ~300 MB — first run only"


# ── Progress HTML renderer ────────────────────────────────────────────────────

# State styles: (icon, left-border, background, text-color, font-weight, icon-bg, icon-color)
_STYLES = {
    "done":    ("✓", "#059669", "#d1fae5", "#065f46", "600", "#059669", "#ffffff"),
    "active":  ("›", "#6366f1", "#e0e7ff", "#3730a3", "700", "#6366f1", "#ffffff"),
    "error":   ("✗", "#dc2626", "#fee2e2", "#991b1b", "600", "#dc2626", "#ffffff"),
    "skipped": ("–", "#d1d5db", "#f9fafb", "#9ca3af", "400", "#e5e7eb", "#9ca3af"),
    "pending": ("·", "#e5e7eb", "#f9fafb", "#c4c4c4", "400", "#f3f4f6", "#d1d5db"),
}

def progress_html(active: int, info: str = "", error: str = "",
                  skipped: set = None, bar_pct: int = None) -> str:
    skipped = skipped or set()
    all_done = active >= len(STEP_LABELS) and not error

    rows = []
    for i, label in enumerate(STEP_LABELS):
        if i in skipped:
            key = "skipped"
        elif error and i == active:
            key = "error"
        elif i < active or all_done:
            key = "done"
        elif i == active:
            key = "active"
        else:
            key = "pending"

        icon, border, bg, color, fw, icon_bg, icon_color = _STYLES[key]

        info_html = ""
        if key == "active" and info:
            info_html = (
                f'<div style="margin-top:3px;font-size:0.78rem;font-weight:400;'
                f'color:#6366f1;padding-left:2px">{info}</div>'
            )

        row = (
            f'<div style="display:flex;align-items:flex-start;gap:12px;'
            f'padding:11px 16px;margin:6px 0;border-radius:12px;'
            f'border-left:5px solid {border};background:{bg}">'
            f'<span style="display:inline-flex;align-items:center;justify-content:center;'
            f'min-width:24px;height:24px;border-radius:50%;background:{icon_bg};'
            f'color:{icon_color};font-size:0.85rem;font-weight:700;margin-top:1px">'
            f'{icon}</span>'
            f'<div style="flex:1">'
            f'<span style="font-weight:{fw};color:{color};font-size:0.9rem">{label}</span>'
            f'{info_html}'
            f'</div>'
            f'</div>'
        )

        if key == "active" and bar_pct is not None:
            pct = max(2, min(99, bar_pct))
            row += (
                f'<div style="margin:-4px 0 8px 0;padding:0 16px 10px 52px">'
                f'<div style="background:#c7d2fe;border-radius:6px;height:8px;overflow:hidden">'
                f'<div style="background:linear-gradient(90deg,#6366f1,#a855f7);'
                f'height:100%;width:{pct}%;border-radius:6px;transition:width 1.5s ease">'
                f'</div></div>'
                f'<div style="font-size:0.78rem;color:#6366f1;margin-top:4px;font-weight:600">'
                f'{pct}% complete</div></div>'
            )
        rows.append(row)

    footer = ""
    if error:
        footer = (
            f'<div style="margin-top:12px;padding:12px 16px;background:#fee2e2;'
            f'border-radius:12px;border:1px solid #fca5a5;color:#b91c1c;font-size:0.85rem">'
            f'<strong>Error:</strong> {error}</div>'
        )
    elif all_done:
        footer = (
            '<div style="margin-top:12px;padding:14px 16px;'
            'background:linear-gradient(135deg,#d1fae5,#a7f3d0);'
            'border-radius:12px;border:1px solid #6ee7b7;color:#065f46;'
            'font-size:0.95rem;font-weight:700;text-align:center;'
            'letter-spacing:0.2px">✓ Transcription complete</div>'
        )

    return (
        '<div style="font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\','
        'Roboto,sans-serif;padding:4px 0">' + "".join(rows) + footer + "</div>"
    )


# ── Background job ────────────────────────────────────────────────────────────

class _Silence:
    """Swallows all writes — used to suppress mlx_whisper's raw tqdm output."""
    def write(self, *a): pass
    def flush(self): pass


def _background_job(job_uuid: str, audio_path: str, model_size: str, token: str):
    tmp_wav  = None
    job_start = time.time()
    stem     = Path(audio_path).name

    try:
        try:
            size_mb = os.path.getsize(audio_path) / 1024 / 1024
            size_str = f"{size_mb:.1f} MB"
        except Exception:
            size_str = ""

        print(f"\n{'━'*52}", flush=True)
        print(f"  Audio Transcriber", flush=True)
        print(f"  {stem}  ·  {size_str}  ·  {model_size}", flush=True)
        print(f"  Job: {job_uuid[:8]}...", flush=True)
        print(f"{'━'*52}\n", flush=True)

        # ── Step 1: Convert ───────────────────────────────────────────────
        _write_job(job_uuid, status="running", step=0, skipped=[],
                   audio_filename=stem, audio_path=audio_path, model=model_size)
        _log_step(1, "Convert audio to WAV")
        t = time.time()
        wav_path, created = prepare_audio(audio_path)
        if created:
            tmp_wav = wav_path
        _log_ok(f"Done ({time.time() - t:.1f}s)")

        audio_dur = get_audio_duration(wav_path)
        dur_str   = _dur(audio_dur) if audio_dur else ""
        _write_job(job_uuid, audio_duration=audio_dur)

        # ── Step 2: Load model ────────────────────────────────────────────
        cache_msg = whisper_cache_status(model_size)
        _write_job(job_uuid, step=1, whisper_info=cache_msg)
        _log_step(2, f"Load Whisper {model_size}")
        _log_info(cache_msg)

        # ── Step 3: Transcribe ────────────────────────────────────────────
        est_secs  = (audio_dur / SPEED_FACTORS[model_size]) if audio_dur else 0
        t_start   = time.time()
        finish_at = t_start + est_secs
        est_str   = _dur(est_secs) if est_secs else "unknown"
        fin_str   = time.strftime("%I:%M %p", time.localtime(finish_at)) if est_secs else ""

        _write_job(job_uuid, step=2, est_secs=est_secs, t_start=t_start)
        _log_step(3, "Transcribe audio")
        if dur_str:
            _log_info(f"Audio: {dur_str}  ·  Est: ~{est_str}  ·  Done ~{fin_str}")
        print(flush=True)

        whisper_q: queue.Queue = queue.Queue()

        def _run_whisper():
            try:
                whisper_q.put(("ok", run_whisper(wav_path, model_size)))
            except Exception as exc:
                whisper_q.put(("err", str(exc)))

        _orig_stderr = sys.stderr
        sys.stderr   = _Silence()

        wt = threading.Thread(target=_run_whisper, daemon=True)
        wt.start()

        while wt.is_alive():
            elapsed   = time.time() - t_start
            pct       = min(95, int(elapsed / est_secs * 100)) if est_secs else 0
            remaining = max(0.0, est_secs - elapsed)
            _log_progress(pct, elapsed, remaining)
            _write_job(job_uuid, pct=pct, elapsed=elapsed)
            time.sleep(10)

        sys.stderr = _orig_stderr

        msg = whisper_q.get()
        if msg[0] == "err":
            raise RuntimeError(msg[1])
        segments = msg[1]

        elapsed = time.time() - t_start
        _log_progress_done(elapsed)
        _log_ok(f"Transcription complete ({_dur(elapsed)})")

        partial = format_as_text(segments)
        _write_job(job_uuid, partial_text=partial)

        # ── Step 4: Diarize ───────────────────────────────────────────────
        skipped: list = []
        if token:
            pyannote_msg = pyannote_cache_status()
            _write_job(job_uuid, step=3, pyannote_info=pyannote_msg)
            _log_step(4, "Identify speakers")
            _log_info(pyannote_msg)
            segments = run_diarization(wav_path, segments, token)
            n_speakers = len({s.get("speaker") for s in segments if s.get("speaker")})
            _log_ok(f"Found {n_speakers} speaker{'s' if n_speakers != 1 else ''}")
        else:
            skipped = [3]
            _write_job(job_uuid, step=3, skipped=skipped)
            _log_step(4, "Identify speakers")
            _log_info("Skipped — no HuggingFace token provided")

        # ── Step 5: Save ──────────────────────────────────────────────────
        _write_job(job_uuid, step=4, skipped=skipped)
        _log_step(5, "Save output files")

        merged    = merge_segments(segments)
        txt       = format_as_text(merged)
        srt       = format_as_srt(merged)
        jsn       = format_as_json(merged)

        file_stem  = Path(audio_path).stem
        txt_path   = f"/tmp/{file_stem}_transcript.txt"
        srt_path   = f"/tmp/{file_stem}_transcript.srt"
        json_path  = f"/tmp/{file_stem}_transcript.json"

        with open(txt_path,  "w", encoding="utf-8") as f: f.write(txt)
        with open(srt_path,  "w", encoding="utf-8") as f: f.write(srt)
        with open(json_path, "w", encoding="utf-8") as f: f.write(jsn)

        total_time = time.time() - job_start
        speakers   = {s.get("speaker") for s in merged if s.get("speaker")}
        n_spk      = len(speakers)

        print(f"\n{'━'*52}", flush=True)
        print(f"  ✓ Complete!  Total: {_dur(total_time)}", flush=True)
        if token:
            print(f"  {n_spk} speaker{'s' if n_spk != 1 else ''} identified", flush=True)
        print(f"  {txt_path}", flush=True)
        print(f"{'━'*52}\n", flush=True)

        _write_job(
            job_uuid,
            status="done", step=len(STEP_LABELS), skipped=skipped,
            txt_path=txt_path, srt_path=srt_path, json_path=json_path,
            txt_content=txt,
            completed_at=time.time(),
            speakers_found=n_spk,
        )

    except Exception as e:
        if isinstance(sys.stderr, _Silence):
            sys.stderr = sys.__stderr__
        _log_err(str(e))
        traceback.print_exc()
        _write_job(job_uuid, status="error", error=str(e))

    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            os.unlink(tmp_wav)


# ── UI state builder (shared by poll / on_load / start_job) ──────────────────

def _ui_state(job: dict | None, reconnected: bool = False) -> tuple:
    """Convert job dict → (html, transcript, txt, srt, json)."""
    if not job:
        return progress_html(-1), "", None, None, None

    status  = job.get("status", "running")
    step    = job.get("step", 0)
    skipped = set(job.get("skipped") or [])

    if status == "done":
        return (
            progress_html(len(STEP_LABELS), skipped=skipped),
            job.get("txt_content", ""),
            job.get("txt_path"),
            job.get("srt_path"),
            job.get("json_path"),
        )

    if status == "error":
        return progress_html(step, error=job.get("error", "Unknown error")), "", None, None, None

    info, bar_pct = "", None

    if step == 2:
        t_start  = job.get("t_start", time.time())
        est_secs = job.get("est_secs", 0)
        elapsed  = time.time() - t_start

        if est_secs:
            bar_pct   = min(95, int(elapsed / est_secs * 100))
            remaining = max(0.0, est_secs - elapsed)
            e_str     = _dur(elapsed)
            r_str     = f" · ~{_dur(remaining)} left" if remaining > 10 else ""
            fin_str   = time.strftime("done ~%I:%M %p",
                                      time.localtime(time.time() + remaining))
            info      = f"{e_str} elapsed{r_str} · {fin_str}"
        else:
            info = f"{_dur(time.time() - t_start)} elapsed"

        if reconnected:
            info = f"Reconnected · {info}"

    elif step == 1:
        info = job.get("whisper_info", "")
    elif step == 3:
        info = job.get("pyannote_info", "")

    return (
        progress_html(step, info=info, bar_pct=bar_pct, skipped=skipped),
        job.get("partial_text", ""),
        None, None, None,
    )


# ── Recent transcripts helpers ────────────────────────────────────────────────

def _recent_choices() -> list[tuple[str, str]]:
    jobs = _list_jobs()
    choices = []
    for j in jobs:
        fname   = j.get("audio_filename", "Unknown")
        model   = j.get("model", "")
        status  = j.get("status", "running")
        ts      = j.get("started_at")
        ts_str  = time.strftime("%b %d %I:%M %p", time.localtime(ts)) if ts else ""
        icon    = "✓" if status == "done" else "✗" if status == "error" else "…"
        dur     = j.get("audio_duration")
        dur_str = f" · {_dur(dur)}" if dur else ""
        spk     = j.get("speakers_found")
        spk_str = f" · {spk} spk" if spk else ""
        label   = f"{icon} {fname}  [{model}{dur_str}{spk_str}]  {ts_str}"
        uid     = j.get("uuid", "")
        if uid:
            choices.append((label, uid))
    return choices


# ── Event handlers ────────────────────────────────────────────────────────────

def start_job(audio_path, model_size, hf_token):
    token = (hf_token or ENV_TOKEN or "").strip()
    if audio_path is None:
        return (progress_html(-1, error="Please upload an audio file first."),
                "", None, None, None, gr.update(), gr.update())

    job_uuid = str(_uuid_mod.uuid4())
    _write_job(
        job_uuid,
        uuid=job_uuid,
        status="running", step=0, skipped=[],
        started_at=time.time(),
        audio_filename=Path(audio_path).name,
        audio_path=audio_path,
        model=model_size,
    )
    threading.Thread(
        target=_background_job,
        args=(job_uuid, audio_path, model_size, token),
        daemon=True,
    ).start()
    return progress_html(0), "", None, None, None, job_uuid, job_uuid


def poll(current_uuid: str):
    return _ui_state(_read_job(current_uuid))


def on_load(current_uuid: str):
    job = _read_job(current_uuid)
    reconnected = bool(job and job.get("status") == "running")
    if reconnected:
        _log(f"Browser reconnected — job still running (step {job.get('step', 0) + 1}/5)")
    return _ui_state(job, reconnected=reconnected) + (current_uuid, current_uuid)


def start_new():
    return progress_html(-1), "", None, None, None, "", ""


def load_recent(selected_uuid: str):
    if not selected_uuid:
        return progress_html(-1), "", None, None, None, "", ""
    return _ui_state(_read_job(selected_uuid)) + (selected_uuid, selected_uuid)


def refresh_recents():
    return gr.update(choices=_recent_choices(), value=None)


def show_file_info(audio_path):
    if not audio_path:
        return ""
    try:
        size_mb = os.path.getsize(audio_path) / 1024 / 1024
        ext     = Path(audio_path).suffix.upper().lstrip(".")
        from pydub import AudioSegment
        audio   = AudioSegment.from_file(audio_path)
        dur_s   = len(audio) / 1000
        dur_str = _dur(dur_s)
        return (
            f'<div style="padding:10px 14px;background:#f0f9ff;border-radius:10px;'
            f'border:1px solid #bae6fd;font-size:0.85rem;color:#0369a1;margin-top:4px">'
            f'<strong>{Path(audio_path).name}</strong><br>'
            f'{ext} · {size_mb:.1f} MB · {dur_str}'
            f'</div>'
        )
    except Exception:
        return ""


# ── CSS ───────────────────────────────────────────────────────────────────────

CSS = """
body, .gradio-container { background: #f8f7ff !important; }
footer { display: none !important; }

#app-header {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%);
    border-radius: 16px; padding: 28px 32px; margin-bottom: 20px;
    color: white; text-align: center;
    box-shadow: 0 8px 32px rgba(99,102,241,0.3);
}
#app-header h1 { margin:0; font-size:2rem; font-weight:700; letter-spacing:-0.5px; }
#app-header p  { margin:6px 0 0; opacity:0.85; font-size:0.95rem; }

#input-panel {
    background: white; border-radius: 16px; padding: 20px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06); border: 1px solid #ede9fe;
}
#output-panel {
    background: white; border-radius: 16px; padding: 20px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06); border: 1px solid #ede9fe;
}
#run-btn button {
    background: linear-gradient(135deg,#6366f1,#8b5cf6) !important;
    border: none !important; border-radius: 12px !important;
    font-size: 1rem !important; font-weight: 600 !important;
    height: 52px !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.4) !important;
}
#recents-panel { margin-top: 12px; }
"""


# ── Gradio layout ─────────────────────────────────────────────────────────────

HELP_MD = """
**One-time setup:**
1. Sign up at [huggingface.co](https://huggingface.co)
2. Accept terms: [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) · [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3. Get token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
4. Save as `HF_TOKEN=hf_...` in `.env` — loaded automatically.

**No token?** Transcription still works — speaker labels are skipped.
"""

token_hint = (
    '<div style="font-size:0.78rem;color:#059669;background:#ecfdf5;'
    'border:1px solid #6ee7b7;border-radius:6px;padding:4px 10px;'
    'margin-top:-8px;display:inline-block">✓ Token loaded from .env</div>'
    if ENV_TOKEN else ""
)

with gr.Blocks(title="Audio Transcriber") as demo:

    # Persists the active job UUID across browser refreshes via localStorage
    uuid_state = gr.BrowserState("")
    # Hidden textbox — receives UUID on any change, triggers JS to update URL bar
    url_sync = gr.Textbox(visible=False, value="")

    gr.HTML(
        '<div id="app-header">'
        '<h1>Audio Transcriber</h1>'
        '<p>Local · Free · Apple Silicon · Speaker labels · Timestamps</p>'
        '</div>'
    )

    with gr.Row(equal_height=False):

        # ── Left: inputs ──────────────────────────────────────────────────
        with gr.Column(scale=1, min_width=320, elem_id="input-panel"):
            audio_input = gr.File(
                label="Audio File",
                file_types=[".mp3", ".aac", ".m4a", ".wav"],
            )
            file_info_html = gr.HTML("")

            model_input = gr.Dropdown(
                choices=list(MODEL_SIZES.keys()),
                value="large-v3",
                label="Whisper Model",
                info="large-v3 = best accuracy · base = fastest",
            )
            token_input = gr.Textbox(
                label="HuggingFace Token",
                value=ENV_TOKEN,
                placeholder="hf_xxxxxxxxxxxxxxxxxxxx",
                type="password",
                info="For speaker labels. Save in .env to skip this field.",
            )
            if token_hint:
                gr.HTML(token_hint)

            with gr.Row():
                run_btn = gr.Button("Transcribe", variant="primary",
                                    size="lg", elem_id="run-btn", scale=3)
                new_btn = gr.Button("New", variant="secondary", size="lg", scale=1)

            gr.Markdown(HELP_MD)

            # ── Recent Transcripts ────────────────────────────────────────
            with gr.Accordion("Recent Transcripts", open=False, elem_id="recents-panel"):
                recents_dropdown = gr.Dropdown(
                    choices=_recent_choices(),
                    label="",
                    value=None,
                    interactive=True,
                )
                with gr.Row():
                    load_btn    = gr.Button("Open", size="sm", variant="primary", scale=2)
                    refresh_btn = gr.Button("↻ Refresh", size="sm", variant="secondary", scale=1)

        # ── Right: outputs ────────────────────────────────────────────────
        with gr.Column(scale=2, elem_id="output-panel"):
            status_html    = gr.HTML(progress_html(-1))
            transcript_box = gr.Textbox(
                label="Transcript",
                lines=22, max_lines=80,
                interactive=False,
                placeholder="Your transcript will appear here...",
                elem_id="transcript-box",
            )
            with gr.Row():
                copy_btn  = gr.Button("Copy to clipboard", size="sm", variant="secondary")
                dl_txt    = gr.File(label="Download .txt")
                dl_srt    = gr.File(label="Download .srt")
                dl_json   = gr.File(label="Download .json")

    timer = gr.Timer(value=3)

    # ── Wire events ───────────────────────────────────────────────────────
    _out     = [status_html, transcript_box, dl_txt, dl_srt, dl_json]
    _out_uid = _out + [uuid_state, url_sync]

    run_btn.click(
        fn=start_job,
        inputs=[audio_input, model_input, token_input],
        outputs=_out_uid,
    )
    new_btn.click(fn=start_new, outputs=_out_uid)
    timer.tick(fn=poll, inputs=[uuid_state], outputs=_out)

    # On load: JS reads ?job= from URL (falls back to BrowserState), Python restores job
    demo.load(
        fn=on_load,
        inputs=[uuid_state],
        js="(uuid) => { const p = new URLSearchParams(window.location.search); return [p.get('job') || uuid || '']; }",
        outputs=_out_uid,
    )

    # Whenever url_sync receives a UUID, update the browser address bar
    url_sync.change(
        fn=None,
        inputs=[url_sync],
        js="(uuid) => { history.replaceState(null, '', uuid ? '/?job=' + uuid : '/'); }",
    )

    load_btn.click(fn=load_recent, inputs=[recents_dropdown], outputs=_out_uid)
    refresh_btn.click(fn=refresh_recents, outputs=[recents_dropdown])

    audio_input.upload(fn=show_file_info, inputs=[audio_input], outputs=[file_info_html])

    copy_btn.click(
        fn=lambda: None,
        js=(
            "() => {"
            "  const el = document.querySelector('#transcript-box textarea');"
            "  if (el && el.value) navigator.clipboard.writeText(el.value);"
            "}"
        ),
    )

if __name__ == "__main__":
    demo.launch(css=CSS)

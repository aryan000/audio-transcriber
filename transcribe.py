import os
import json
import wave
import tempfile
from pathlib import Path


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_audio_duration(wav_path: str) -> float:
    try:
        with wave.open(wav_path, "r") as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return 0.0


def _fmt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _fmt_srt_ts(seconds: float) -> str:
    ms = int((seconds % 1) * 1000)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ── Pyannote progress hook ────────────────────────────────────────────────────

class _DiarizationHook:
    """Prints a clean per-step progress bar for pyannote in the terminal."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def __call__(self, step_name: str, completed: int = None,
                 total: int = None, **kwargs):
        if total and completed is not None and total > 0:
            pct = int(completed / total * 100)
            filled = int(16 * pct / 100)
            bar = "█" * filled + "░" * (16 - filled)
            print(
                f"\r           {step_name:<22} [{bar}] {pct:3d}%",
                end="", flush=True,
            )
            if completed >= total:
                print()  # newline once step finishes
        else:
            print(f"\n           {step_name} ...", flush=True)


# ── Pipeline steps ────────────────────────────────────────────────────────────

def prepare_audio(input_path: str) -> tuple[str, bool]:
    """Convert MP3/AAC/M4A to 16 kHz mono WAV. Returns (path, created_temp)."""
    from pydub import AudioSegment

    if Path(input_path).suffix.lower() == ".wav":
        return input_path, False

    audio = AudioSegment.from_file(input_path)
    audio = audio.set_frame_rate(16000).set_channels(1)

    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    audio.export(wav_path, format="wav")
    return wav_path, True


def run_whisper(wav_path: str, model_size: str) -> list[dict]:
    """Transcribe with mlx-whisper (Apple Silicon native). Returns segments."""
    import mlx_whisper

    repo = f"mlx-community/whisper-{model_size}-mlx"
    result = mlx_whisper.transcribe(
        wav_path,
        path_or_hf_repo=repo,
        word_timestamps=True,
        verbose=False,
    )
    return result.get("segments", [])


def run_diarization(wav_path: str, segments: list[dict], hf_token: str) -> list[dict]:
    """Assign SPEAKER_XX labels using pyannote on Metal GPU, with terminal progress."""
    import torch
    from pyannote.audio import Pipeline

    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=hf_token,
        )
    except TypeError:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )

    if torch.backends.mps.is_available():
        try:
            pipeline.to(torch.device("mps"))
        except Exception:
            pass

    hook = _DiarizationHook()
    with hook:
        try:
            diarization = pipeline(wav_path, hook=hook)
        except TypeError:
            diarization = pipeline(wav_path)

    timeline = [
        {"start": t.start, "end": t.end, "speaker": spk}
        for t, _, spk in diarization.itertracks(yield_label=True)
    ]

    for seg in segments:
        seg["speaker"] = _best_speaker(seg["start"], seg["end"], timeline)

    return segments


def _best_speaker(start: float, end: float, timeline: list[dict]) -> str:
    best, best_overlap = "SPEAKER", 0.0
    for t in timeline:
        overlap = max(0.0, min(end, t["end"]) - max(start, t["start"]))
        if overlap > best_overlap:
            best_overlap, best = overlap, t["speaker"]
    return best


def merge_segments(segments: list[dict]) -> list[dict]:
    """Merge consecutive same-speaker segments with gaps under 1 s."""
    if not segments:
        return []
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        last = merged[-1]
        same_speaker = seg.get("speaker") == last.get("speaker")
        small_gap = (seg["start"] - last["end"]) < 1.0
        if same_speaker and small_gap:
            last["end"] = seg["end"]
            last["text"] = last["text"].rstrip() + " " + seg["text"].lstrip()
        else:
            merged.append(dict(seg))
    return merged


# ── Output formatters ─────────────────────────────────────────────────────────

def format_as_text(segments: list[dict]) -> str:
    lines = []
    for seg in segments:
        start = _fmt_ts(seg["start"])
        end = _fmt_ts(seg["end"])
        speaker = seg.get("speaker", "SPEAKER")
        text = seg["text"].strip()
        lines.append(f"[{start} → {end}] {speaker}:\n{text}\n")
    return "\n".join(lines)


def format_as_srt(segments: list[dict]) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        start = _fmt_srt_ts(seg["start"])
        end = _fmt_srt_ts(seg["end"])
        speaker = seg.get("speaker", "SPEAKER")
        text = seg["text"].strip()
        lines.append(f"{i}\n{start} --> {end}\n[{speaker}] {text}\n")
    return "\n".join(lines)


def format_as_json(segments: list[dict]) -> str:
    output = [
        {
            "start": round(seg["start"], 3),
            "end": round(seg["end"], 3),
            "speaker": seg.get("speaker", "SPEAKER"),
            "text": seg["text"].strip(),
        }
        for seg in segments
    ]
    return json.dumps(output, indent=2, ensure_ascii=False)

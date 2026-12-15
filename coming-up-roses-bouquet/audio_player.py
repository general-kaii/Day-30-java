"""Audio engine & outro lyric synchronization for Coming Up Roses.

Priority order when launching:
1. Local audio file (`--audio <file>` or any `.mp3`/`.wav` in `assets/`):
   Played natively inside Python via Windows `winmm.dll` (MCI) with zero extra pip
   packages. Automatically jumps to `LA_LA_START_SECONDS` (3:25 — the "la-la-la"
   outro) and loops seamlessly. If the user provides a pre-trimmed clip shorter than
   the start timestamp, it automatically starts at 0:00 and loops cleanly.
2. Official YouTube track at the exact "la-la-la" timestamp (`?v=M4qX5wzx-wY&t=205s`):
   Opened automatically in the default browser if no local file is present (can be
   disabled with `--ambient` or `AUTO_OPEN_YOUTUBE_IF_NO_LOCAL_AUDIO = False`).
3. Built-in dreamy stereo music-box ambient soundtrack (synthesized with NumPy + wave):
   Used in `--ambient` / offline mode or whenever toggled with the `A` key.

IMPORTANT: All Windows MCI calls stay on the caller's (main UI) thread via `poll()`
to respect Windows MCI thread affinity.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import shutil
import subprocess
import sys
import time
import wave
import webbrowser
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from config import (
    ASSETS_DIR,
    AUTO_OPEN_YOUTUBE_IF_NO_LOCAL_AUDIO,
    LA_LA_END_SECONDS,
    LA_LA_START_SECONDS,
    OUTRO_LYRICS,
    OUTRO_LYRIC_CYCLE_SECONDS,
    SONG_ARTIST,
    SONG_TITLE,
    YOUTUBE_VIDEO_ID,
)

SUPPORTED_AUDIO_EXTS = (".mp3", ".wav", ".aac", ".m4a", ".mp4", ".ogg", ".flac", ".webm")
MCI_NATIVE_EXTS = (".mp3", ".wav")


def _convert_to_cached_wav(path: Path) -> Optional[Path]:
    """Converts any audio/video file (including misnamed AAC-as-MP3) to PCM WAV via bundled ffmpeg."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    sig = hashlib.md5(f"{path.resolve()}:{path.stat().st_mtime_ns}:{path.stat().st_size}".encode()).hexdigest()[:12]
    cached_wav = ASSETS_DIR / f".cached_{sig}.wav"
    if cached_wav.is_file() and cached_wav.stat().st_size > 1000:
        return cached_wav
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "2",
                "-ar",
                "44100",
                str(cached_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        if cached_wav.is_file() and cached_wav.stat().st_size > 1000:
            return cached_wav
    except Exception:
        pass
    return None


def format_mmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def find_local_audio(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Finds a user-supplied audio file (explicit path or inside assets/)."""
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if p.is_file():
            return p
    if not ASSETS_DIR.exists():
        return None
    # Prefer filenames explicitly mentioning coming_up_roses
    candidates = [
        p
        for p in sorted(ASSETS_DIR.iterdir())
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
        and not p.name.startswith(".")
    ]
    for p in candidates:
        if "coming" in p.stem.lower() or "rose" in p.stem.lower():
            return p.resolve()
    return candidates[0].resolve() if candidates else None


def get_youtube_outro_url(start_seconds: float = LA_LA_START_SECONDS) -> str:
    return f"https://www.youtube.com/watch?v={YOUTUBE_VIDEO_ID}&t={max(0, int(start_seconds))}s"


def get_synced_lyric(elapsed_outro_seconds: float) -> Tuple[str, float]:
    """Returns `(lyric_line, alpha_0_to_1)` for smooth crossfade display."""
    t = elapsed_outro_seconds % OUTRO_LYRIC_CYCLE_SECONDS
    for start, end, text in OUTRO_LYRICS:
        if start <= t < end:
            fade_in = min(1.0, (t - start) / 0.45)
            fade_out = min(1.0, (end - t) / 0.45)
            return text, max(0.0, min(1.0, min(fade_in, fade_out)))
    return OUTRO_LYRICS[-1][2], 0.85


# ---------------------------------------------------------------------------
# Built-in offline dreamy music-box / warm pad WAV synthesizer
# ---------------------------------------------------------------------------

def ensure_ambient_wav() -> Path:
    """Generates a gentle stereo dreamy music-box waltz WAV in assets/ cache."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / ".ambient_roses_chime.wav"
    if out_path.is_file() and out_path.stat().st_size > 100_000:
        return out_path

    sr = 22050
    bpm = 84.0
    beat = 60.0 / bpm  # ~0.714s per beat
    bars = 8
    total_sec = bars * 4 * beat
    n_samples = int(sr * total_sec)
    t_all = np.arange(n_samples, dtype=np.float32) / sr
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    def midi_to_hz(m: int) -> float:
        return 440.0 * (2.0 ** ((m - 69) / 12.0))

    # Warm romantic chord progression (Fmaj7 -> Am7 -> Dm9 -> Bbmaj7 -> C6)
    chords = [
        (0,  [53, 60, 64, 69]),  # Fmaj7
        (4,  [57, 64, 67, 72]),  # Am7
        (8,  [50, 57, 60, 64]),  # Dm9
        (12, [46, 53, 57, 62]),  # Bbmaj7
        (16, [53, 60, 64, 69]),  # Fmaj7
        (20, [52, 59, 64, 67]),  # Em7
        (24, [50, 57, 60, 65]),  # Dm7
        (28, [48, 55, 60, 64]),  # Cmaj
    ]

    # Soft Rhodes-like warm harmonic pad
    for start_beat, notes in chords:
        t0 = start_beat * beat
        dur = 4.0 * beat
        i0 = int(t0 * sr)
        i1 = min(n_samples, int((t0 + dur) * sr))
        if i1 <= i0:
            continue
        lt = np.arange(i1 - i0, dtype=np.float32) / sr
        env = np.minimum(lt / 0.28, 1.0) * np.exp(-lt * 0.42) * np.minimum((dur - lt) / 0.25, 1.0)
        env = np.clip(env, 0.0, 1.0)
        for idx, m in enumerate(notes):
            hz = midi_to_hz(m)
            wave_sig = (
                0.70 * np.sin(2.0 * np.pi * hz * lt)
                + 0.22 * np.sin(2.0 * np.pi * hz * 2.0 * lt)
                + 0.06 * np.sin(2.0 * np.pi * hz * 3.0 * lt)
            ) * env * 0.085
            pan = 0.35 + (idx / max(1, len(notes) - 1)) * 0.30
            left[i0:i1] += wave_sig * (1.0 - pan * 0.35)
            right[i0:i1] += wave_sig * (0.65 + pan * 0.35)

    # Delicate celesta / music-box arpeggio sparkles
    melody = [
        (0.0, 76), (1.0, 77), (2.0, 81), (3.0, 79),
        (4.0, 76), (5.5, 72), (6.5, 74), (7.5, 76),
        (8.0, 77), (9.0, 76), (10.0, 74), (11.0, 72),
        (12.0, 74), (13.5, 77), (14.5, 76), (15.5, 72),
        (16.0, 81), (17.0, 79), (18.0, 77), (19.0, 76),
        (20.0, 79), (21.5, 76), (22.5, 74), (23.5, 72),
        (24.0, 74), (25.0, 77), (26.0, 79), (27.0, 77),
        (28.0, 76), (29.5, 72), (30.5, 74), (31.5, 76),
    ]
    for b_pos, m in melody:
        t0 = b_pos * beat
        dur = 1.9 * beat
        i0 = int(t0 * sr)
        i1 = min(n_samples, int((t0 + dur) * sr))
        if i1 <= i0:
            continue
        lt = np.arange(i1 - i0, dtype=np.float32) / sr
        env = np.minimum(lt / 0.012, 1.0) * np.exp(-lt * 2.55)
        hz = midi_to_hz(m)
        chime = (
            0.78 * np.sin(2.0 * np.pi * hz * lt)
            + 0.18 * np.sin(2.0 * np.pi * hz * 2.0 * lt) * np.exp(-lt * 3.8)
            + 0.05 * np.sin(2.0 * np.pi * hz * 4.0 * lt) * np.exp(-lt * 6.5)
        ) * env * 0.13
        pan = 0.5 + 0.25 * math.sin(b_pos * 0.7)
        left[i0:i1] += chime * (1.0 - pan * 0.4)
        right[i0:i1] += chime * (0.6 + pan * 0.4)

    # Gentle crossfade at loop seam so repeats are click-free
    fade_n = int(sr * 0.08)
    fade_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    left[:fade_n] *= fade_in
    right[:fade_n] *= fade_in
    left[-fade_n:] *= fade_out
    right[-fade_n:] *= fade_out

    stereo = np.stack([left, right], axis=-1)
    peak = float(np.max(np.abs(stereo))) or 1.0
    stereo = np.clip(stereo / max(peak, 0.95) * 0.78, -1.0, 1.0)
    pcm = (stereo * 32767.0).astype(np.int16)

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_path


# ---------------------------------------------------------------------------
# Windows MCI native audio backend (thread-affine -> always call on UI thread)
# ---------------------------------------------------------------------------

class _WinMCIPlayer:
    def __init__(self, alias: str = "roses_bgm") -> None:
        self.alias = alias
        self._is_windows = sys.platform == "win32"
        self._winmm = ctypes.windll.winmm if self._is_windows else None
        self.is_open = False
        self.length_ms = 0

    def _send(self, cmd: str) -> Tuple[int, str]:
        if not self._winmm:
            return (-1, "")
        buf = ctypes.create_unicode_buffer(512)
        err = self._winmm.mciSendStringW(cmd, buf, len(buf), None)
        return (int(err), buf.value)

    def open(self, audio_path: Path) -> bool:
        self.close()
        if not self._winmm or not audio_path.is_file():
            return False
        safe_path = str(audio_path.resolve())
        err, _ = self._send(f'open "{safe_path}" type mpegvideo alias {self.alias}')
        if err != 0:
            # Fallback without explicit device type (helps some WAV codecs)
            err, _ = self._send(f'open "{safe_path}" alias {self.alias}')
        if err != 0:
            return False
        self.is_open = True
        self._send(f"set {self.alias} time format milliseconds")
        err_l, val_l = self._send(f"status {self.alias} length")
        self.length_ms = int(val_l) if (err_l == 0 and val_l.isdigit()) else 0
        return True

    def play_from(self, start_ms: int) -> bool:
        if not self.is_open:
            return False
        err, _ = self._send(f"play {self.alias} from {max(0, int(start_ms))}")
        return err == 0

    def pause(self) -> None:
        if self.is_open:
            self._send(f"pause {self.alias}")

    def resume(self) -> None:
        if self.is_open:
            self._send(f"resume {self.alias}")

    def set_volume(self, volume_0_to_1000: int) -> None:
        if self.is_open:
            v = max(0, min(1000, int(volume_0_to_1000)))
            self._send(f"setaudio {self.alias} volume to {v}")

    def get_mode(self) -> str:
        if not self.is_open:
            return "closed"
        err, val = self._send(f"status {self.alias} mode")
        return val.strip().lower() if err == 0 else "unknown"

    def get_position_ms(self) -> int:
        if not self.is_open:
            return 0
        err, val = self._send(f"status {self.alias} position")
        return int(val) if (err == 0 and val.isdigit()) else 0

    def close(self) -> None:
        if self.is_open:
            self._send(f"stop {self.alias}")
            self._send(f"close {self.alias}")
            self.is_open = False
            self.length_ms = 0


# ---------------------------------------------------------------------------
# Unified Music Controller
# ---------------------------------------------------------------------------

class RosesMusicController:
    """Manages local MP3/WAV playback, YouTube launch, or offline ambient fallback."""

    def __init__(
        self,
        audio_path: Optional[str] = None,
        start_seconds: float = LA_LA_START_SECONDS,
        end_seconds: float = LA_LA_END_SECONDS,
        prefer_ambient: bool = False,
        allow_youtube: bool = AUTO_OPEN_YOUTUBE_IF_NO_LOCAL_AUDIO,
    ) -> None:
        self.explicit_audio = audio_path
        self.requested_start_s = max(0.0, float(start_seconds))
        self.requested_end_s = max(self.requested_start_s + 5.0, float(end_seconds))
        self.prefer_ambient = prefer_ambient
        self.allow_youtube = allow_youtube

        self._mci = _WinMCIPlayer("roses_bgm")
        self.mode: str = "silent"  # "local" | "youtube" | "ambient" | "silent"
        self.active_file: Optional[Path] = None
        self.loop_start_ms: int = int(round(self.requested_start_s * 1000))
        self.loop_end_ms: int = int(round(self.requested_end_s * 1000))

        self.is_paused: bool = False
        self.is_muted: bool = False
        self.volume: int = 860  # 0..1000
        self._wall_start: float = time.perf_counter()
        self._paused_at: float = 0.0
        self._paused_accum: float = 0.0
        self._last_poll: float = 0.0

    def start(self) -> str:
        """Initializes audio playback and returns a human-readable status message."""
        self._wall_start = time.perf_counter()
        self._paused_accum = 0.0
        self.is_paused = False

        # 1. Try user-provided local audio file first (unless --ambient forced)
        if not self.prefer_ambient:
            local = find_local_audio(self.explicit_audio)
            if local is not None and self._start_local_file(local, mode_name="local"):
                return self.status_label()

        # 2. If no local audio and YouTube auto-launch is enabled, open official track at 3:25!
        if not self.prefer_ambient and self.allow_youtube:
            self.mode = "youtube"
            self.open_youtube()
            return self.status_label()

        # 3. Offline / ambient mode: generate & loop dreamy stereo music-box WAV
        return self.switch_to_ambient()

    def _start_local_file(self, path: Path, mode_name: str) -> bool:
        opened = False
        # Try direct MCI open first for native .mp3/.wav extensions
        if mode_name == "ambient" or path.suffix.lower() in MCI_NATIVE_EXTS:
            opened = self._mci.open(path)

        # If direct open failed (e.g., .aac/.m4a or AAC bytes renamed to .mp3),
        # transcode transparently to a cached 44.1kHz stereo PCM WAV via ffmpeg!
        if not opened and mode_name == "local":
            cached = _convert_to_cached_wav(path)
            if cached is not None:
                opened = self._mci.open(cached)

        if not opened:
            return False
        self.active_file = path
        self.mode = mode_name

        # Smart trim detection: if clip is shorter than requested start, play from 0:00!
        req_start_ms = int(round(self.requested_start_s * 1000))
        req_end_ms = int(round(self.requested_end_s * 1000))
        if mode_name == "ambient" or (
            self._mci.length_ms > 0
            and self._mci.length_ms <= req_start_ms + 5000
        ):
            self.loop_start_ms = 0
            self.loop_end_ms = max(1000, self._mci.length_ms - 120) if self._mci.length_ms > 0 else 0
        else:
            self.loop_start_ms = req_start_ms
            if self._mci.length_ms > 0:
                self.loop_end_ms = min(req_end_ms, max(self.loop_start_ms + 3000, self._mci.length_ms - 150))
            else:
                self.loop_end_ms = req_end_ms

        self._mci.set_volume(0 if self.is_muted else self.volume)
        if not self._mci.play_from(self.loop_start_ms):
            self._mci.close()
            return False
        return True

    def install_and_play_audio(self, source_path: Path) -> bool:
        """Copies a chosen song file into assets/ as built-in audio and plays from 3:25."""
        if not source_path.is_file():
            return False
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        dest = ASSETS_DIR / f"coming_up_roses{source_path.suffix.lower()}"
        try:
            if source_path.resolve() != dest.resolve():
                shutil.copy2(source_path, dest)
        except Exception:
            dest = source_path
        self._wall_start = time.perf_counter()
        self._paused_accum = 0.0
        self.is_paused = False
        return self._start_local_file(dest, mode_name="local")

    def switch_to_ambient(self) -> str:
        """Starts the built-in offline stereo ambient music-box loop."""
        try:
            wav_path = ensure_ambient_wav()
            if self._start_local_file(wav_path, mode_name="ambient"):
                return self.status_label()
        except Exception:
            pass
        self.mode = "silent"
        return self.status_label()

    def open_youtube(self) -> None:
        """Opens the official Harry Styles track directly at the 'la-la-la' outro."""
        url = get_youtube_outro_url(self.requested_start_s)
        try:
            webbrowser.open(url, new=2)
        except Exception:
            pass

    def poll(self) -> None:
        """Maintains seamless outro looping on the main UI thread."""
        if self.mode not in ("local", "ambient") or self.is_paused or not self._mci.is_open:
            return
        now = time.perf_counter()
        if now - self._last_poll < 0.25:
            return
        self._last_poll = now

        mci_mode = self._mci.get_mode()
        pos_ms = self._mci.get_position_ms()
        if mci_mode == "stopped" or (self.loop_end_ms > 0 and pos_ms >= self.loop_end_ms):
            self._mci.play_from(self.loop_start_ms)

    def get_outro_elapsed_seconds(self) -> float:
        """Returns seconds elapsed inside the 'la-la-la' outro for lyric sync."""
        if self.mode == "local" and self._mci.is_open:
            pos_ms = self._mci.get_position_ms()
            rel = max(0.0, (pos_ms - self.loop_start_ms) / 1000.0)
            return rel
        if self.is_paused:
            return max(0.0, self._paused_at - self._wall_start - self._paused_accum)
        return max(0.0, time.perf_counter() - self._wall_start - self._paused_accum)

    def toggle_pause(self) -> bool:
        """Pauses or resumes playback; returns new `is_paused` state."""
        if not self.is_paused:
            self.is_paused = True
            self._paused_at = time.perf_counter()
            if self._mci.is_open:
                self._mci.pause()
        else:
            self.is_paused = False
            self._paused_accum += time.perf_counter() - self._paused_at
            if self._mci.is_open:
                self._mci.resume()
        return self.is_paused

    def toggle_mute(self) -> bool:
        """Mutes or unmutes in-app audio; returns new `is_muted` state."""
        self.is_muted = not self.is_muted
        if self._mci.is_open:
            self._mci.set_volume(0 if self.is_muted else self.volume)
        return self.is_muted

    def restart_outro(self) -> None:
        """Jumps playback back to the start of the 'la-la-la' outro."""
        self._wall_start = time.perf_counter()
        self._paused_accum = 0.0
        self.is_paused = False
        if self._mci.is_open:
            self._mci.play_from(self.loop_start_ms)
            self._mci.set_volume(0 if self.is_muted else self.volume)

    def status_label(self) -> str:
        start_str = format_mmss(self.loop_start_ms / 1000.0 if self.mode == "local" else self.requested_start_s)
        if self.mode == "local" and self.active_file is not None:
            state = "Paused" if self.is_paused else ("Muted" if self.is_muted else f"Looping from {start_str}")
            return f"Now Playing: {SONG_TITLE} — {SONG_ARTIST}  •  {self.active_file.name} ({state})"
        if self.mode == "youtube":
            return f"Now Playing: {SONG_TITLE} — {SONG_ARTIST}  •  YouTube ({start_str})  •  Press [O] to load local MP3"
        if self.mode == "ambient":
            state = "Paused" if self.is_paused else ("Muted" if self.is_muted else "Built-in Music-Box")
            return f"{SONG_TITLE} — {SONG_ARTIST}  •  {state}  •  Press [O] to add song MP3/M4A"
        return f"{SONG_TITLE} — {SONG_ARTIST}  •  Press [O] to load song file into assets/"

    def close(self) -> None:
        self._mci.close()

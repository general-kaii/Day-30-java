"""Real-time animated Tkinter presentation for the Coming Up Roses flower bouquet.

Composites:
1. Pre-rendered velvety candlelit vignette + bokeh background
2. Progressively blooming 2x anti-aliased botanical bouquet (from `bouquet_art.py`)
3. Living atmospheric layer: twinkling golden sparkles & gently drifting rose petals
4. Elegant calligraphy header, synchronized "La-la-la-la" outro lyrics, pulsing
   rose-gold audio wave bars, and minimalist interactive status/hotkey bar
"""

from __future__ import annotations

import math
import random
import time
import tkinter as tk
from tkinter import filedialog
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

from ascii_bouquet_3d import AsciiBouquet3D
from audio_player import RosesMusicController, get_synced_lyric
from bouquet_art import BouquetScene, clamp, create_background, ease_out_cubic
from config import (
    BLOOM_TOTAL_DURATION,
    FPS,
    PALETTE,
    SCREENSHOTS_DIR,
    SONG_ARTIST,
    SONG_TITLE,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)


# ---------------------------------------------------------------------------
# Font discovery (crisp serif typography on Windows with safe fallbacks)
# ---------------------------------------------------------------------------

def _load_font(candidates: Tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_dirs = [
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts/truetype"),
    ]
    for name in candidates:
        for fdir in font_dirs:
            path = fdir / name
            if path.is_file():
                try:
                    return ImageFont.truetype(str(path), size)
                except Exception:
                    continue
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


class Typography:
    def __init__(self) -> None:
        self.title = _load_font(("georgiab.ttf", "timesbd.ttf", "seguisb.ttf"), 22)
        self.subtitle = _load_font(("georgiai.ttf", "timesi.ttf", "segoeuii.ttf"), 15)
        self.lyric = _load_font(("georgiai.ttf", "palai.ttf", "timesi.ttf"), 27)
        self.status = _load_font(("segoeui.ttf", "arial.ttf"), 12)
        self.hint = _load_font(("segoeuil.ttf", "segoeui.ttf", "arial.ttf"), 11)


# ---------------------------------------------------------------------------
# Ambient living particles (golden fireflies + softly tumbling rose petals)
# ---------------------------------------------------------------------------

@dataclass
class SparkleParticle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    phase: float
    speed: float
    warm: bool


@dataclass
class FallingPetal:
    x: float
    y: float
    vy: float
    sway_amp: float
    sway_freq: float
    phase: float
    angle: float
    spin: float
    size: float
    color: Tuple[int, int, int]


class AtmosphericOverlay:
    """Maintains drifting golden sparkles and floating velvet rose petals."""

    def __init__(self, width: int, height: int, seed: int = 2026) -> None:
        self.width = width
        self.height = height
        rng = random.Random(seed)

        self.sparkles: List[SparkleParticle] = []
        for _ in range(28):
            self.sparkles.append(
                SparkleParticle(
                    x=rng.uniform(45, width - 45),
                    y=rng.uniform(80, height - 150),
                    vx=rng.uniform(-7.0, 7.0),
                    vy=rng.uniform(-14.0, -5.0),
                    radius=rng.uniform(1.4, 3.2),
                    phase=rng.uniform(0.0, 6.28),
                    speed=rng.uniform(1.6, 3.4),
                    warm=rng.random() < 0.72,
                )
            )

        petal_colors = [
            (218, 42, 74),
            (184, 24, 56),
            (242, 148, 170),
            (236, 98, 126),
            (246, 206, 198),
        ]
        self.petals: List[FallingPetal] = []
        for _ in range(11):
            self.petals.append(
                FallingPetal(
                    x=rng.uniform(40, width - 40),
                    y=rng.uniform(40, height - 170),
                    vy=rng.uniform(12.0, 24.0),
                    sway_amp=rng.uniform(14.0, 32.0),
                    sway_freq=rng.uniform(0.6, 1.3),
                    phase=rng.uniform(0.0, 6.28),
                    angle=rng.uniform(0.0, 6.28),
                    spin=rng.uniform(-0.85, 0.85),
                    size=rng.uniform(5.0, 8.5),
                    color=rng.choice(petal_colors),
                )
            )

    def update(self, dt: float) -> None:
        for s in self.sparkles:
            s.x += s.vx * dt
            s.y += s.vy * dt
            if s.y < 65:
                s.y = self.height - 155
            if s.x < 30:
                s.x = self.width - 30
            elif s.x > self.width - 30:
                s.x = 30

        for p in self.petals:
            p.y += p.vy * dt
            p.angle += p.spin * dt
            if p.y > self.height - 145:
                p.y = 65

    def draw(self, canvas: Image.Image, elapsed_t: float, global_alpha: float = 1.0) -> None:
        if global_alpha <= 0.02:
            return
        layer = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)

        # 1. Floating velvet rose petals
        for p in self.petals:
            px = p.x + math.sin(elapsed_t * p.sway_freq + p.phase) * p.sway_amp
            py = p.y
            # Fade gently near top and bottom of particle band
            edge_fade = min(
                clamp((py - 65) / 55.0),
                clamp(((self.height - 145) - py) / 65.0),
            )
            al = int(145 * edge_fade * global_alpha)
            if al <= 4:
                continue
            ca, sa = math.cos(p.angle), math.sin(p.angle)
            sz = p.size
            pts = []
            for k in range(14):
                th = (k / 14.0) * 2.0 * math.pi
                lx = math.cos(th) * sz
                ly = math.sin(th) * sz * 0.62 * (1.0 + 0.18 * math.cos(th))
                pts.append((px + lx * ca - ly * sa, py + lx * sa + ly * ca))
            d.polygon(pts, fill=(*p.color, al))

        # 2. Twinkling golden / rose-champagne fireflies with soft Gaussian glow halos
        glow_layer = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)
        for s in self.sparkles:
            twinkle = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(elapsed_t * s.speed + s.phase))
            al = int(215 * twinkle * global_alpha)
            if al <= 6:
                continue
            col = PALETTE["gold_bright"] if s.warm else PALETTE["lyric_glow"]
            # Soft outer glow orb (blurred cleanly below)
            hr = s.radius * 3.4
            gd.ellipse((s.x - hr, s.y - hr, s.x + hr, s.y + hr), fill=(*col, int(al * 0.42)))
            # Crisp glowing core
            r = s.radius * 0.92
            d.ellipse((s.x - r, s.y - r, s.x + r, s.y + r), fill=(255, 250, 238, al))
            # Delicate 4-point star glint on brighter sparkles
            if s.radius > 2.0 and twinkle > 0.62:
                gl = s.radius * 3.6
                d.line([(s.x - gl, s.y), (s.x + gl, s.y)], fill=(255, 248, 228, int(al * 0.72)), width=1)
                d.line([(s.x, s.y - gl), (s.x, s.y + gl)], fill=(255, 248, 228, int(al * 0.72)), width=1)

        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=3.8))
        canvas.alpha_composite(glow_layer)
        canvas.alpha_composite(layer)


# ---------------------------------------------------------------------------
# Overlay Renderer (Header + Synced "La-la-la" Lyrics + Audio Visualizer)
# ---------------------------------------------------------------------------

def draw_hud_overlay(
    canvas: Image.Image,
    fonts: Typography,
    bloom_t: float,
    outro_t: float,
    is_paused: bool,
    status_text: str,
    toast_text: str = "",
) -> None:
    """Draws the romantic typography header, synced 'La-la-la-la' lyrics, and wave bars."""
    w, h = canvas.size
    cx = w * 0.5
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # 1. Header title fading in gracefully
    header_a = ease_out_cubic(clamp(bloom_t / 1.8))
    if header_a > 0.02:
        title_str = "C O M I N G   U P   R O S E S"
        sub_str = SONG_ARTIST
        d.text(
            (cx, 32),
            title_str,
            font=fonts.title,
            fill=(*PALETTE["gold_accent"], int(242 * header_a)),
            anchor="mm",
        )
        d.text(
            (cx, 62),
            sub_str,
            font=fonts.subtitle,
            fill=(*PALETTE["text_muted"], int(218 * header_a)),
            anchor="mm",
        )
        # Delicate champagne ornamental divider hairlines flanking the artist subtitle
        line_a = int(105 * header_a)
        d.line([(cx - 170, 62), (cx - 58, 62)], fill=(*PALETTE["gold_accent"], line_a), width=1)
        d.line([(cx + 58, 62), (cx + 170, 62)], fill=(*PALETTE["gold_accent"], line_a), width=1)

    # 2. Synchronized "La-la-la-la" outro lyric banner at bottom
    lyric_text, lyric_fade = get_synced_lyric(outro_t)
    lyric_alpha = clamp(lyric_fade * ease_out_cubic(clamp(bloom_t / 1.2)))
    lyric_y = h - 108

    if lyric_alpha > 0.02:
        display_lyric = lyric_text if lyric_text.startswith("•") else f'"{lyric_text}"'
        # Soft luminous rose halo behind active lyric text
        glow_layer = Image.new("RGBA", (w, 90), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)
        gd.text(
            (cx, 45),
            display_lyric,
            font=fonts.lyric,
            fill=(255, 132, 164, int(135 * lyric_alpha)),
            anchor="mm",
        )
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=6))
        canvas.alpha_composite(glow_layer, (0, int(lyric_y - 45)))

        # Crisp ivory-blush foreground lyric text
        d.text(
            (cx, lyric_y),
            display_lyric,
            font=fonts.lyric,
            fill=(*PALETTE["text_primary"], int(252 * lyric_alpha)),
            anchor="mm",
        )

    # 3. Delicate pulsing rose-gold audio wave equalizer bars
    bar_count = 23
    bar_spacing = 8.5
    bar_w = 3.2
    bar_cy = h - 66
    start_x = cx - ((bar_count - 1) * bar_spacing) * 0.5
    for i in range(bar_count):
        dist_center = abs(i - (bar_count - 1) * 0.5) / ((bar_count - 1) * 0.5)
        envelope = math.cos(dist_center * math.pi * 0.5) ** 1.15
        if is_paused:
            amp = 2.2
        else:
            wave1 = 0.5 + 0.5 * math.sin(outro_t * 5.2 + i * 0.58)
            wave2 = 0.5 + 0.5 * math.sin(outro_t * 3.1 - i * 0.84)
            amp = 2.5 + (14.5 * envelope) * (0.45 * wave1 + 0.55 * wave2)
        bx = start_x + i * bar_spacing
        col = (
            int(218 + 34 * (1.0 - dist_center)),
            int(114 + 78 * (1.0 - dist_center)),
            int(134 + 34 * (1.0 - dist_center)),
            int(195 * header_a),
        )
        d.rounded_rectangle(
            (bx - bar_w * 0.5, bar_cy - amp, bx + bar_w * 0.5, bar_cy + amp),
            radius=2,
            fill=col,
        )

    # 4. Minimalist music status & keyboard controls footer
    d.text(
        (cx, h - 41),
        status_text,
        font=fonts.status,
        fill=(*PALETTE["gold_accent"], int(195 * header_a)),
        anchor="mm",
    )
    hint_str = toast_text or "[Space] Pause  •  [V] Switch Style (3D ASCII / Painted)  •  [R] Replay  •  [O] Song  •  [M] Mute  •  [S] Save PNG"
    d.text(
        (cx, h - 20),
        hint_str,
        font=fonts.hint,
        fill=(*PALETTE["text_muted"], int(160 * header_a)),
        anchor="mm",
    )

    canvas.alpha_composite(overlay)


# ---------------------------------------------------------------------------
# Headless Preview Renderer (for --save-preview and S screenshot capture)
# ---------------------------------------------------------------------------

def render_full_frame(
    bloom_t: float = BLOOM_TOTAL_DURATION + 1.0,
    outro_t: float = 11.0,
    status_text: str = f"Now Playing: {SONG_TITLE} — {SONG_ARTIST}  •  Outro (3:24)",
    style: str = "ascii3d",
) -> Image.Image:
    """Renders a single full high-detail RGBA frame in 'ascii3d' or 'painted' style."""
    fonts = Typography()
    if style == "ascii3d":
        canvas = Image.new("RGBA", (WINDOW_WIDTH, WINDOW_HEIGHT), (0, 0, 0, 255))
        eng = AsciiBouquet3D()
        ascii_img = eng.render_image(bloom_t).convert("RGBA")
        ox = (WINDOW_WIDTH - ascii_img.width) // 2
        oy = 74
        canvas.alpha_composite(ascii_img, (ox, oy))
        draw_hud_overlay(
            canvas,
            fonts=fonts,
            bloom_t=bloom_t,
            outro_t=outro_t,
            is_paused=False,
            status_text=status_text,
        )
        return canvas

    bg = create_background(WINDOW_WIDTH, WINDOW_HEIGHT)
    scene = BouquetScene(WINDOW_WIDTH, WINDOW_HEIGHT)
    bouquet = scene.render_bouquet_layer(bloom_t)
    bg.alpha_composite(bouquet)

    atmo = AtmosphericOverlay(WINDOW_WIDTH, WINDOW_HEIGHT)
    atmo.draw(bg, elapsed_t=outro_t, global_alpha=1.0)

    draw_hud_overlay(
        bg,
        fonts=fonts,
        bloom_t=bloom_t,
        outro_t=outro_t,
        is_paused=False,
        status_text=status_text,
    )
    return bg


# ---------------------------------------------------------------------------
# Interactive Tkinter Animated Application
# ---------------------------------------------------------------------------

class BouquetApp:
    """Smooth interactive animated window supporting 3D Spinning ASCII & Painted styles."""

    def __init__(self, music: RosesMusicController, style: str = "ascii3d") -> None:
        self.music = music
        self.style = style  # "ascii3d" (default TikTok 3D ASCII) or "painted"
        self.width = WINDOW_WIDTH
        self.height = WINDOW_HEIGHT

        self.root = tk.Tk()
        self.root.title(f"Coming Up Roses — {SONG_ARTIST}  |  3D ASCII Flower Bouquet")
        self.root.configure(bg="#000000")
        self.root.resizable(False, False)

        # Center window nicely on screen
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        pos_x = max(0, (sw - self.width) // 2)
        pos_y = max(0, (sh - self.height) // 2 - 20)
        self.root.geometry(f"{self.width}x{self.height}+{pos_x}+{pos_y}")

        self.label = tk.Label(self.root, bg="#000000", bd=0, highlightthickness=0)
        self.label.pack(fill=tk.BOTH, expand=True)

        # Core graphics engines (lazy-init painted scene only if user switches with [V])
        self.ascii_engine: Optional[AsciiBouquet3D] = AsciiBouquet3D() if style == "ascii3d" else None
        self.bg_base: Optional[Image.Image] = create_background(self.width, self.height) if style == "painted" else None
        self.scene: Optional[BouquetScene] = BouquetScene(self.width, self.height) if style == "painted" else None
        self.atmo = AtmosphericOverlay(self.width, self.height)
        self.fonts = Typography()

        # Subtle floating ASCII starlight specks for the 3D pure-black canvas
        rng = random.Random(2026)
        self._ascii_stars: List[Tuple[float, float, str, float, float]] = [
            (
                rng.uniform(24, self.width - 24),
                rng.uniform(86, self.height - 155),
                rng.choice([".", ".", "+", "*", "'"]),
                rng.uniform(0.0, 6.28),
                rng.uniform(1.4, 3.2),
            )
            for _ in range(34)
        ]

        # Animation clock & interactive state
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._last_frame_img: Optional[Image.Image] = None
        self._running = True
        self._bloom_t = 0.0
        self._last_tick = time.perf_counter()
        self._toast_text = ""
        self._toast_until = 0.0

        # Bind keyboard controls
        self.root.bind("<space>", self._on_toggle_pause)
        self.root.bind("<v>", self._on_toggle_style)
        self.root.bind("<V>", self._on_toggle_style)
        self.root.bind("<r>", self._on_replay)
        self.root.bind("<R>", self._on_replay)
        self.root.bind("<m>", self._on_mute)
        self.root.bind("<M>", self._on_mute)
        self.root.bind("<o>", self._on_load_audio)
        self.root.bind("<O>", self._on_load_audio)
        self.root.bind("<y>", self._on_youtube)
        self.root.bind("<Y>", self._on_youtube)
        self.root.bind("<a>", self._on_ambient)
        self.root.bind("<A>", self._on_ambient)
        self.root.bind("<s>", self._on_save_png)
        self.root.bind("<S>", self._on_save_png)
        self.root.bind("<Escape>", lambda _e: self._on_close())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _show_toast(self, msg: str, duration: float = 3.2) -> None:
        self._toast_text = msg
        self._toast_until = time.perf_counter() + duration

    def _on_toggle_style(self, _event=None) -> None:
        if self.style == "ascii3d":
            self.style = "painted"
            if self.bg_base is None:
                self.bg_base = create_background(self.width, self.height)
            if self.scene is None:
                self.scene = BouquetScene(self.width, self.height)
            self.scene.reset_cache()
            self._show_toast("Switched to Illustrated Botanical Bouquet (press [V] for 3D ASCII)")
        else:
            self.style = "ascii3d"
            if self.ascii_engine is None:
                self.ascii_engine = AsciiBouquet3D()
            self._show_toast("Switched to 3D Spinning ASCII Bouquet (press [V] for Painted)")

    def _on_toggle_pause(self, _event=None) -> None:
        paused = self.music.toggle_pause()
        self._show_toast("Paused — press [Space] to resume" if paused else "Resumed playback")

    def _on_replay(self, _event=None) -> None:
        self._bloom_t = 0.0
        if self.scene is not None:
            self.scene.reset_cache()
        self.music.restart_outro()
        self._show_toast("Replaying from 'It's only me and you' (3:24)...")

    def _on_mute(self, _event=None) -> None:
        muted = self.music.toggle_mute()
        self._show_toast("Audio muted" if muted else "Audio unmuted")

    def _on_load_audio(self, _event=None) -> None:
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="Select 'Coming Up Roses' Audio File (saved into assets/ for built-in playback)",
            filetypes=[
                ("Audio / Video Files", "*.mp3 *.wav *.aac *.m4a *.mp4 *.ogg *.flac *.webm"),
                ("All Files", "*.*"),
            ],
        )
        if not selected:
            return
        ok = self.music.install_and_play_audio(Path(selected))
        if ok:
            self._bloom_t = 0.0
            if self.scene is not None:
                self.scene.reset_cache()
            self._show_toast("Saved song into assets/ — playing built-in from 3:24!")
        else:
            self._show_toast("Could not load that audio file — try an MP3, AAC, or WAV file.")

    def _on_youtube(self, _event=None) -> None:
        self.music.open_youtube()
        self._show_toast("Opened official 'Coming Up Roses' on YouTube at 3:24")

    def _on_ambient(self, _event=None) -> None:
        self.music.switch_to_ambient()
        self._show_toast("Switched to offline dreamy music-box accompaniment")

    def _on_save_png(self, _event=None) -> None:
        if self._last_frame_img is None:
            return
        SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = SCREENSHOTS_DIR / f"coming_up_roses_{self.style}_{stamp}.png"
        self._last_frame_img.convert("RGB").save(out_path, format="PNG")
        self._show_toast(f"Saved high-res bouquet PNG -> screenshots/{out_path.name}")

    def _on_close(self) -> None:
        self._running = False
        self.music.close()
        try:
            self.root.destroy()
        except Exception:
            pass

    def _draw_ascii_stars(self, frame: Image.Image, t: float) -> None:
        d = ImageDraw.Draw(frame)
        for sx, sy, ch, phase, spd in self._ascii_stars:
            tw = 0.20 + 0.80 * (0.5 + 0.5 * math.sin(t * spd + phase))
            col_v = int(60 + 135 * tw)
            d.text((sx, sy), ch, font=self.fonts.hint, fill=(col_v, int(col_v * 0.85), min(255, int(col_v * 1.1)), int(165 * tw)))

    def _tick(self) -> None:
        if not self._running:
            return
        now = time.perf_counter()
        dt = min(0.1, max(0.001, now - self._last_tick))
        self._last_tick = now

        # Maintain seamless MCI outro loop on the main UI thread
        self.music.poll()

        if not self.music.is_paused:
            self._bloom_t += dt
            if self.style == "painted":
                self.atmo.update(dt)

        outro_t = self.music.get_outro_elapsed_seconds()

        if self.style == "ascii3d":
            assert self.ascii_engine is not None
            frame = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 255))
            self._draw_ascii_stars(frame, self._bloom_t)
            ascii_img = self.ascii_engine.render_image(self._bloom_t).convert("RGBA")
            ox = (self.width - ascii_img.width) // 2
            oy = 74
            frame.alpha_composite(ascii_img, (ox, oy))
        else:
            assert self.bg_base is not None and self.scene is not None
            frame = self.bg_base.copy()
            bouquet_layer = self.scene.render_bouquet_layer(self._bloom_t)
            if self.scene.is_bloom_complete(self._bloom_t):
                idle_t = self._bloom_t - BLOOM_TOTAL_DURATION
                bob_y = int(round(math.sin(idle_t * 1.45) * 2.2))
                frame.alpha_composite(bouquet_layer, (0, bob_y))
            else:
                frame.alpha_composite(bouquet_layer)
            self.atmo.draw(
                frame,
                elapsed_t=self._bloom_t,
                global_alpha=ease_out_cubic(clamp(self._bloom_t / 2.2)),
            )

        toast = self._toast_text if now < self._toast_until else ""
        draw_hud_overlay(
            frame,
            fonts=self.fonts,
            bloom_t=self._bloom_t,
            outro_t=outro_t,
            is_paused=self.music.is_paused,
            status_text=self.music.status_label(),
            toast_text=toast,
        )

        self._last_frame_img = frame
        photo = ImageTk.PhotoImage(frame)
        self.label.configure(image=photo)
        self._photo_ref = photo

        delay_ms = max(8, int(round(1000.0 / FPS)))
        self.root.after(delay_ms, self._tick)

    def run(self) -> None:
        # Start music right on the Tkinter main thread (safe for Windows MCI!)
        self.music.start()
        self._last_tick = time.perf_counter()
        self.root.after(10, self._tick)
        self.root.mainloop()

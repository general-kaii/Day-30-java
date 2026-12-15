"""Coming Up Roses — 3D Spinning True-Color ASCII Flower Bouquet (TikTok Style).

Renders a real-time 3D spinning true-color ASCII rose bouquet on pure jet black
(with an optional illustrated painterly mode via [V] or `--painted`, and a direct
ANSI true-color terminal mode via `--terminal`) synchronized to "Coming Up Roses"
by Harry Styles starting at the "It's only me and you / La-la-la-la-la" outro (3:24).

Usage:
    python main.py                        # 3D Spinning ASCII Bouquet window + song at 3:24
    python main.py --terminal             # Run 3D Spinning ASCII directly inside Terminal
    python main.py --painted              # Start in illustrated botanical bouquet style
    python main.py --audio path/to.mp3    # Use a specific local audio file
    python main.py --start 204            # Custom start timestamp in seconds (default: 204.0s = 3:24)
    python main.py --save-preview out.png # Render a high-res bouquet PNG without opening GUI
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from animator import BouquetApp, render_full_frame
from ascii_bouquet_3d import AsciiBouquet3D
from audio_player import RosesMusicController, get_synced_lyric
from config import (
    AUTO_OPEN_YOUTUBE_IF_NO_LOCAL_AUDIO,
    LA_LA_END_SECONDS,
    LA_LA_START_SECONDS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D Spinning Colored ASCII Flower Bouquet synced with 'Coming Up Roses' by Harry Styles."
    )
    parser.add_argument(
        "--painted",
        action="store_true",
        help="Start in the illustrated botanical bouquet style (you can also press [V] anytime).",
    )
    parser.add_argument(
        "--terminal",
        action="store_true",
        help="Render the 3D spinning true-color ASCII bouquet directly inside your terminal.",
    )
    parser.add_argument(
        "--audio",
        type=str,
        default=None,
        help="Optional path to a local audio file of 'Coming Up Roses'.",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=LA_LA_START_SECONDS,
        help=f"Timestamp (seconds) where 'It's only me and you / la-la-la' starts (default: {LA_LA_START_SECONDS}s = 3:24).",
    )
    parser.add_argument(
        "--end",
        type=float,
        default=LA_LA_END_SECONDS,
        help=f"Loop end timestamp in seconds (default: {LA_LA_END_SECONDS}s = 4:02.5).",
    )
    parser.add_argument(
        "--ambient",
        action="store_true",
        help="Play built-in offline dreamy music-box accompaniment.",
    )
    parser.add_argument(
        "--no-youtube",
        action="store_true",
        help="Do not open YouTube automatically if no local audio is found in assets/.",
    )
    parser.add_argument(
        "--save-preview",
        type=str,
        default=None,
        help="Render the bouquet directly to a PNG path and exit.",
    )
    return parser.parse_args()


def _run_terminal_mode(music: RosesMusicController) -> None:
    """Runs the 3D spinning true-color ASCII bouquet directly in a 24-bit ANSI terminal."""
    # Enable Windows virtual terminal ANSI escape sequences
    if sys.platform == "win32":
        os.system("")
    try:
        term = os.get_terminal_size()
        cols = max(64, min(118, term.columns - 2))
        rows = max(32, min(62, term.lines - 5))
    except OSError:
        cols, rows = 96, 48

    engine = AsciiBouquet3D(cols=cols, rows=rows, cell_w=6, cell_h=9)
    music.start()
    t0 = time.perf_counter()

    sys.stdout.write("\x1b[2J\x1b[?25l")
    sys.stdout.flush()
    try:
        while True:
            music.poll()
            elapsed = time.perf_counter() - t0
            outro_t = music.get_outro_elapsed_seconds()
            lyric, _ = get_synced_lyric(outro_t)
            frame_txt = engine.render_ansi_frame(elapsed)
            footer = f"\n\x1b[38;2;255;214;224m{lyric:^{cols}}\x1b[0m\n\x1b[38;2;168;146;150m{'Coming Up Roses — Harry Styles  (Ctrl+C to exit)':^{cols}}\x1b[0m"
            sys.stdout.write(frame_txt + footer)
            sys.stdout.flush()
            time.sleep(0.035)
    except KeyboardInterrupt:
        pass
    finally:
        music.close()
        sys.stdout.write("\x1b[0m\x1b[?25h\n")
        sys.stdout.flush()


def main() -> None:
    args = parse_args()
    style = "painted" if args.painted else "ascii3d"

    if args.save_preview:
        out_path = Path(args.save_preview).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img = render_full_frame(style=style)
        img.convert("RGB").save(out_path, format="PNG")
        print(f"Saved bouquet preview ({style}) to: {out_path}")
        return

    allow_yt = AUTO_OPEN_YOUTUBE_IF_NO_LOCAL_AUDIO and not args.no_youtube
    music = RosesMusicController(
        audio_path=args.audio,
        start_seconds=args.start,
        end_seconds=args.end,
        prefer_ambient=args.ambient,
        allow_youtube=allow_yt,
    )

    if args.terminal:
        _run_terminal_mode(music)
    else:
        app = BouquetApp(music, style=style)
        app.run()


if __name__ == "__main__":
    main()

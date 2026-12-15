"""Configuration for the Coming Up Roses animated Python flower bouquet."""

from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_DIR / "assets"
SCREENSHOTS_DIR = PROJECT_DIR / "screenshots"

# Window & canvas dimensions (TikTok portrait aesthetic, fits comfortably on 1080p screens)
WINDOW_WIDTH = 760
WINDOW_HEIGHT = 880
SUPERSAMPLE = 2  # 2x anti-aliasing for silky-smooth botanical edges

# Song metadata — "Coming Up Roses" by Harry Styles
SONG_TITLE = "Coming Up Roses"
SONG_ARTIST = "Harry Styles"
SONG_ALBUM = "Kiss All The Time. Disco, Occasionally."

# Official YouTube video URL & exact outro timestamps tracked from the studio audio
YOUTUBE_VIDEO_ID = "M4qX5wzx-wY"
LA_LA_START_SECONDS = 204.0  # 3:24.0 — right as "It's only me and you" begins
LA_LA_END_SECONDS = 242.5    # 4:02.5 — end of final orchestral fade (skips trailing silence)

# Audio behavior when no local audio file is found in assets/:
# False -> stays completely in-app (no browser popup), playing built-in ambient audio
#          until you load your MP3/WAV/M4A/AAC (press [O] or drop it in assets/)
# True  -> opens the official YouTube track at 3:24 in your browser
AUTO_OPEN_YOUTUBE_IF_NO_LOCAL_AUDIO = False

# Synchronized outro lyrics (seconds relative to LA_LA_START_SECONDS = 204.0s / 3:24.0)
# Tracked directly against the studio recording of "Coming Up Roses" by Harry Styles:
#   3:24.5 - 3:29.7 -> "It's only me and you"
#   3:29.7 - 3:32.8 -> soft acoustic guitar transition
#   3:32.8 - 3:36.8 -> "La-la-la-la-la"
#   3:36.8 - 3:40.8 -> "La-la-la-la-la"
#   3:40.8 - 3:44.9 -> "La-la-la-la-la"
#   3:44.9 - 3:49.5 -> "La-la-la-la-la"
#   3:49.5 - 3:55.1 -> "La-la-la-la..."
#   3:55.1 - 4:02.5 -> "La..."
OUTRO_LYRIC_CYCLE_SECONDS = 38.5
OUTRO_LYRICS = [
    (0.0,  5.8,  "It's only me and you"),
    (5.8,  8.7,  "•  •  •"),
    (8.7,  12.8, "La-la-la-la-la"),
    (12.8, 16.8, "La-la-la-la-la"),
    (16.8, 20.9, "La-la-la-la-la-la"),
    (20.9, 25.5, "La-la-la-la-la"),
    (25.5, 31.1, "La-la-la-la..."),
    (31.1, 38.5, "La..."),
]

# Animation timing (seconds)
FPS = 30
BLOOM_TOTAL_DURATION = 19.5  # Full bouquet blooms over ~19.5s, then breathes & sparkles forever

# Romantic "Coming Up Roses" color palette
PALETTE = {
    "bg_center": (42, 16, 26),       # Warm velvety candlelight plum
    "bg_mid": (19, 10, 15),          # Deep burgundy-charcoal
    "bg_edge": (8, 5, 9),            # Midnight obsidian
    "gold_accent": (236, 206, 152),  # Soft champagne gold
    "gold_bright": (255, 236, 195),
    "text_primary": (250, 238, 232),
    "text_muted": (198, 166, 168),
    "lyric_glow": (255, 214, 224),
    # Florist wrapping paper (Korean luxury layered kraft + cream tissue)
    "kraft_light": (222, 196, 174),
    "kraft_mid": (196, 165, 141),
    "kraft_dark": (148, 117, 96),
    "kraft_shadow": (94, 69, 55),
    "tissue_light": (249, 238, 232),
    "tissue_mid": (235, 215, 206),
    "tissue_shadow": (200, 174, 164),
    # Satin ribbon (deep romantic velvet crimson-rose with champagne sheen)
    "ribbon_base": (148, 22, 46),
    "ribbon_mid": (192, 38, 66),
    "ribbon_light": (236, 98, 122),
    "ribbon_highlight": (255, 184, 196),
    "ribbon_shadow": (84, 10, 24),
}

# Rose shade palettes: (core_dark, base_shadow, midtone, outer_bright, rim_highlight)
ROSE_THEMES = {
    "velvet_crimson": (
        (46, 3, 14),
        (108, 10, 32),
        (178, 22, 54),
        (224, 52, 84),
        (255, 142, 162),
    ),
    "deep_ruby": (
        (36, 2, 12),
        (88, 8, 28),
        (150, 16, 46),
        (198, 38, 68),
        (246, 118, 140),
    ),
    "scarlet_rose": (
        (56, 6, 16),
        (132, 16, 38),
        (206, 34, 62),
        (242, 76, 98),
        (255, 168, 178),
    ),
    "dusty_rose": (
        (78, 22, 40),
        (142, 54, 78),
        (198, 96, 122),
        (232, 144, 166),
        (255, 208, 220),
    ),
    "soft_blush": (
        (106, 42, 58),
        (172, 88, 108),
        (222, 142, 160),
        (246, 186, 198),
        (255, 232, 238),
    ),
    "champagne_pearl": (
        (124, 84, 72),
        (182, 138, 122),
        (224, 188, 172),
        (246, 222, 210),
        (255, 246, 240),
    ),
}

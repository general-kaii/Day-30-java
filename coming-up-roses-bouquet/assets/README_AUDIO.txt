How to add "Coming Up Roses" by Harry Styles as built-in audio (no YouTube needed):

Option A (Inside the app):
1. Run `python main.py`
2. Press the `O` key to pick your song file (.mp3, .wav, .m4a, .mp4, .ogg, or .flac).
   It automatically saves it into this `assets/` folder and starts playing right at the
   "la-la-la" outro (3:25) — every future run plays it automatically!

Option B (Drag & Drop):
1. Copy your audio file (e.g. `coming_up_roses.mp3` or `.m4a` / `.wav`) into this `assets/` folder.
2. Run `python main.py`.
   - Full song file -> jumps straight to 3:25 (205s) and loops the "la-la-la" outro.
   - Already-trimmed outro clip -> automatically plays from 0:00 and loops cleanly.

Tip: Want to adjust the exact start second for your file version?
Run `python main.py --start 205` or edit `LA_LA_START_SECONDS` in `config.py`.

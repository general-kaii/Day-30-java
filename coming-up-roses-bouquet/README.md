# Coming Up Roses — 3D Spinning True-Color ASCII Flower Bouquet

A real-time **3D spinning true-color ASCII flower bouquet** (matching the viral TikTok 3D ASCII trend!) synced with **"Coming Up Roses" by Harry Styles** starting right at **`3:24`** (*"It's only me and you"* -> *"La-la-la-la-la"*).

## Features

- **Real-Time 3D Spinning True-Color ASCII Bouquet (Default)**:
  - Genuine 3D parametric multi-whorl roses, arched emerald leaves, slender opening stem, and 360° pleated florist cone wrap with satin ribbon bow
  - Dual-tone cinematic lighting (warm rose-gold/crimson key light + cool midnight-indigo shadow/rim glow) rendered with Paul Bourke's dense 70-character ASCII shading ramp and subtle CRT phosphor bloom on pure jet black (`#000000`)
  - Choreographed to your audio: opens with a solo spinning 3D rose during *"It's only me and you"*, then blooms outward into the full spinning 3D bouquet right as *"La-la-la-la-la"* drops in!
- **Two Styles Built In** (press `V` anytime to switch):
  - **3D Spinning ASCII Bouquet** (`default` / `--terminal` for direct ANSI terminal output)
  - **Illustrated Botanical Bouquet** (`--painted`)
- **Synchronized `"La-la-la-la"` Outro Lyrics & Built-In Audio (No Browser Required)**:
  - **Built-In Song File**: Place your copy of `coming_up_roses.mp3` (or `.wav`, `.m4a`, `.mp4`, `.ogg`, `.flac`) inside `assets/` — or press **`O`** inside the running app to select the file once (it automatically saves a copy into `assets/`). Python plays it natively on Windows, jumps straight to `3:25` (`205s`) where *"There's only me and you / La-la-la-la-la..."* starts, and loops that section seamlessly with zero browser windows! *(If you use an already-trimmed outro clip, it automatically plays from `0:00`.)*
  - **Built-In Offline Music-Box Default**: If no song file is in `assets/` yet, the app stays completely offline and plays the built-in dreamy stereo music-box accompaniment without opening YouTube (you can still press `Y` anytime if you want to open the official YouTube track).

## Quick Start

```powershell
cd coming-up-roses-bouquet
python main.py
```

### Useful CLI Options

```powershell
# Run the 3D spinning colored ASCII bouquet directly inside PowerShell / Windows Terminal
python main.py --terminal

# Start in the illustrated painted bouquet style instead of 3D ASCII
python main.py --painted

# Use a specific local audio file and custom start second
python main.py --audio "C:\path\to\coming_up_roses.mp3" --start 204

# Save a high-resolution PNG render of the bouquet
python main.py --save-preview bouquet_preview.png
```

## Keyboard Controls

| Key | Action |
| --- | --- |
| `Space` | Pause / resume animation & music |
| `V` | Switch between **3D Spinning ASCII Bouquet** and **Illustrated Painted Bouquet** |
| `R` | Replay from *"It's only me and you"* (`3:24`) |
| `O` | Pick your *"Coming Up Roses"* audio file (auto-saved into `assets/` for built-in playback) |
| `M` | Mute / unmute in-app audio |
| `S` | Save a high-res PNG screenshot into `screenshots/` |
| `Esc` | Close window |

## Project Structure

```text
coming-up-roses-bouquet/
├── main.py              # CLI entry point
├── config.py            # Color palette, timing, "la-la-la" timestamp & synced outro lyrics
├── bouquet_art.py       # 2x supersampled botanical rose, foliage, paper & silk bow engine
├── animator.py          # Smooth 30-FPS Tkinter presentation, floating particles & lyric HUD
├── audio_player.py      # Native Windows MCI player (local MP3/WAV), YouTube launcher & synth
├── assets/
│   └── README_AUDIO.txt # Drop coming_up_roses.mp3 here for direct in-app playback
└── requirements.txt
```

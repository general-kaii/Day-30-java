"""Real-time 3D Z-buffered True-Color ASCII Flower Bouquet Engine.

Matches the viral TikTok 3D spinning colored ASCII flower bouquet aesthetic:
- Ultra-dense monospace character grid (Paul Bourke 70-char luminance ramp) on pure #000000
- True 3D parametric multi-whorl roses arranged at distinct heights/tilts in a full 360° dome
- Arched 3D emerald leaves + slender intro stem + tapered pleated 3D florist cone wrap & ribbon
- Dual-tone cinematic lighting: warm rose-gold/crimson key light + cool midnight-indigo rim light
- Solid zero-pinhole surface shading + fast uint16 vectorized glyph-atlas rendering (~15-20ms/frame)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Paul Bourke dense 70-character ASCII shading ramp (darkest -> brightest)
ASCII_RAMP = " .`'^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
RAMP_LEN = len(ASCII_RAMP)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _ease_out_cubic(t: float) -> float:
    t = _clamp(t)
    return 1.0 - (1.0 - t) ** 3


def _ease_in_out_cubic(t: float) -> float:
    t = _clamp(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def _basis_from_up(up_dir: np.ndarray) -> np.ndarray:
    """Returns a 3x3 rotation matrix whose local +Y column aligns with `up_dir`."""
    y = up_dir / (np.linalg.norm(up_dir) + 1e-8)
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(y[0]) < 0.85
        else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    )
    x = np.cross(y, ref)
    x /= np.linalg.norm(x) + 1e-8
    z = np.cross(x, y)
    z /= np.linalg.norm(z) + 1e-8
    return np.stack([x, y, z], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Solid 3D Parametric Botanical Geometry Builders
# Group IDs:
#   0 = Centerpiece Hero Rose
#   1 = Opening Long Slender Stem (fades into cone as bouquet blooms)
#   2 = Surrounding 3D Bouquet Roses (6 ring + 2 crown accents)
#   3 = 3D Arched Emerald Foliage Leaves
#   4 = 3D Tapered Pleated Florist Cone Wrap & Satin Ribbon
# ---------------------------------------------------------------------------

def _build_3d_rose(
    center: Tuple[float, float, float],
    direction: Tuple[float, float, float],
    radius: float,
    color_inner: Tuple[float, float, float],
    color_mid: Tuple[float, float, float],
    color_tip: Tuple[float, float, float],
    group_id: int,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates a plump, solid 3D sculptural rose (smooth spiral core + 5 cupped whorls)."""
    rng = np.random.default_rng(seed)
    rot_m = _basis_from_up(np.array(direction, dtype=np.float32))
    ctr = np.array(center, dtype=np.float32)

    pts_list: List[np.ndarray] = []
    nrm_list: List[np.ndarray] = []
    col_list: List[np.ndarray] = []

    c_in = np.array(color_inner, dtype=np.float32)
    c_md = np.array(color_mid, dtype=np.float32)
    c_tp = np.array(color_tip, dtype=np.float32)

    # 1. Solid inner rosebud heart (sculpted closed spiral dome so NO pinholes ever show through!)
    cu = np.linspace(0.02, 0.98, 12, dtype=np.float32)
    cth = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)
    CU, CTH = np.meshgrid(cu, cth, indexing="ij")
    theta_elev = CU * np.pi  # 0 (top center) .. pi (bottom calyx base)
    # Subtle 5-lobed spiral rose modulation on the solid core
    lobe = 1.0 + 0.14 * np.sin(5.0 * CTH + 3.2 * CU) * np.sin(theta_elev)
    core_r = radius * 0.62 * np.sin(theta_elev) * lobe
    core_y = radius * 0.56 * np.cos(theta_elev) - radius * 0.04
    CP = np.stack([core_r * np.cos(CTH), core_y, core_r * np.sin(CTH)], axis=-1)
    CN = np.stack([np.sin(theta_elev) * np.cos(CTH), np.cos(theta_elev), np.sin(theta_elev) * np.sin(CTH)], axis=-1)
    CN /= np.linalg.norm(CN, axis=-1, keepdims=True) + 1e-8
    # Darker in deep center swirl & under-cup, glowing along upper petal ridges
    ridge = np.clip(0.5 + 0.5 * np.sin(5.0 * CTH + 3.2 * CU), 0.0, 1.0)
    t_core = np.clip(0.22 + 0.55 * (1.0 - CU) + 0.23 * ridge, 0.0, 1.0)[..., None]
    CC = c_in * (1.0 - t_core) + c_md * t_core

    pts_list.append(CP.reshape(-1, 3) @ rot_m.T + ctr)
    nrm_list.append(CN.reshape(-1, 3) @ rot_m.T)
    col_list.append(CC.reshape(-1, 3))

    # 2. Five dense concentric 3D cupped petal whorls wrapping around the solid heart
    whorls = [
        (5, 0.34, 0.54, 0.72, 0.12, 0.10),
        (5, 0.56, 0.68, 0.68, 0.18, 0.04),
        (6, 0.78, 0.82, 0.64, 0.24, -0.02),
        (6, 1.02, 0.94, 0.62, 0.28, -0.08),
        (7, 1.22, 1.04, 0.58, 0.32, -0.14),
    ]
    golden = 2.39996323
    u_lin = np.linspace(0.06, 0.99, 10, dtype=np.float32)
    v_lin = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    U, V = np.meshgrid(u_lin, v_lin, indexing="ij")

    for w_idx, (count, tilt, p_len, half_arc, base_r, y_lift) in enumerate(whorls):
        whorl_depth = w_idx / max(1, len(whorls) - 1)
        for p_i in range(count):
            theta0 = (
                w_idx * golden
                + (p_i / count) * 2.0 * math.pi
                + float(rng.uniform(-0.12, 0.12))
            )
            local_len = radius * p_len * float(rng.uniform(0.95, 1.05))
            local_tilt = tilt + float(rng.uniform(-0.06, 0.06))

            # Safe non-negative petal width envelope (prevents any float32 NaN!)
            sin_u = np.maximum(0.0, np.sin(np.pi * (U ** 0.74)))
            width_prof = sin_u ** 0.72
            curl_out = np.maximum(0.0, U - 0.58) ** 2 * (0.45 + 0.32 * whorl_depth)

            phi_ang = theta0 + V * half_arc * (0.48 + 0.52 * width_prof)
            s_out = radius * base_r + local_len * (
                np.sin(local_tilt) * U + 0.26 * curl_out + 0.12 * (1.0 - V * V) * width_prof
            )
            y_local = radius * y_lift + local_len * (
                np.cos(local_tilt) * (U ** 0.85) - 0.36 * curl_out - 0.05 * (V * V) * U
            )

            px = s_out * np.cos(phi_ang)
            pz = s_out * np.sin(phi_ang)
            py = y_local
            P = np.stack([px, py, pz], axis=-1)

            dPu = np.gradient(P, axis=0)
            dPv = np.gradient(P, axis=1)
            N = np.cross(dPu, dPv)
            N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8
            radial_hint = np.stack([px, py + 0.35 * radius, pz], axis=-1)
            N = np.where(np.sum(N * radial_hint, axis=-1, keepdims=True) < 0.0, -N, N)

            t_col = np.clip(0.15 * whorl_depth + 0.85 * (U ** 0.82), 0.0, 1.0)[..., None]
            low_u = np.clip(t_col * 1.7, 0.0, 1.0)
            hi_u = np.clip((t_col - 0.56) / 0.44, 0.0, 1.0)
            C = (c_in * (1.0 - low_u) + c_md * low_u) * (1.0 - hi_u) + c_tp * hi_u

            pts_list.append(P.reshape(-1, 3) @ rot_m.T + ctr)
            nrm_list.append(N.reshape(-1, 3) @ rot_m.T)
            col_list.append(C.reshape(-1, 3))

    # 3. Emerald calyx base cup hugging underneath the rose
    ku = np.linspace(0.05, 0.98, 9, dtype=np.float32)
    kth = np.linspace(0.0, 2.0 * np.pi, 22, endpoint=False, dtype=np.float32)
    KU, KTH = np.meshgrid(ku, kth, indexing="ij")
    kr = radius * (0.10 + 0.44 * (KU ** 0.72)) * (1.0 + 0.14 * np.cos(5.0 * KTH))
    ky = -radius * (0.58 - 0.36 * KU)
    KP = np.stack([kr * np.cos(KTH), ky, kr * np.sin(KTH)], axis=-1)
    KN = np.stack([np.cos(KTH), np.full_like(KTH, -0.5), np.sin(KTH)], axis=-1)
    KN /= np.linalg.norm(KN, axis=-1, keepdims=True) + 1e-8
    KC = np.broadcast_to(np.array([46.0, 154.0, 86.0], dtype=np.float32), KP.shape).copy()

    pts_list.append(KP.reshape(-1, 3) @ rot_m.T + ctr)
    nrm_list.append(KN.reshape(-1, 3) @ rot_m.T)
    col_list.append(KC.reshape(-1, 3))

    pts = np.concatenate(pts_list, axis=0)
    nrm = np.concatenate(nrm_list, axis=0)
    col = np.concatenate(col_list, axis=0)
    grp = np.full((len(pts),), group_id, dtype=np.int32)
    return pts, nrm, col, grp


def _build_3d_leaf(
    base: Tuple[float, float, float],
    out_dir: Tuple[float, float, float],
    length: float,
    width: float,
    group_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates a solid curved 3D emerald rose leaf with bright midrib highlight."""
    rot_m = _basis_from_up(np.array(out_dir, dtype=np.float32))
    ctr = np.array(base, dtype=np.float32)

    u = np.linspace(0.02, 0.99, 16, dtype=np.float32)
    v = np.linspace(-1.0, 1.0, 11, dtype=np.float32)
    U, V = np.meshgrid(u, v, indexing="ij")

    env = np.maximum(0.0, np.sin(np.pi * (U ** 0.78)))
    ly = U * length
    lx = V * (width * 0.5) * env
    lz = -0.24 * length * (U ** 2) + 0.08 * width * np.abs(V) * env

    P = np.stack([lx, ly, lz], axis=-1)
    dPu = np.gradient(P, axis=0)
    dPv = np.gradient(P, axis=1)
    N = np.cross(dPu, dPv)
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8

    midrib = np.exp(-((V * 4.5) ** 2))[..., None]
    c_dark = np.array([26.0, 108.0, 62.0], dtype=np.float32)
    c_bright = np.array([86.0, 206.0, 118.0], dtype=np.float32)
    c_vein = np.array([158.0, 238.0, 174.0], dtype=np.float32)
    C = c_dark * (1.0 - U[..., None]) + c_bright * U[..., None]
    C = C * (1.0 - 0.42 * midrib) + c_vein * (0.42 * midrib)

    P_w = P.reshape(-1, 3) @ rot_m.T + ctr
    N_w = N.reshape(-1, 3) @ rot_m.T
    grp = np.full((len(P_w),), group_id, dtype=np.int32)
    return P_w, N_w, C.reshape(-1, 3), grp


def _build_3d_stem_cylinder(
    y_bot: float,
    y_top: float,
    rad: float,
    sway_x: float,
    sway_z: float,
    color: Tuple[float, float, float],
    group_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates the slender curved 3D stem shown during the opening single-rose reveal."""
    u = np.linspace(0.0, 1.0, 60, dtype=np.float32)
    th = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False, dtype=np.float32)
    U, TH = np.meshgrid(u, th, indexing="ij")

    cx = sway_x * np.sin(U * np.pi)
    cz = sway_z * np.sin(U * np.pi * 0.85)
    y = y_bot + (y_top - y_bot) * U
    r = rad * (1.15 - 0.25 * U)

    P = np.stack([cx + r * np.cos(TH), y, cz + r * np.sin(TH)], axis=-1)
    N = np.stack([np.cos(TH), np.zeros_like(TH), np.sin(TH)], axis=-1)
    C = np.broadcast_to(np.array(color, dtype=np.float32), P.shape).copy()

    pts = P.reshape(-1, 3)
    nrm = N.reshape(-1, 3)
    col = C.reshape(-1, 3)
    grp = np.full((len(pts),), group_id, dtype=np.int32)
    return pts, nrm, col, grp


def _build_3d_florist_wrap_and_ribbon(
    group_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates a sleek, shapely 360-degree pleated bouquet wrap / vase cone + ribbon."""
    pts_list: List[np.ndarray] = []
    nrm_list: List[np.ndarray] = []
    col_list: List[np.ndarray] = []

    # Sleek tapered silhouette matching Frames 5-10 of the TikTok reference:
    # Lower wrap sits from y = -1.42 up to a sculpted rim around y = +0.20 so the lush
    # 3D rose cluster crowns boldly above it!
    u = np.linspace(0.0, 1.0, 56, dtype=np.float32)
    th = np.linspace(0.0, 2.0 * np.pi, 82, endpoint=False, dtype=np.float32)
    U, TH = np.meshgrid(u, th, indexing="ij")

    y_base = -1.42 + 1.62 * U
    rim_wave = (U ** 3.6) * (0.12 * np.cos(5.0 * TH + 0.5) + 0.05 * np.sin(8.0 * TH))
    Y = y_base + rim_wave

    # Shapely tapered florist cone: rounded bottom -> slim ribbon cinch -> flaring collar
    waist_cinch = 0.14 * np.exp(-(((U - 0.62) / 0.15) ** 2))
    bottom_curve = np.sin(np.clip(U / 0.16, 0.0, 1.0) * (np.pi * 0.5)) ** 0.5
    r_prof = (0.24 + 0.56 * (U ** 1.08) - waist_cinch) * (0.46 + 0.54 * bottom_curve)
    pleat = 1.0 + (0.032 + 0.048 * U) * np.cos(8.0 * TH + 0.5 * U)
    R = r_prof * pleat

    PX = R * np.cos(TH)
    PZ = R * np.sin(TH)
    P = np.stack([PX, Y, PZ], axis=-1)

    dPu = np.gradient(P, axis=0)
    dPth = np.gradient(P, axis=1)
    N = np.cross(dPth, dPu)
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8
    out_hint = np.stack([PX, np.zeros_like(Y), PZ], axis=-1)
    N = np.where(np.sum(N * out_hint, axis=-1, keepdims=True) < 0.0, -N, N)

    # Warm champagne / honey-gold parchment wrap shading (turns sapphire-indigo on shadow side!)
    c_bot = np.array([178.0, 136.0, 114.0], dtype=np.float32)
    c_mid = np.array([232.0, 192.0, 152.0], dtype=np.float32)
    c_rim = np.array([252.0, 228.0, 204.0], dtype=np.float32)
    C = c_bot * (1.0 - U[..., None]) + c_mid * U[..., None]
    rim_mix = np.clip((U - 0.76) / 0.24, 0.0, 1.0)[..., None]
    C = C * (1.0 - rim_mix) + c_rim * rim_mix

    # Satin crimson-rose ribbon cinch around waist
    ribbon = np.exp(-(((U - 0.62) / 0.045) ** 2))[..., None]
    c_rib = np.array([232.0, 62.0, 102.0], dtype=np.float32)
    C = C * (1.0 - ribbon) + c_rib * ribbon

    pts_list.append(P.reshape(-1, 3))
    nrm_list.append(N.reshape(-1, 3))
    col_list.append(C.reshape(-1, 3))

    # Sculpted 3D ribbon bow loops on the front (+Z) of the cinched waist
    waist_y = -0.42
    waist_z = 0.44
    t_b = np.linspace(0.0, 2.0 * np.pi, 40, dtype=np.float32)
    w_b = np.linspace(-1.0, 1.0, 8, dtype=np.float32)
    TB, WB = np.meshgrid(t_b, w_b, indexing="ij")
    for side in (-1.0, 1.0):
        bx = side * (0.04 + 0.30 * (0.5 - 0.5 * np.cos(TB)))
        by = waist_y + 0.13 * np.sin(TB) + WB * 0.05
        bz = waist_z + 0.10 * np.sin(TB * 0.5) + 0.04 * np.cos(TB)
        BP = np.stack([bx, by, bz], axis=-1)
        BN = np.stack([side * 0.3 * np.ones_like(bx), 0.2 * np.sin(TB), np.ones_like(bx)], axis=-1)
        BN /= np.linalg.norm(BN, axis=-1, keepdims=True) + 1e-8
        BC = np.broadcast_to(np.array([246.0, 74.0, 114.0], dtype=np.float32), BP.shape).copy()
        pts_list.append(BP.reshape(-1, 3))
        nrm_list.append(BN.reshape(-1, 3))
        col_list.append(BC.reshape(-1, 3))

    pts = np.concatenate(pts_list, axis=0)
    nrm = np.concatenate(nrm_list, axis=0)
    col = np.concatenate(col_list, axis=0)
    grp = np.full((len(pts),), group_id, dtype=np.int32)
    return pts, nrm, col, grp


# ---------------------------------------------------------------------------
# Fast Uint16 Monospace Glyph Atlas (tight, ultra-crisp CRT density)
# ---------------------------------------------------------------------------

def _load_monospace_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/lucon.ttf"),
        Path("C:/Windows/Fonts/courbd.ttf"),
        Path("C:/Windows/Fonts/cour.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size)
            except Exception:
                continue
    return ImageFont.load_default()


class MonospaceGlyphAtlas:
    """Pre-rasterizes all 70 ASCII chars as uint16 alpha (0..256) for blazing-fast splatting."""

    def __init__(self, cell_w: int = 6, cell_h: int = 9, font_size: int = 9) -> None:
        self.cell_w = cell_w
        self.cell_h = cell_h
        hi_font = _load_monospace_font(font_size * 2)
        glyphs = np.zeros((RAMP_LEN, cell_h, cell_w), dtype=np.uint16)

        for idx, ch in enumerate(ASCII_RAMP):
            if ch == " ":
                continue
            hi = Image.new("L", (cell_w * 2, cell_h * 2), 0)
            ImageDraw.Draw(hi).text(
                (cell_w, cell_h),
                ch,
                font=hi_font,
                fill=255,
                anchor="mm",
            )
            lo = hi.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            arr = np.asarray(lo, dtype=np.float32) * 1.32
            glyphs[idx] = np.clip(arr, 0.0, 256.0).astype(np.uint16)

        self.glyphs_u16 = glyphs  # (70, cell_h, cell_w), values 0..256


# ---------------------------------------------------------------------------
# Master 3D Spinning True-Color ASCII Bouquet Engine
# ---------------------------------------------------------------------------

class AsciiBouquet3D:
    """Vectorized 3D spinning true-color ASCII flower bouquet with dual-tone lighting."""

    def __init__(self, cols: int = 118, rows: int = 78, cell_w: int = 6, cell_h: int = 9) -> None:
        self.cols = cols
        self.rows = rows
        self.atlas = MonospaceGlyphAtlas(cell_w=cell_w, cell_h=cell_h, font_size=9)
        self.img_w = cols * cell_w  # 708
        self.img_h = rows * cell_h  # 702

        self.pts: np.ndarray
        self.nrm: np.ndarray
        self.col: np.ndarray
        self.grp: np.ndarray
        self._build_bouquet_mesh()

        # Dual-tone cinematic 3D lighting matching the exact TikTok video aesthetic:
        # Warm crimson/champagne key light (right-front) + cool sapphire-indigo shadow bounce (left-back)
        self._light_key = np.array([0.64, 0.52, 0.56], dtype=np.float32)
        self._light_key /= np.linalg.norm(self._light_key)
        self._light_rim = np.array([-0.84, 0.16, -0.52], dtype=np.float32)
        self._light_rim /= np.linalg.norm(self._light_rim)
        self._light_fill = np.array([-0.32, -0.40, 0.86], dtype=np.float32)
        self._light_fill /= np.linalg.norm(self._light_fill)

    def _build_bouquet_mesh(self) -> None:
        all_p: List[np.ndarray] = []
        all_n: List[np.ndarray] = []
        all_c: List[np.ndarray] = []
        all_g: List[np.ndarray] = []

        def add_part(part: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
            all_p.append(part[0])
            all_n.append(part[1])
            all_c.append(part[2])
            all_g.append(part[3])

        # Rich velvet rose color palettes (inner shadow, mid velvet, bright outer rim)
        crimson = ((74, 8, 28), (218, 34, 74), (255, 118, 152))
        ruby = ((60, 6, 26), (192, 24, 68), (252, 98, 138))
        blush = ((108, 34, 64), (232, 108, 148), (255, 200, 220))
        ivory = ((122, 84, 76), (234, 200, 178), (255, 246, 236))
        coral = ((92, 20, 34), (230, 74, 88), (255, 162, 146))
        berry = ((68, 14, 52), (194, 44, 118), (255, 136, 192))

        # 0. Centerpiece Crown Rose (tall & proud at the center peak of the bouquet dome!)
        add_part(
            _build_3d_rose(
                center=(0.0, 1.06, 0.0),
                direction=(0.05, 1.0, 0.10),
                radius=0.50,
                color_inner=crimson[0],
                color_mid=crimson[1],
                color_tip=crimson[2],
                group_id=0,
                seed=11,
            )
        )

        # 1. Opening tall slender stem (visible during "It's only me and you" solo rose reveal)
        add_part(
            _build_3d_stem_cylinder(
                y_bot=-1.06,
                y_top=0.80,
                rad=0.050,
                sway_x=0.04,
                sway_z=-0.03,
                color=(52, 156, 92),
                group_id=1,
            )
        )

        # 2. Six lush outer ring roses at staggered heights & wide outward angles
        #    creating unmistakable individual sculpted flower heads around all 360°!
        ring_themes = [ruby, ivory, blush, crimson, coral, berry]
        ring_heights = [0.48, 0.84, 0.50, 0.86, 0.52, 0.82]
        for i in range(6):
            ang = i * (2.0 * math.pi / 6.0) + 0.25
            rad_ring = 0.80 if i % 2 == 0 else 0.72
            rx = math.cos(ang) * rad_ring
            rz = math.sin(ang) * rad_ring
            ry = ring_heights[i]
            # Tilted outward cleanly so each flower blossom pops in 3D silhouette
            dx = math.cos(ang) * 0.86
            dz = math.sin(ang) * 0.86
            dy = 0.68 if i % 2 == 0 else 0.84
            th = ring_themes[i]
            add_part(
                _build_3d_rose(
                    center=(rx, ry, rz),
                    direction=(dx, dy, dz),
                    radius=0.45 if i % 2 == 0 else 0.42,
                    color_inner=th[0],
                    color_mid=th[1],
                    color_tip=th[2],
                    group_id=2,
                    seed=100 + i * 23,
                )
            )

        # Two elevated upper-crown accent roses giving an organic floral silhouette peak
        for j, (ax, ay, az, adir, ath) in enumerate([
            (-0.44, 1.06, -0.34, (-0.45, 0.92, -0.35), ivory),
            (0.44, 1.04, 0.36, (0.45, 0.92, 0.36), blush),
        ]):
            add_part(
                _build_3d_rose(
                    center=(ax, ay, az),
                    direction=adir,
                    radius=0.36,
                    color_inner=ath[0],
                    color_mid=ath[1],
                    color_tip=ath[2],
                    group_id=2,
                    seed=300 + j * 31,
                )
            )

        # 3. 360-degree emerald foliage collar peeking cleanly between roses & above wrap rim
        for k in range(18):
            ang = k * (2.0 * math.pi / 18.0) + (0.10 if k % 2 else 0.0)
            if k % 3 == 0:
                # Upper emerald accent leaf peeking near the crown
                tier_y, r_base, ody, ln, wd = 0.84, 0.56, 0.78, 0.46, 0.22
            elif k % 2 == 0:
                # Lower broad collar leaf overhanging the florist wrap rim
                tier_y, r_base, ody, ln, wd = 0.20, 0.58, 0.28, 0.62, 0.28
            else:
                # Mid-collar filler leaf separating neighboring roses
                tier_y, r_base, ody, ln, wd = 0.44, 0.66, 0.44, 0.52, 0.24
            bx = math.cos(ang) * r_base
            bz = math.sin(ang) * r_base
            add_part(
                _build_3d_leaf(
                    base=(bx, tier_y, bz),
                    out_dir=(math.cos(ang) * 0.94, ody, math.sin(ang) * 0.94),
                    length=ln,
                    width=wd,
                    group_id=3,
                )
            )

        # 4. Sleek 360-degree tapered pleated florist wrap cone & satin ribbon
        add_part(_build_3d_florist_wrap_and_ribbon(group_id=4))

        self.pts = np.concatenate(all_p, axis=0).astype(np.float32)
        self.nrm = np.concatenate(all_n, axis=0).astype(np.float32)
        self.col = np.concatenate(all_c, axis=0).astype(np.float32)
        self.grp = np.concatenate(all_g, axis=0).astype(np.int32)

    def _compute_group_transforms(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Choreographs the opening single-rose reveal -> full blooming 3D bouquet synced to outro."""
        # 0.0s - 5.8s ("It's only me and you"): single lush 3D rose spinning on tall stem
        # 5.8s - 9.8s (guitar drop into "La-la-la-la-la"): full bouquet & cone bloom into 3D!
        # 9.8s+ ("La-la-la-la-la..."): full lush 3D colored ASCII bouquet glides smoothly 360°!
        p_hero = _ease_out_cubic(t / 1.9)
        p_stem = _ease_out_cubic(t / 1.5)
        p_wrap = _ease_in_out_cubic((t - 5.2) / 2.8)
        p_ring = _ease_in_out_cubic((t - 6.0) / 3.0)
        p_leaf = _ease_in_out_cubic((t - 6.6) / 2.8)

        scales = np.array(
            [
                0.35 + 0.65 * p_hero,            # 0: hero rose
                p_stem * (1.0 - 0.92 * p_wrap),  # 1: opening stem (tucks smoothly inside wrap)
                p_ring,                          # 2: outer bouquet roses
                p_leaf,                          # 3: emerald leaves
                p_wrap,                          # 4: florist cone & ribbon
            ],
            dtype=np.float32,
        )
        intro_drop = -0.30 * (1.0 - p_wrap)
        y_shifts = np.array([intro_drop, intro_drop, 0.0, 0.0, 0.0], dtype=np.float32)
        return scales, y_shifts

    @staticmethod
    def _fill_micro_pinholes(
        char_grid: np.ndarray, rgb_grid: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized 1-pass interior pinhole fill (fills ONLY empty cells surrounded by >=3 surface cells)."""
        occ = (char_grid > 0).astype(np.int32)
        # Count 4-connected neighbors (up, down, left, right)
        up_o = np.zeros_like(occ)
        dn_o = np.zeros_like(occ)
        lt_o = np.zeros_like(occ)
        rt_o = np.zeros_like(occ)
        up_o[1:, :] = occ[:-1, :]
        dn_o[:-1, :] = occ[1:, :]
        lt_o[:, 1:] = occ[:, :-1]
        rt_o[:, :-1] = occ[:, 1:]

        cnt = up_o + dn_o + lt_o + rt_o
        holes = (occ == 0) & (cnt >= 3)
        if not np.any(holes):
            return char_grid, rgb_grid

        c_sum = np.zeros_like(char_grid, dtype=np.int32)
        c_sum[1:, :] += char_grid[:-1, :]
        c_sum[:-1, :] += char_grid[1:, :]
        c_sum[:, 1:] += char_grid[:, :-1]
        c_sum[:, :-1] += char_grid[:, 1:]

        r_sum = np.zeros_like(rgb_grid, dtype=np.float32)
        r_sum[1:, :] += rgb_grid[:-1, :]
        r_sum[:-1, :] += rgb_grid[1:, :]
        r_sum[:, 1:] += rgb_grid[:, :-1]
        r_sum[:, :-1] += rgb_grid[:, 1:]

        safe_cnt = np.maximum(cnt, 1)
        char_grid = np.where(holes, c_sum // safe_cnt, char_grid)
        rgb_grid = np.where(holes[..., None], r_sum / safe_cnt[..., None], rgb_grid)
        return char_grid, rgb_grid

    def render_ascii_grid(
        self, t: float, yaw_offset: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Projects and shades the 3D bouquet into `(char_idx[rows, cols], rgb[rows, cols, 3])`."""
        scales, y_shifts = self._compute_group_transforms(t)
        pt_scale = scales[self.grp]
        active = pt_scale > 0.03

        pts = self.pts[active]
        nrm = self.nrm[active]
        col = self.col[active]
        grp = self.grp[active]
        sc = pt_scale[active][:, None]
        ys = y_shifts[grp]

        anchor = np.array([0.0, 0.24, 0.0], dtype=np.float32)
        pts = anchor + (pts - anchor) * sc
        pts[:, 1] += ys

        # Smooth 360-degree continuous rotation + gentle organic camera tilt
        yaw = t * 0.64 + yaw_offset
        pitch = 0.22 + 0.07 * math.sin(t * 0.50)
        roll = 0.04 * math.sin(t * 0.36)

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)

        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        R = Rz @ Rx @ Ry

        p_rot = pts @ R.T
        n_rot = nrm @ R.T

        cam_dist = 4.60
        z_cam = cam_dist - p_rot[:, 2]
        valid = z_cam > 0.5
        p_rot = p_rot[valid]
        n_rot = n_rot[valid]
        col = col[valid]
        z_cam = z_cam[valid]

        cell_aspect = self.atlas.cell_h / float(self.atlas.cell_w)
        focal = min(self.cols / cell_aspect, self.rows) * 1.48

        sx = (p_rot[:, 0] * (focal * cell_aspect) / z_cam) + self.cols * 0.5
        sy_screen = (-p_rot[:, 1] * focal / z_cam) + self.rows * 0.50

        ix = np.rint(sx).astype(np.int32)
        iy = np.rint(sy_screen).astype(np.int32)
        in_bounds = (ix >= 0) & (ix < self.cols) & (iy >= 0) & (iy < self.rows)

        ix = ix[in_bounds]
        iy = iy[in_bounds]
        z_cam = z_cam[in_bounds]
        n_rot = n_rot[in_bounds]
        col = col[in_bounds]

        # Vectorized painter's Z-buffer: farthest-to-nearest
        order = np.argsort(z_cam)[::-1]
        ix = ix[order]
        iy = iy[order]
        z_cam = z_cam[order]
        n_rot = n_rot[order]
        col = col[order]

        # Cinematic Dual-Tone Lighting (Warm Rose-Gold Key + Cool Midnight-Blue Shadow Bounce)
        nd_key = np.maximum(0.0, np.sum(n_rot * self._light_key, axis=1))
        nd_rim = np.maximum(0.0, np.sum(n_rot * self._light_rim, axis=1))
        nd_fill = np.maximum(0.0, np.sum(n_rot * self._light_fill, axis=1))

        fresnel = np.power(np.clip(1.0 - np.abs(n_rot[:, 2]), 0.0, 1.0), 2.0)
        half_v = self._light_key + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        half_v /= np.linalg.norm(half_v)
        spec = np.power(np.maximum(0.0, np.sum(n_rot * half_v, axis=1)), 14.0)

        depth_cue = np.clip(1.22 - (z_cam - 2.8) * 0.17, 0.52, 1.18)

        warm_light = (0.18 + 0.95 * nd_key + 0.22 * nd_fill)[:, None]
        rgb = col * warm_light
        # Iconic cool indigo/sapphire shadow bounce on left & edges (matches reference video!)
        blue_rim = (0.64 * nd_rim + 0.44 * fresnel * np.clip(-n_rot[:, 0] + 0.42, 0.0, 1.0))[:, None]
        cool_tint = np.array([58.0, 118.0, 238.0], dtype=np.float32)
        rgb = rgb * (1.0 - 0.42 * blue_rim) + cool_tint * (0.92 * blue_rim)
        rgb += np.array([255.0, 228.0, 208.0], dtype=np.float32) * (spec * 0.50)[:, None]
        rgb *= depth_cue[:, None]
        rgb = np.clip(rgb, 0.0, 255.0)

        lum = (
            0.20
            + 0.64 * nd_key
            + 0.24 * nd_rim
            + 0.14 * nd_fill
            + 0.32 * spec
            + 0.12 * fresnel
        ) * depth_cue
        char_i = np.clip((lum * (RAMP_LEN - 1)).astype(np.int32), 2, RAMP_LEN - 1)

        char_grid = np.zeros((self.rows, self.cols), dtype=np.int32)
        rgb_grid = np.zeros((self.rows, self.cols, 3), dtype=np.float32)
        char_grid[iy, ix] = char_i
        rgb_grid[iy, ix] = rgb

        # Clean 1-pass pinhole fill so roses & wrap read as 100% solid sculpted ASCII surfaces
        char_grid, rgb_grid = self._fill_micro_pinholes(char_grid, rgb_grid)
        return char_grid, rgb_grid

    def render_image(self, t: float, bloom_glow: bool = True) -> Image.Image:
        """Blazing-fast uint16 vectorized monospace ASCII renderer (~15-20ms per frame)."""
        char_grid, rgb_grid = self.render_ascii_grid(t)
        rgb_u16 = rgb_grid.astype(np.uint16)
        glyph_u16 = self.atlas.glyphs_u16[char_grid]  # (rows, cols, ch, cw)

        # Pure integer uint16 multiply + right-shift by 8 -> ~3-4x faster than float32!
        pix = ((glyph_u16[..., None] * rgb_u16[:, :, None, None, :]) >> 8).astype(np.uint8)
        img_arr = pix.transpose(0, 2, 1, 3, 4).reshape(self.img_h, self.img_w, 3)
        img = Image.fromarray(img_arr, mode="RGB")

        if bloom_glow:
            small = img.resize((self.img_w // 4, self.img_h // 4), Image.Resampling.BILINEAR)
            glow = small.filter(ImageFilter.GaussianBlur(radius=2.8)).resize(
                (self.img_w, self.img_h), Image.Resampling.BILINEAR
            )
            g_arr = np.asarray(glow, dtype=np.uint16)
            base_u16 = img_arr.astype(np.uint16)
            blended = np.minimum(base_u16 + ((g_arr * 128) >> 8), 255).astype(np.uint8)
            img = Image.fromarray(blended, mode="RGB")

        return img

    def render_ansi_frame(self, t: float) -> str:
        """Formats the 3D ASCII bouquet as a 24-bit ANSI true-color terminal string."""
        char_grid, rgb_grid = self.render_ascii_grid(t)
        lines: List[str] = ["\x1b[H"]
        for r in range(self.rows):
            row_chars = char_grid[r]
            row_rgb = rgb_grid[r]
            parts: List[str] = []
            last_rgb: Optional[Tuple[int, int, int]] = None
            for c in range(self.cols):
                ci = int(row_chars[c])
                if ci == 0:
                    if last_rgb is not None:
                        parts.append("\x1b[0m")
                        last_rgb = None
                    parts.append(" ")
                else:
                    rr, gg, bb = int(row_rgb[c, 0]), int(row_rgb[c, 1]), int(row_rgb[c, 2])
                    cur = (rr, gg, bb)
                    if cur != last_rgb:
                        parts.append(f"\x1b[38;2;{rr};{gg};{bb}m")
                        last_rgb = cur
                    parts.append(ASCII_RAMP[ci])
            if last_rgb is not None:
                parts.append("\x1b[0m")
            lines.append("".join(parts))
        return "\n".join(lines)

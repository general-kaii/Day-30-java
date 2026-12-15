"""High-detail botanical rendering engine for the Coming Up Roses flower bouquet.

Uses 2x supersampled Pillow + NumPy shading to render:
- Velvet candlelit vignette backdrop with soft cinematic bokeh
- Multi-layered Korean florist kraft & translucent cream tissue wrapping paper
- Gracefully curved botanical stems, arching eucalyptus sprays, and veined rose leaves
- 11 multi-whorl painterly spiral roses + 4 rosebuds with calyx sepals (per-petal
  velvet gradients, rim-light highlights, and soft ambient-occlusion shadows)
- Delicate gypsophila (baby's breath) star clusters
- Sculpted front wrap cone and luminous satin silk ribbon bow with flowing tails

Every botanical element exposes progressive bloom interpolation (`progress in [0, 1]`)
and clean bounding-box supersampled sprites for buttery-smooth real-time animation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import PALETTE, ROSE_THEMES, SUPERSAMPLE, WINDOW_HEIGHT, WINDOW_WIDTH


# ---------------------------------------------------------------------------
# Easing & math helpers
# ---------------------------------------------------------------------------

def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t: float, overshoot: float = 1.15) -> float:
    t = clamp(t)
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + overshoot * ((t - 1.0) ** 2)


def ease_in_out_sine(t: float) -> float:
    t = clamp(t)
    return -(math.cos(math.pi * t) - 1.0) / 2.0


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(
    c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float
) -> Tuple[int, int, int]:
    t = clamp(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    u = 1.0 - t
    tt = t * t
    uu = u * u
    uuu = uu * u
    ttt = tt * t
    x = uuu * p0[0] + 3 * uu * t * p1[0] + 3 * u * tt * p2[0] + ttt * p3[0]
    y = uuu * p0[1] + 3 * uu * t * p1[1] + 3 * u * tt * p2[1] + ttt * p3[1]
    return (x, y)


def sample_cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    steps: int = 24,
    t_max: float = 1.0,
) -> List[Tuple[float, float]]:
    t_max = clamp(t_max)
    if t_max <= 0.0:
        return [p0]
    n = max(2, int(round(steps * t_max)))
    return [cubic_bezier(p0, p1, p2, p3, (i / n) * t_max) for i in range(n + 1)]


def rotate_point(
    px: float, py: float, cx: float, cy: float, angle: float
) -> Tuple[float, float]:
    ca = math.cos(angle)
    sa = math.sin(angle)
    dx = px - cx
    dy = py - cy
    return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)


def scale_points(
    pts: Sequence[Tuple[float, float]],
    origin: Tuple[float, float],
    sx: float,
    sy: Optional[float] = None,
    angle: float = 0.0,
) -> List[Tuple[float, float]]:
    if sy is None:
        sy = sx
    ox, oy = origin
    ca = math.cos(angle)
    sa = math.sin(angle)
    out = []
    for x, y in pts:
        dx = (x - ox) * sx
        dy = (y - oy) * sy
        out.append((ox + dx * ca - dy * sa, oy + dx * sa + dy * ca))
    return out


# ---------------------------------------------------------------------------
# Fast NumPy + Pillow gradient & supersampled polygon utilities
# ---------------------------------------------------------------------------

def render_gradient_polygon(
    target: Image.Image,
    points: Sequence[Tuple[float, float]],
    grad_start: Tuple[float, float],
    grad_end: Tuple[float, float],
    stops: Sequence[Tuple[float, Tuple[int, int, int]]],
    alpha: int = 255,
    outline: Optional[Tuple[int, int, int, int]] = None,
    outline_width: float = 1.0,
    shadow_offset: Optional[Tuple[float, float]] = None,
    shadow_blur: float = 0.0,
    shadow_alpha: int = 90,
    shadow_color: Tuple[int, int, int] = (14, 4, 8),
    ss: int = SUPERSAMPLE,
    vein_strength: float = 0.0,
    vein_origin: Optional[Tuple[float, float]] = None,
) -> None:
    """Draws an anti-aliased multi-stop gradient polygon onto an RGBA target image.

    Renders locally on a tight bounding box at `ss`x supersampling and downsamples
    with LANCZOS so edges are razor-smooth and fast (~1-2ms per polygon).
    """
    if len(points) < 3 or alpha <= 0:
        return

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    pad = int(math.ceil(max(6.0, shadow_blur * 2.5 + outline_width + 4.0)))
    if shadow_offset:
        pad += int(math.ceil(max(abs(shadow_offset[0]), abs(shadow_offset[1]))))

    x0 = max(0, int(math.floor(min(xs))) - pad)
    y0 = max(0, int(math.floor(min(ys))) - pad)
    x1 = min(target.width, int(math.ceil(max(xs))) + pad)
    y1 = min(target.height, int(math.ceil(max(ys))) + pad)
    if x1 <= x0 or y1 <= y0:
        return

    bw = x1 - x0
    bh = y1 - y0
    hi_w = bw * ss
    hi_h = bh * ss

    hi_pts = [((px - x0) * ss, (py - y0) * ss) for px, py in points]

    # 1. Optional soft cast shadow directly onto target before the main shape
    if shadow_offset is not None and shadow_alpha > 0:
        sx, sy = shadow_offset
        sh_pts = [(px + sx * ss, py + sy * ss) for px, py in hi_pts]
        sh_mask_hi = Image.new("L", (hi_w, hi_h), 0)
        ImageDraw.Draw(sh_mask_hi).polygon(sh_pts, fill=shadow_alpha)
        sh_mask = sh_mask_hi.resize((bw, bh), Image.Resampling.BILINEAR)
        if shadow_blur > 0.2:
            sh_mask = sh_mask.filter(ImageFilter.GaussianBlur(radius=shadow_blur))
        sh_img = Image.new("RGBA", (bw, bh), (*shadow_color, 0))
        sh_img.putalpha(sh_mask)
        target.alpha_composite(sh_img, (x0, y0))

    # 2. Supersampled polygon mask
    mask_hi = Image.new("L", (hi_w, hi_h), 0)
    ImageDraw.Draw(mask_hi).polygon(hi_pts, fill=alpha)
    mask_lo = mask_hi.resize((bw, bh), Image.Resampling.LANCZOS)

    # 3. Vectorized multi-stop linear gradient across local bounding box
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    gx = xx + x0
    gy = yy + y0

    dx = grad_end[0] - grad_start[0]
    dy = grad_end[1] - grad_start[1]
    denom = dx * dx + dy * dy
    if denom < 1e-6:
        t = np.zeros_like(gx)
    else:
        t = ((gx - grad_start[0]) * dx + (gy - grad_start[1]) * dy) / denom
        t = np.clip(t, 0.0, 1.0)

    # Subtle radial velvet micro-veining along petal texture
    if vein_strength > 0.0 and vein_origin is not None:
        ang = np.arctan2(gy - vein_origin[1], gx - vein_origin[0])
        vein = np.sin(ang * 26.0) * 0.5 + np.sin(ang * 53.0 + 1.1) * 0.35
        # Stronger near the outer half of the petal
        t = np.clip(t + vein * vein_strength * (0.35 + 0.65 * t), 0.0, 1.0)

    # Interpolate RGB across stops
    rgb = np.zeros((bh, bw, 3), dtype=np.float32)
    sorted_stops = sorted(stops, key=lambda s: s[0])
    c_first = np.array(sorted_stops[0][1], dtype=np.float32)
    c_last = np.array(sorted_stops[-1][1], dtype=np.float32)

    rgb[t <= sorted_stops[0][0]] = c_first
    rgb[t >= sorted_stops[-1][0]] = c_last
    for (p_a, col_a), (p_b, col_b) in zip(sorted_stops[:-1], sorted_stops[1:]):
        if p_b <= p_a:
            continue
        sel = (t >= p_a) & (t <= p_b)
        if np.any(sel):
            local_u = ((t[sel] - p_a) / (p_b - p_a))[:, None]
            ca = np.array(col_a, dtype=np.float32)
            cb = np.array(col_b, dtype=np.float32)
            rgb[sel] = ca + (cb - ca) * local_u

    rgba = np.empty((bh, bw, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.asarray(mask_lo, dtype=np.uint8)
    poly_img = Image.fromarray(rgba, mode="RGBA")
    target.alpha_composite(poly_img, (x0, y0))

    # 4. Crisp anti-aliased outline (rim-light or gold paper trim)
    if outline is not None and outline_width > 0:
        line_hi = Image.new("RGBA", (hi_w, hi_h), (0, 0, 0, 0))
        ld = ImageDraw.Draw(line_hi)
        closed = list(hi_pts) + [hi_pts[0]]
        ld.line(
            closed,
            fill=outline,
            width=max(1, int(round(outline_width * ss))),
            joint="curve",
        )
        line_lo = line_hi.resize((bw, bh), Image.Resampling.LANCZOS)
        target.alpha_composite(line_lo, (x0, y0))


def draw_aa_polyline(
    target: Image.Image,
    points: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int, int],
    width: float = 2.0,
    ss: int = SUPERSAMPLE,
) -> None:
    """Draws an anti-aliased polyline on a tight supersampled tile."""
    if len(points) < 2 or color[3] <= 0:
        return
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    pad = int(math.ceil(width + 4.0))
    x0 = max(0, int(math.floor(min(xs))) - pad)
    y0 = max(0, int(math.floor(min(ys))) - pad)
    x1 = min(target.width, int(math.ceil(max(xs))) + pad)
    y1 = min(target.height, int(math.ceil(max(ys))) + pad)
    if x1 <= x0 or y1 <= y0:
        return

    bw = x1 - x0
    bh = y1 - y0
    hi = Image.new("RGBA", (bw * ss, bh * ss), (0, 0, 0, 0))
    hi_pts = [((px - x0) * ss, (py - y0) * ss) for px, py in points]
    w_px = max(1, int(round(width * ss)))
    ImageDraw.Draw(hi).line(hi_pts, fill=color, width=w_px, joint="curve")
    lo = hi.resize((bw, bh), Image.Resampling.LANCZOS)
    target.alpha_composite(lo, (x0, y0))


def draw_aa_tapered_stroke(
    target: Image.Image,
    points: Sequence[Tuple[float, float]],
    width_start: float,
    width_end: float,
    color_dark: Tuple[int, int, int],
    color_light: Tuple[int, int, int],
    alpha: int = 255,
    ss: int = SUPERSAMPLE,
) -> None:
    """Draws a smooth tapered cylindrical stem/branch with subtle lit edge."""
    if len(points) < 2:
        return
    left_side: List[Tuple[float, float]] = []
    right_side: List[Tuple[float, float]] = []
    n = len(points)
    for i, (px, py) in enumerate(points):
        u = i / max(1, n - 1)
        if i == 0:
            tx = points[1][0] - px
            ty = points[1][1] - py
        elif i == n - 1:
            tx = px - points[i - 1][0]
            ty = py - points[i - 1][1]
        else:
            tx = points[i + 1][0] - points[i - 1][0]
            ty = points[i + 1][1] - points[i - 1][1]
        length = math.hypot(tx, ty) or 1.0
        nx = -ty / length
        ny = tx / length
        half_w = lerp(width_start, width_end, u) * 0.5
        left_side.append((px + nx * half_w, py + ny * half_w))
        right_side.append((px - nx * half_w, py - ny * half_w))

    poly = left_side + list(reversed(right_side))
    # Cross-stem lighting gradient (lit on top-left, darker on right)
    mid = points[n // 2]
    render_gradient_polygon(
        target,
        poly,
        grad_start=(mid[0] - 8, mid[1] - 4),
        grad_end=(mid[0] + 8, mid[1] + 4),
        stops=[(0.0, color_light), (0.45, color_dark), (1.0, (12, 30, 18))],
        alpha=alpha,
        ss=ss,
    )


# ---------------------------------------------------------------------------
# Background generator (velvet midnight plum vignette + soft romantic bokeh)
# ---------------------------------------------------------------------------

def create_background(
    width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT, seed: int = 42
) -> Image.Image:
    """Creates a lush dark candlelit backdrop with soft bokeh & stardust."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = width * 0.50
    cy = height * 0.415
    rx = width * 0.58
    ry = height * 0.52
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    dist = np.clip(dist, 0.0, 1.35)

    c0 = np.array(PALETTE["bg_center"], dtype=np.float32)
    c1 = np.array(PALETTE["bg_mid"], dtype=np.float32)
    c2 = np.array(PALETTE["bg_edge"], dtype=np.float32)

    rgb = np.empty((height, width, 3), dtype=np.float32)
    u1 = np.clip(dist / 0.58, 0.0, 1.0)[..., None]
    u2 = np.clip((dist - 0.58) / 0.72, 0.0, 1.0)[..., None]
    mid_blend = c0 * (1.0 - u1) + c1 * u1
    rgb = mid_blend * (1.0 - u2) + c2 * u2

    # Warm candlelit rose halo behind the bouquet heart
    halo = np.exp(-(((xx - cx) / 215.0) ** 2 + ((yy - (cy - 18)) / 205.0) ** 2))
    rgb[..., 0] += halo * 34.0
    rgb[..., 1] += halo * 10.0
    rgb[..., 2] += halo * 18.0

    # Soft vignette corners
    edge_d = np.sqrt(((xx - cx) / (width * 0.55)) ** 2 + ((yy - height * 0.5) / (height * 0.56)) ** 2)
    vig = np.clip(1.0 - np.maximum(0.0, edge_d - 0.62) * 0.45, 0.55, 1.0)[..., None]
    rgb *= vig

    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # Cinematic out-of-focus bokeh light circles
    rng = random.Random(seed)
    bokeh = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bokeh)
    bokeh_colors = [
        (246, 204, 148),
        (238, 134, 162),
        (194, 72, 108),
        (255, 224, 186),
    ]
    for _ in range(22):
        bx = rng.uniform(35, width - 35)
        by = rng.uniform(45, height - 120)
        br = rng.uniform(18, 68)
        col = rng.choice(bokeh_colors)
        al = rng.randint(10, 24)
        bd.ellipse((bx - br, by - br, bx + br, by + br), fill=(*col, al))
    bokeh = bokeh.filter(ImageFilter.GaussianBlur(radius=16))
    base.alpha_composite(bokeh)

    # Subtle ambient stardust specks
    dust = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dust)
    for _ in range(75):
        sx = rng.uniform(15, width - 15)
        sy = rng.uniform(20, height - 90)
        sr = rng.uniform(0.7, 1.8)
        al = rng.randint(25, 80)
        col = (255, 238, 212, al) if rng.random() < 0.65 else (255, 198, 214, al)
        dd.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=col)
    base.alpha_composite(dust)
    return base


# ---------------------------------------------------------------------------
# Florist Wrapping Paper (Korean pleated kraft + translucent cream tissue)
# ---------------------------------------------------------------------------

def _draw_paper_sheet(
    canvas: Image.Image,
    poly: Sequence[Tuple[float, float]],
    origin: Tuple[float, float],
    progress: float,
    grad_start: Tuple[float, float],
    grad_end: Tuple[float, float],
    stops: Sequence[Tuple[float, Tuple[int, int, int]]],
    alpha: int = 255,
    gold_trim: bool = True,
    creases: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]] = (),
    shadow_offset: Optional[Tuple[float, float]] = (0, 6),
    shadow_blur: float = 8.0,
    shadow_alpha: int = 75,
) -> None:
    p = ease_out_cubic(progress)
    if p <= 0.01:
        return
    sx = lerp(0.18, 1.0, p)
    sy = lerp(0.12, 1.0, p)
    pts = scale_points(poly, origin, sx, sy)
    gs = scale_points([grad_start], origin, sx, sy)[0]
    ge = scale_points([grad_end], origin, sx, sy)[0]
    outline = (*PALETTE["gold_accent"], int(175 * p)) if gold_trim else None

    render_gradient_polygon(
        canvas,
        pts,
        grad_start=gs,
        grad_end=ge,
        stops=stops,
        alpha=int(alpha * min(1.0, p * 1.4)),
        outline=outline,
        outline_width=1.35 if gold_trim else 0.0,
        shadow_offset=shadow_offset,
        shadow_blur=shadow_blur,
        shadow_alpha=int(shadow_alpha * p),
    )

    # Subtle paper fold crease highlights & shadows
    for c_start, c_end in creases:
        cs = scale_points([c_start], origin, sx, sy)[0]
        ce = scale_points([c_end], origin, sx, sy)[0]
        draw_aa_polyline(canvas, [cs, ce], (76, 52, 40, int(52 * p)), width=1.6)
        draw_aa_polyline(
            canvas,
            [(cs[0] + 1.8, cs[1]), (ce[0] + 1.8, ce[1])],
            (255, 240, 224, int(44 * p)),
            width=1.2,
        )


# ---------------------------------------------------------------------------
# Foliage: Eucalyptus sprigs & detailed veined rose leaves
# ---------------------------------------------------------------------------

def _leaf_polygon(
    length: float, width: float, serrations: int = 5
) -> List[Tuple[float, float]]:
    """Generates a pointed botanical rose-leaf contour in local space (0..length along +x)."""
    top_pts: List[Tuple[float, float]] = []
    bot_pts: List[Tuple[float, float]] = []
    steps = 36
    for i in range(steps + 1):
        u = i / steps
        x = u * length
        # Botanical rose leaflet profile (fuller near 0.38, gracefully tapered tip)
        envelope = math.sin(math.pi * (u ** 0.78))
        # Subtle organic serration along middle 15%..90%
        if 0.14 < u < 0.90:
            tooth = 1.0 + 0.055 * math.sin(u * serrations * 2.0 * math.pi)
        else:
            tooth = 1.0
        y = width * 0.5 * envelope * tooth
        top_pts.append((x, -y))
        bot_pts.append((x, y))
    return top_pts + list(reversed(bot_pts[1:-1]))


def draw_rose_leaf(
    canvas: Image.Image,
    base: Tuple[float, float],
    angle_deg: float,
    length: float,
    width: float,
    tone: str,
    progress: float,
) -> None:
    """Renders a lush veined rose leaf with smooth shading and central + lateral veins."""
    p = ease_out_back(progress, overshoot=0.65)
    if p <= 0.02:
        return
    scale = clamp(p, 0.02, 1.05)
    rad = math.radians(angle_deg + (1.0 - min(1.0, progress)) * 12.0)

    local_poly = _leaf_polygon(length * scale, width * scale)
    ca = math.cos(rad)
    sa = math.sin(rad)
    bx, by = base

    world_poly = [
        (bx + lx * ca - ly * sa, by + lx * sa + ly * ca) for lx, ly in local_poly
    ]

    if tone == "dark":
        c_base = (15, 42, 26)
        c_mid = (28, 72, 46)
        c_tip = (52, 106, 68)
        vein_col = (112, 162, 122)
    elif tone == "bright":
        c_base = (24, 62, 38)
        c_mid = (46, 102, 64)
        c_tip = (86, 146, 94)
        vein_col = (156, 204, 152)
    else:  # emerald
        c_base = (19, 52, 33)
        c_mid = (36, 86, 54)
        c_tip = (68, 126, 80)
        vein_col = (132, 184, 138)

    tip = (bx + length * scale * ca, by + length * scale * sa)
    render_gradient_polygon(
        canvas,
        world_poly,
        grad_start=base,
        grad_end=tip,
        stops=[(0.0, c_base), (0.55, c_mid), (1.0, c_tip)],
        alpha=int(248 * min(1.0, progress * 2.0)),
        outline=(18, 46, 28, int(115 * min(1.0, progress * 1.6))),
        outline_width=0.9,
        shadow_offset=(2.5, 4.5),
        shadow_blur=4.0,
        shadow_alpha=int(75 * min(1.0, progress * 1.5)),
    )

    # Central midrib vein
    vein_alpha = int(150 * min(1.0, progress * 1.4))
    midrib_end = (bx + length * scale * 0.88 * ca, by + length * scale * 0.88 * sa)
    draw_aa_polyline(canvas, [base, midrib_end], (*vein_col, vein_alpha), width=1.25)

    # 4 pairs of graceful lateral veins
    for u in (0.22, 0.40, 0.58, 0.74):
        stem_x = u * length * scale
        span = math.sin(math.pi * (u ** 0.78)) * width * scale * 0.42
        for side in (-1.0, 1.0):
            vx0 = bx + stem_x * ca
            vy0 = by + stem_x * sa
            lx1 = stem_x + length * scale * 0.14
            ly1 = side * span * 0.82
            vx1 = bx + lx1 * ca - ly1 * sa
            vy1 = by + lx1 * sa + ly1 * ca
            draw_aa_polyline(
                canvas, [(vx0, vy0), (vx1, vy1)], (*vein_col, int(vein_alpha * 0.72)), width=0.85
            )


def draw_eucalyptus_sprig(
    canvas: Image.Image,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    leaf_pairs: int,
    max_leaf_r: float,
    progress: float,
) -> None:
    """Renders an arching powdery-sage eucalyptus branch with paired oval leaves."""
    p = ease_out_cubic(progress)
    if p <= 0.02:
        return

    # Draw arching sage stem up to current growth progress
    stem_pts = sample_cubic_bezier(p0, p1, p2, p3, steps=26, t_max=p)
    draw_aa_tapered_stroke(
        canvas,
        stem_pts,
        width_start=3.2,
        width_end=1.3,
        color_dark=(46, 78, 66),
        color_light=(94, 134, 118),
        alpha=240,
    )

    # Paired silvery-sage oval leaves along the branch
    for idx in range(leaf_pairs):
        u = 0.24 + (idx / max(1, leaf_pairs - 1)) * 0.72
        if p < u:
            continue
        leaf_prog = clamp((p - u) / 0.24)
        lp = ease_out_back(leaf_prog, overshoot=0.5)
        pos = cubic_bezier(p0, p1, p2, p3, u)
        nxt = cubic_bezier(p0, p1, p2, p3, min(1.0, u + 0.03))
        tang = math.atan2(nxt[1] - pos[1], nxt[0] - pos[0])
        size_factor = lerp(1.0, 0.56, idx / max(1, leaf_pairs - 1))
        rad_len = max_leaf_r * size_factor * lp
        rad_wid = rad_len * 0.82

        for side in (-1.0, 1.0):
            ang = tang + side * 0.92
            ca = math.cos(ang)
            sa = math.sin(ang)
            # Teardrop-round silver-dollar eucalyptus leaf
            pts = []
            for k in range(24):
                th = (k / 24.0) * 2.0 * math.pi
                lx = (0.52 + 0.52 * math.cos(th)) * rad_len
                ly = 0.5 * math.sin(th) * rad_wid * (0.85 + 0.2 * math.cos(th))
                pts.append((pos[0] + lx * ca - ly * sa, pos[1] + lx * sa + ly * ca))
            tip = (pos[0] + rad_len * ca, pos[1] + rad_len * sa)
            render_gradient_polygon(
                canvas,
                pts,
                grad_start=pos,
                grad_end=tip,
                stops=[
                    (0.0, (44, 78, 66)),
                    (0.55, (74, 114, 98)),
                    (1.0, (124, 162, 146)),
                ],
                alpha=int(238 * min(1.0, leaf_prog * 2.0)),
                outline=(158, 192, 176, int(85 * leaf_prog)),
                outline_width=0.75,
                shadow_offset=(1.5, 3.0),
                shadow_blur=3.0,
                shadow_alpha=55,
            )
            # Tiny pale leaf midrib
            draw_aa_polyline(
                canvas,
                [pos, (pos[0] + rad_len * 0.72 * ca, pos[1] + rad_len * 0.72 * sa)],
                (166, 200, 184, int(110 * leaf_prog)),
                width=0.8,
            )

    # Tip terminal leaf when fully grown
    if p > 0.88:
        tip_prog = clamp((p - 0.88) / 0.12)
        pos = cubic_bezier(p0, p1, p2, p3, 0.99)
        prev = cubic_bezier(p0, p1, p2, p3, 0.95)
        ang = math.atan2(pos[1] - prev[1], pos[0] - prev[0])
        ca, sa = math.cos(ang), math.sin(ang)
        r_len = max_leaf_r * 0.52 * ease_out_cubic(tip_prog)
        pts = []
        for k in range(20):
            th = (k / 20.0) * 2.0 * math.pi
            lx = (0.5 + 0.5 * math.cos(th)) * r_len
            ly = 0.42 * math.sin(th) * r_len
            pts.append((pos[0] + lx * ca - ly * sa, pos[1] + lx * sa + ly * ca))
        render_gradient_polygon(
            canvas,
            pts,
            grad_start=pos,
            grad_end=(pos[0] + r_len * ca, pos[1] + r_len * sa),
            stops=[(0.0, (56, 92, 78)), (1.0, (132, 170, 154))],
            alpha=int(235 * tip_prog),
        )


# ---------------------------------------------------------------------------
# THE HERO: Painterly Multi-Whorl Spiral Roses & Buds
# ---------------------------------------------------------------------------

def _rose_petal_contour(
    cx: float,
    cy: float,
    theta: float,
    r_inner: float,
    r_outer: float,
    angular_half_span: float,
    cup_bulge: float,
    lip_curl: float,
    wobble_seed: float,
    squash_y: float = 0.93,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Builds a sculpted organic rose petal silhouette + outer rim arc points.

    Returns (closed_polygon_points, outer_lip_arc_points).
    """
    pts: List[Tuple[float, float]] = []
    lip_pts: List[Tuple[float, float]] = []

    # 1. Outer lip arc (sculpted wide undulating rose petal crest with gentle heart curve)
    outer_steps = 26
    for i in range(outer_steps + 1):
        u = (i / outer_steps) * 2.0 - 1.0  # -1..+1 across petal width
        ang = theta + u * angular_half_span
        # Rounded broad shoulder profile + delicate organic recurved dip in center
        shoulder = math.cos(u * math.pi * 0.5) ** 0.42
        center_lip = -lip_curl * math.exp(-(u * 3.1) ** 2)
        organic = 0.032 * math.sin(u * 4.5 + wobble_seed) + 0.018 * math.cos(u * 7.0 - wobble_seed)
        r = r_inner + (r_outer - r_inner) * (0.28 + 0.72 * shoulder) * (1.0 + center_lip + organic)
        # Gentle cupping pull-in near corners
        r += cup_bulge * (1.0 - u * u) * (r_outer - r_inner)
        px = cx + math.cos(ang) * r
        py = cy + math.sin(ang) * r * squash_y
        pts.append((px, py))
        if abs(u) <= 0.84:
            lip_pts.append((px, py))

    # 2. Return along tapered inner base curve tucked toward the rose heart
    inner_steps = 12
    for i in range(1, inner_steps):
        u = 1.0 - (i / inner_steps) * 2.0  # +1 -> -1
        ang = theta + u * angular_half_span * 0.62
        r = max(2.0, r_inner * (0.68 + 0.32 * abs(u)))
        px = cx + math.cos(ang) * r
        py = cy + math.sin(ang) * r * squash_y
        pts.append((px, py))

    return pts, lip_pts


@dataclass
class RoseSpec:
    cx: float
    cy: float
    radius: float
    theme: str
    seed: int
    tilt_squash: float = 0.92
    rotation_offset: float = 0.0


def draw_rose_whorl(
    canvas: Image.Image,
    spec: RoseSpec,
    whorl_index: int,
    progress: float,
) -> None:
    """Renders one concentric whorl (0=outermost .. 5=inner spiral core) of a detailed rose.

    Because whorls are drawn outer-to-inner (0 -> 5), inner petals naturally cast soft
    velvet shadows over outer petals while revealing luminous rolled petal rims!
    """
    p = ease_out_cubic(progress)
    if p <= 0.02:
        return

    core_dark, base_shadow, midtone, outer_bright, rim_highlight = ROSE_THEMES[spec.theme]
    rng = random.Random(spec.seed + whorl_index * 131)

    # Whorl parameters: (count, r_in_ratio, r_out_ratio, half_span_rad, cup, lip_curl)
    whorl_defs = [
        (7, 0.36, 1.04, 0.64, 0.08, 0.055),  # Whorl 0: broad reflexed outer guard petals
        (6, 0.28, 0.84, 0.68, 0.10, 0.048),  # Whorl 1: lush outer-mid cupped petals
        (6, 0.21, 0.65, 0.72, 0.12, 0.036),  # Whorl 2: rich overlapping middle petals
        (5, 0.14, 0.48, 0.78, 0.14, 0.024),  # Whorl 3: deeply cupped inner-mid petals
        (5, 0.07, 0.33, 0.86, 0.15, 0.014),  # Whorl 4: tight curling bud petals
        (4, 0.02, 0.19, 0.98, 0.14, 0.008),  # Whorl 5: velvet heart spiral
    ]
    count, r_in_f, r_out_f, span, cup, lip = whorl_defs[whorl_index]

    # Soft ambient drop shadow behind the entire rose on whorl 0
    if whorl_index == 0:
        sr = spec.radius * 1.06 * p
        pad = 26
        x0 = max(0, int(spec.cx - sr - pad))
        y0 = max(0, int(spec.cy - sr * spec.tilt_squash - pad))
        x1 = min(canvas.width, int(spec.cx + sr + pad))
        y1 = min(canvas.height, int(spec.cy + sr * spec.tilt_squash + pad))
        if x1 > x0 and y1 > y0:
            sh = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
            ImageDraw.Draw(sh).ellipse(
                (
                    spec.cx - sr - x0,
                    spec.cy - sr * spec.tilt_squash - y0 + 6,
                    spec.cx + sr - x0,
                    spec.cy + sr * spec.tilt_squash - y0 + 6,
                ),
                fill=(12, 3, 8, int(115 * p)),
            )
            sh = sh.filter(ImageFilter.GaussianBlur(radius=12))
            canvas.alpha_composite(sh, (x0, y0))

    # Golden-angle offset between whorls for natural botanical phyllotaxis
    golden_shift = whorl_index * 2.39996 + spec.rotation_offset
    # Gentle blooming twist + scale animation as the whorl unfurls
    twist = (1.0 - p) * 0.34 * (1 if whorl_index % 2 == 0 else -1)
    grow = lerp(0.32, 1.0, p)

    R = spec.radius * grow
    r_in = R * r_in_f
    r_out = R * r_out_f

    # Deeper, richer shadow contrast in inner whorls; slightly brighter luminous outer petals
    depth_t = whorl_index / 5.0
    p_base = lerp_color(base_shadow, core_dark, 0.25 + depth_t * 0.55)
    p_mid = lerp_color(midtone, base_shadow, depth_t * 0.28)
    p_outer = lerp_color(outer_bright, midtone, depth_t * 0.22)
    p_rim = lerp_color(rim_highlight, outer_bright, depth_t * 0.18)

    for i in range(count):
        base_theta = golden_shift + (i / count) * 2.0 * math.pi + rng.uniform(-0.14, 0.14)
        theta = base_theta + twist
        wobble = rng.uniform(0.0, 6.28)
        local_r_out = r_out * rng.uniform(0.94, 1.06)
        local_span = span * rng.uniform(0.93, 1.07)

        poly, lip_arc = _rose_petal_contour(
            spec.cx,
            spec.cy,
            theta,
            r_in,
            local_r_out,
            local_span,
            cup,
            lip,
            wobble,
            squash_y=spec.tilt_squash,
        )

        # Subtle directional light boost for top-left facing petals (studio lighting!)
        light_bias = 0.5 + 0.5 * math.cos(theta + 2.25)  # peak around upper-left (-130 deg)
        lit_outer = lerp_color(p_outer, p_rim, light_bias * 0.35)
        lit_mid = lerp_color(p_mid, p_outer, light_bias * 0.24)
        lit_base = lerp_color(p_base, core_dark, (1.0 - light_bias) * 0.35)

        g_start = (
            spec.cx + math.cos(theta) * (r_in * 0.65),
            spec.cy + math.sin(theta) * (r_in * 0.65) * spec.tilt_squash,
        )
        g_end = (
            spec.cx + math.cos(theta) * (local_r_out * 1.02),
            spec.cy + math.sin(theta) * (local_r_out * 1.02) * spec.tilt_squash,
        )

        # Cast shadow inward/downward so each whorl separates dramatically in 3D
        sh_dx = -math.cos(theta) * (1.8 + (1.0 - depth_t) * 1.5)
        sh_dy = -math.sin(theta) * (1.8 + (1.0 - depth_t) * 1.5) + 1.8

        render_gradient_polygon(
            canvas,
            poly,
            grad_start=g_start,
            grad_end=g_end,
            stops=[
                (0.0, core_dark),
                (0.24, lit_base),
                (0.66, lit_mid),
                (0.92, lit_outer),
                (1.0, p_rim),
            ],
            alpha=int(252 * min(1.0, p * 1.6)),
            shadow_offset=(sh_dx, sh_dy),
            shadow_blur=3.8 - depth_t * 1.4,
            shadow_alpha=int((98 + depth_t * 36) * p),
            shadow_color=core_dark,
            vein_strength=0.055 if whorl_index <= 3 else 0.025,
            vein_origin=(spec.cx, spec.cy),
        )

        # Luminous rolled velvet lip highlight along the petal's outer edge!
        if len(lip_arc) >= 3:
            rim_alpha = int((135 + light_bias * 85) * p)
            rim_w = lerp(1.85, 1.05, depth_t)
            draw_aa_polyline(canvas, lip_arc, (*p_rim, rim_alpha), width=rim_w)

    # Final dark velvety bud swirl inside the innermost whorl
    if whorl_index == 5:
        swirl_pts: List[Tuple[float, float]] = []
        s_turns = 2.15
        s_steps = 44
        for k in range(s_steps):
            u = k / (s_steps - 1)
            ang = spec.rotation_offset + u * s_turns * 2.0 * math.pi + twist
            rad = (0.015 + 0.115 * u) * R
            swirl_pts.append(
                (
                    spec.cx + math.cos(ang) * rad,
                    spec.cy + math.sin(ang) * rad * spec.tilt_squash,
                )
            )
        # Deep shadow core dot
        cr = max(2.0, R * 0.085)
        c_box = (
            int(spec.cx - cr - 6),
            int(spec.cy - cr - 6),
            int(spec.cx + cr + 6),
            int(spec.cy + cr + 6),
        )
        if c_box[2] > c_box[0] and c_box[3] > c_box[1]:
            cw = c_box[2] - c_box[0]
            ch = c_box[3] - c_box[1]
            core_img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            ImageDraw.Draw(core_img).ellipse(
                (
                    spec.cx - cr - c_box[0],
                    spec.cy - cr * spec.tilt_squash - c_box[1],
                    spec.cx + cr - c_box[0],
                    spec.cy + cr * spec.tilt_squash - c_box[1],
                ),
                fill=(*core_dark, int(235 * p)),
            )
            core_img = core_img.filter(ImageFilter.GaussianBlur(radius=1.8))
            canvas.alpha_composite(core_img, (c_box[0], c_box[1]))
        draw_aa_polyline(canvas, swirl_pts, (*rim_highlight, int(155 * p)), width=1.15)


def draw_rose_bud(
    canvas: Image.Image,
    base: Tuple[float, float],
    angle_deg: float,
    size: float,
    theme: str,
    progress: float,
) -> None:
    """Renders a delicate half-opened rosebud nestled in emerald calyx sepals."""
    p = ease_out_back(progress, overshoot=0.6)
    if p <= 0.02:
        return
    scale = clamp(p, 0.02, 1.05) * size
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    bx, by = base

    def to_world(lx: float, ly: float) -> Tuple[float, float]:
        # Local +y points UP along bud axis (angle_deg=0 points straight up!)
        # Convert so angle_deg=0 -> (0, -1)
        wx = bx + lx * ca + ly * sa
        wy = by + lx * sa - ly * ca
        return (wx, wy)

    core_dark, base_shadow, midtone, outer_bright, rim_highlight = ROSE_THEMES[theme]

    # Left & right outer cupped bud petals
    for side in (-1.0, 1.0):
        pts = [
            to_world(0.0, 0.05 * scale),
            to_world(side * 0.36 * scale, 0.32 * scale),
            to_world(side * 0.44 * scale, 0.72 * scale),
            to_world(side * 0.22 * scale, 1.08 * scale),
            to_world(side * 0.02 * scale, 1.15 * scale),
            to_world(-side * 0.06 * scale, 0.52 * scale),
        ]
        render_gradient_polygon(
            canvas,
            pts,
            grad_start=to_world(0.0, 0.1 * scale),
            grad_end=to_world(side * 0.28 * scale, 1.05 * scale),
            stops=[(0.0, core_dark), (0.45, base_shadow), (0.85, outer_bright), (1.0, rim_highlight)],
            alpha=int(248 * min(1.0, progress * 1.8)),
            outline=(*rim_highlight, int(135 * min(1.0, progress * 1.5))),
            outline_width=0.95,
            shadow_offset=(1.5, 3.0),
            shadow_blur=3.0,
            shadow_alpha=65,
        )

    # Center pointed furled bud petal
    center_pts = [
        to_world(-0.18 * scale, 0.12 * scale),
        to_world(-0.24 * scale, 0.62 * scale),
        to_world(0.0, 1.24 * scale),
        to_world(0.24 * scale, 0.62 * scale),
        to_world(0.18 * scale, 0.12 * scale),
    ]
    render_gradient_polygon(
        canvas,
        center_pts,
        grad_start=to_world(0.0, 0.15 * scale),
        grad_end=to_world(0.0, 1.22 * scale),
        stops=[(0.0, base_shadow), (0.55, midtone), (0.92, outer_bright), (1.0, rim_highlight)],
        alpha=int(252 * min(1.0, progress * 1.8)),
        outline=(*rim_highlight, int(160 * min(1.0, progress * 1.5))),
        outline_width=1.0,
    )

    # Slender emerald calyx sepals hugging the base
    for side, s_len in ((-1.0, 0.72), (0.0, 0.48), (1.0, 0.72)):
        sep = [
            to_world(side * 0.06 * scale, -0.06 * scale),
            to_world(side * 0.26 * scale, 0.22 * scale),
            to_world(side * 0.42 * scale, s_len * scale),
            to_world(side * 0.16 * scale, 0.28 * scale),
            to_world(0.0, 0.02 * scale),
        ]
        render_gradient_polygon(
            canvas,
            sep,
            grad_start=to_world(0.0, -0.05 * scale),
            grad_end=to_world(side * 0.35 * scale, s_len * scale),
            stops=[(0.0, (22, 56, 36)), (1.0, (74, 132, 86))],
            alpha=int(245 * min(1.0, progress * 1.8)),
        )


# ---------------------------------------------------------------------------
# Baby's Breath (Gypsophila) delicate star blossom sprigs
# ---------------------------------------------------------------------------

@dataclass
class BabysBreathSprig:
    stem_pts: List[Tuple[float, float]]
    blossoms: List[Tuple[float, float, float, float]]  # (x, y, radius, delay_u)


def make_babys_breath_sprig(
    origin: Tuple[float, float],
    tip: Tuple[float, float],
    spread: float,
    count: int,
    seed: int,
) -> BabysBreathSprig:
    rng = random.Random(seed)
    mx = (origin[0] + tip[0]) * 0.5 + rng.uniform(-16, 16)
    my = (origin[1] + tip[1]) * 0.5 + rng.uniform(-14, 10)
    stem_pts = sample_cubic_bezier(origin, (mx, my), (mx, my), tip, steps=14)
    blossoms = []
    for i in range(count):
        u = rng.uniform(0.32, 1.0)
        base = cubic_bezier(origin, (mx, my), (mx, my), tip, u)
        ang = rng.uniform(0, 2.0 * math.pi)
        dist = rng.uniform(4.0, spread) * (0.5 + 0.5 * u)
        bx = base[0] + math.cos(ang) * dist
        by = base[1] + math.sin(ang) * dist
        br = rng.uniform(3.4, 5.8)
        blossoms.append((bx, by, br, u * 0.65))
    return BabysBreathSprig(stem_pts=stem_pts, blossoms=blossoms)


def draw_babys_breath(
    canvas: Image.Image, sprig: BabysBreathSprig, progress: float
) -> None:
    p = ease_out_cubic(progress)
    if p <= 0.02:
        return
    # Delicate sage main twig
    n = max(2, int(round(len(sprig.stem_pts) * p)))
    draw_aa_polyline(canvas, sprig.stem_pts[:n], (92, 134, 108, int(190 * p)), width=1.15)

    # Branching hair-thin twigs + tiny glowing 5-petal star blossoms
    for bx, by, br, delay in sprig.blossoms:
        if p < delay:
            continue
        bp = ease_out_back(clamp((p - delay) / max(0.15, 1.0 - delay)), overshoot=0.9)
        r = br * bp
        # Connect blossom to nearest stem point
        nearest = min(sprig.stem_pts, key=lambda pt: (pt[0] - bx) ** 2 + (pt[1] - by) ** 2)
        draw_aa_polyline(
            canvas,
            [nearest, (lerp(nearest[0], bx, min(1.0, bp)), lerp(nearest[1], by, min(1.0, bp)))],
            (108, 150, 122, int(150 * min(1.0, bp))),
            width=0.85,
        )

        # Tiny glowing pearl-white star blossom on a small supersampled tile
        pad = int(math.ceil(r * 2.5)) + 4
        x0 = max(0, int(bx - pad))
        y0 = max(0, int(by - pad))
        x1 = min(canvas.width, int(bx + pad))
        y1 = min(canvas.height, int(by + pad))
        if x1 <= x0 or y1 <= y0:
            continue
        bw, bh = x1 - x0, y1 - y0
        tile = Image.new("RGBA", (bw * 2, bh * 2), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        lx, ly = (bx - x0) * 2.0, (by - y0) * 2.0
        # Soft luminous aura
        ar = r * 2.7
        td.ellipse((lx - ar, ly - ar, lx + ar, ly + ar), fill=(255, 245, 232, int(44 * min(1.0, bp))))
        # 5 pearl petals
        for k in range(5):
            ang = k * (2.0 * math.pi / 5.0) + bx * 0.1
            px = lx + math.cos(ang) * r * 0.88
            py = ly + math.sin(ang) * r * 0.88
            pr = r * 0.78
            td.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(255, 250, 244, int(238 * min(1.0, bp))))
        # Warm buttercream micro-center
        cr = r * 0.45
        td.ellipse((lx - cr, ly - cr, lx + cr, ly + cr), fill=(248, 220, 152, int(245 * min(1.0, bp))))
        canvas.alpha_composite(tile.resize((bw, bh), Image.Resampling.LANCZOS), (x0, y0))


# ---------------------------------------------------------------------------
# Satin Silk Ribbon & Bow
# ---------------------------------------------------------------------------

def draw_ribbon_tails(canvas: Image.Image, waist: Tuple[float, float], progress: float) -> None:
    p = ease_out_cubic(progress)
    if p <= 0.02:
        return
    wx, wy = waist

    # Left & right flowing swallowtail silk ribbons
    tail_configs = [
        # (p0, p1, p2, p3, width_top, width_bot)
        ((wx - 10, wy + 8), (wx - 48, wy + 52), (wx - 86, wy + 102), (wx - 72, wy + 150), 20.0, 26.0),
        ((wx + 10, wy + 8), (wx + 52, wy + 50), (wx + 92, wy + 98), (wx + 76, wy + 156), 20.0, 26.0),
    ]
    for p0, p1, p2, p3, w0, w1 in tail_configs:
        pts = sample_cubic_bezier(p0, p1, p2, p3, steps=22, t_max=p)
        if len(pts) < 3:
            continue
        left_edge: List[Tuple[float, float]] = []
        right_edge: List[Tuple[float, float]] = []
        n = len(pts)
        for i, (px, py) in enumerate(pts):
            u = i / max(1, n - 1)
            if i == 0:
                tx, ty = pts[1][0] - px, pts[1][1] - py
            else:
                tx, ty = px - pts[i - 1][0], py - pts[i - 1][1]
            ln = math.hypot(tx, ty) or 1.0
            nx, ny = -ty / ln, tx / ln
            hw = lerp(w0, w1, u) * 0.5
            left_edge.append((px + nx * hw, py + ny * hw))
            right_edge.append((px - nx * hw, py - ny * hw))

        # Swallowtail V-notch at the ribbon end
        end_pt = pts[-1]
        prev_pt = pts[-2]
        tx, ty = end_pt[0] - prev_pt[0], end_pt[1] - prev_pt[1]
        ln = math.hypot(tx, ty) or 1.0
        notch = (end_pt[0] - (tx / ln) * 14.0 * p, end_pt[1] - (ty / ln) * 14.0 * p)

        poly = left_edge + [notch] + list(reversed(right_edge))
        render_gradient_polygon(
            canvas,
            poly,
            grad_start=p0,
            grad_end=pts[-1],
            stops=[
                (0.0, PALETTE["ribbon_shadow"]),
                (0.28, PALETTE["ribbon_mid"]),
                (0.62, PALETTE["ribbon_light"]),
                (0.84, PALETTE["ribbon_mid"]),
                (1.0, PALETTE["ribbon_base"]),
            ],
            alpha=int(250 * min(1.0, p * 1.5)),
            outline=(*PALETTE["ribbon_highlight"], int(95 * p)),
            outline_width=0.95,
            shadow_offset=(3.0, 5.0),
            shadow_blur=5.0,
            shadow_alpha=int(95 * p),
        )
        # Subtle longitudinal satin sheen stripe along center of tail
        draw_aa_polyline(canvas, pts[1:-1], (*PALETTE["ribbon_highlight"], int(68 * p)), width=2.8)


def draw_ribbon_bow(canvas: Image.Image, waist: Tuple[float, float], progress: float) -> None:
    p = ease_out_back(progress, overshoot=0.65)
    if p <= 0.02:
        return
    wx, wy = waist
    sc = clamp(p, 0.02, 1.06)

    # 1. Cinch waist band wrapping snugly across the gathered paper cone
    band = [
        (wx - 44 * sc, wy - 12),
        (wx + 44 * sc, wy - 12),
        (wx + 40 * sc, wy + 13),
        (wx - 40 * sc, wy + 13),
    ]
    render_gradient_polygon(
        canvas,
        band,
        grad_start=(wx, wy - 13),
        grad_end=(wx, wy + 13),
        stops=[
            (0.0, PALETTE["ribbon_shadow"]),
            (0.28, PALETTE["ribbon_mid"]),
            (0.52, PALETTE["ribbon_light"]),
            (0.80, PALETTE["ribbon_base"]),
            (1.0, PALETTE["ribbon_shadow"]),
        ],
        alpha=255,
        outline=(*PALETTE["ribbon_highlight"], 80),
        outline_width=0.8,
        shadow_offset=(0, 4),
        shadow_blur=5.0,
        shadow_alpha=95,
    )

    # 2. Left & Right sculpted 3D silk bow loops
    for side in (-1.0, 1.0):
        outer_loop = [
            (wx + side * 6 * sc, wy - 4),
            (wx + side * 48 * sc, wy - 36 * sc),
            (wx + side * 96 * sc, wy - 30 * sc),
            (wx + side * 104 * sc, wy + 2 * sc),
            (wx + side * 86 * sc, wy + 26 * sc),
            (wx + side * 42 * sc, wy + 24 * sc),
            (wx + side * 6 * sc, wy + 8),
        ]
        # Smooth out outer loop via denser cubic-like subdivision
        smooth_loop: List[Tuple[float, float]] = []
        n = len(outer_loop)
        for i in range(n):
            p_prev = outer_loop[(i - 1) % n]
            p_curr = outer_loop[i]
            p_next = outer_loop[(i + 1) % n]
            c1 = (lerp(p_prev[0], p_curr[0], 0.72), lerp(p_prev[1], p_curr[1], 0.72))
            c2 = (lerp(p_curr[0], p_next[0], 0.28), lerp(p_curr[1], p_next[1], 0.28))
            for k in range(6):
                u = k / 6.0
                # Quadratic Bezier smoothing around corner
                x = (1 - u) ** 2 * c1[0] + 2 * (1 - u) * u * p_curr[0] + u ** 2 * c2[0]
                y = (1 - u) ** 2 * c1[1] + 2 * (1 - u) * u * p_curr[1] + u ** 2 * c2[1]
                smooth_loop.append((x, y))

        render_gradient_polygon(
            canvas,
            smooth_loop,
            grad_start=(wx + side * 10 * sc, wy + 10 * sc),
            grad_end=(wx + side * 94 * sc, wy - 22 * sc),
            stops=[
                (0.0, PALETTE["ribbon_shadow"]),
                (0.25, PALETTE["ribbon_base"]),
                (0.58, PALETTE["ribbon_light"]),
                (0.84, PALETTE["ribbon_mid"]),
                (1.0, PALETTE["ribbon_highlight"]),
            ],
            alpha=255,
            outline=(*PALETTE["ribbon_highlight"], 115),
            outline_width=1.0,
            shadow_offset=(side * 3.0, 6.0),
            shadow_blur=6.0,
            shadow_alpha=105,
        )

        # Dark recessed interior fold cavity inside each bow loop (creates lush 3D realism!)
        cavity = [
            (wx + side * 18 * sc, wy - 2),
            (wx + side * 66 * sc, wy - 14 * sc),
            (wx + side * 78 * sc, wy + 2 * sc),
            (wx + side * 56 * sc, wy + 12 * sc),
            (wx + side * 18 * sc, wy + 5),
        ]
        render_gradient_polygon(
            canvas,
            cavity,
            grad_start=(wx + side * 18 * sc, wy),
            grad_end=(wx + side * 78 * sc, wy),
            stops=[(0.0, (52, 6, 16)), (0.65, PALETTE["ribbon_shadow"]), (1.0, PALETTE["ribbon_base"])],
            alpha=220,
        )

        # Silk crease specular highlight arc
        draw_aa_polyline(
            canvas,
            [
                (wx + side * 22 * sc, wy - 10 * sc),
                (wx + side * 56 * sc, wy - 24 * sc),
                (wx + side * 86 * sc, wy - 14 * sc),
            ],
            (*PALETTE["ribbon_highlight"], 115),
            width=2.0,
        )

    # 3. Plump wrapped center knot
    knot_pts = []
    for k in range(24):
        ang = (k / 24.0) * 2.0 * math.pi
        kx = wx + math.cos(ang) * 18.0 * sc
        ky = wy + math.sin(ang) * 15.5 * sc
        knot_pts.append((kx, ky))
    render_gradient_polygon(
        canvas,
        knot_pts,
        grad_start=(wx - 14 * sc, wy - 14 * sc),
        grad_end=(wx + 16 * sc, wy + 15 * sc),
        stops=[
            (0.0, PALETTE["ribbon_highlight"]),
            (0.28, PALETTE["ribbon_light"]),
            (0.68, PALETTE["ribbon_mid"]),
            (1.0, PALETTE["ribbon_shadow"]),
        ],
        alpha=255,
        outline=(*PALETTE["ribbon_highlight"], 130),
        outline_width=1.0,
        shadow_offset=(0, 3),
        shadow_blur=4.0,
        shadow_alpha=115,
    )


# ---------------------------------------------------------------------------
# Master Bouquet Scene & Timeline Builder
# ---------------------------------------------------------------------------

@dataclass
class BloomElement:
    name: str
    start_t: float
    end_t: float
    draw_fn: Callable[[Image.Image, float], None]


class BouquetScene:
    """Ordered botanical bouquet composition with incremental Z-order baking.

    Calling `render_bouquet_layer(t)` produces the anti-aliased RGBA bouquet layer at
    animation time `t` (seconds), caching completed prefix layers so real-time 30 FPS
    animation stays buttery smooth.
    """

    def __init__(
        self, width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT
    ) -> None:
        self.width = width
        self.height = height
        self.cx = width * 0.5
        self.waist = (self.cx, 574.0)
        self.elements: List[BloomElement] = []
        self._baked_count: int = 0
        self._baked_layer: Image.Image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        self._build_composition()

    def reset_cache(self) -> None:
        self._baked_count = 0
        self._baked_layer = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))

    def _add(
        self,
        name: str,
        start_t: float,
        duration: float,
        fn: Callable[[Image.Image, float], None],
    ) -> None:
        self.elements.append(BloomElement(name, start_t, start_t + duration, fn))

    def _build_composition(self) -> None:
        cx = self.cx  # 380.0
        wx, wy = self.waist  # (380.0, 574.0)

        # ===================================================================
        # STAGE 1 (0.3s – 2.6s): Korean Layered Florist Back Wrapping Paper
        # ===================================================================
        kraft_stops_l = [
            (0.0, PALETTE["kraft_dark"]),
            (0.45, PALETTE["kraft_mid"]),
            (1.0, PALETTE["kraft_light"]),
        ]
        kraft_stops_c = [
            (0.0, PALETTE["kraft_shadow"]),
            (0.35, PALETTE["kraft_mid"]),
            (0.82, PALETTE["kraft_light"]),
            (1.0, (234, 212, 192)),
        ]
        tissue_stops = [
            (0.0, PALETTE["tissue_shadow"]),
            (0.45, PALETTE["tissue_mid"]),
            (1.0, PALETTE["tissue_light"]),
        ]

        # Back center diamond peak
        self._add(
            "paper_back_center",
            0.30,
            1.10,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx, 118), (cx + 124, 224), (cx + 52, wy + 12), (cx - 52, wy + 12), (cx - 124, 224)],
                self.waist,
                p,
                grad_start=(cx, wy),
                grad_end=(cx, 118),
                stops=kraft_stops_c,
                creases=[((cx, 128), (cx, wy - 10))],
                shadow_blur=14.0,
                shadow_alpha=95,
            ),
        )
        # Upper-left & upper-right tall kraft wings
        self._add(
            "paper_back_wing_l",
            0.55,
            1.05,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx - 102, 134), (cx - 12, 222), (cx - 16, wy + 8), (cx - 64, wy + 4), (cx - 208, 250)],
                self.waist,
                p,
                grad_start=(cx - 35, wy),
                grad_end=(cx - 160, 155),
                stops=kraft_stops_l,
                creases=[((cx - 102, 146), (cx - 32, wy - 14))],
                shadow_offset=(-4, 8),
                shadow_blur=10.0,
                shadow_alpha=85,
            ),
        )
        self._add(
            "paper_back_wing_r",
            0.65,
            1.05,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx + 102, 136), (cx + 208, 252), (cx + 64, wy + 4), (cx + 16, wy + 8), (cx + 12, 222)],
                self.waist,
                p,
                grad_start=(cx + 35, wy),
                grad_end=(cx + 160, 155),
                stops=kraft_stops_l,
                creases=[((cx + 102, 148), (cx + 32, wy - 14))],
                shadow_offset=(4, 8),
                shadow_blur=10.0,
                shadow_alpha=85,
            ),
        )
        # Wide lower side flares
        self._add(
            "paper_side_flare_l",
            0.90,
            1.00,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx - 216, 294), (cx - 95, 290), (cx - 18, wy + 6), (cx - 66, wy + 2), (cx - 224, 428)],
                self.waist,
                p,
                grad_start=(cx - 40, wy),
                grad_end=(cx - 218, 320),
                stops=[(0.0, PALETTE["kraft_shadow"]), (0.55, PALETTE["kraft_mid"]), (1.0, PALETTE["kraft_light"])],
                shadow_offset=(-5, 6),
                shadow_blur=9.0,
                shadow_alpha=75,
            ),
        )
        self._add(
            "paper_side_flare_r",
            0.98,
            1.00,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx + 216, 296), (cx + 224, 428), (cx + 66, wy + 2), (cx + 18, wy + 6), (cx + 95, 290)],
                self.waist,
                p,
                grad_start=(cx + 40, wy),
                grad_end=(cx + 218, 320),
                stops=[(0.0, PALETTE["kraft_shadow"]), (0.55, PALETTE["kraft_mid"]), (1.0, PALETTE["kraft_light"])],
                shadow_offset=(5, 6),
                shadow_blur=9.0,
                shadow_alpha=75,
            ),
        )
        # Inner cream-blush translucent silk tissue paper ruffles peeking behind roses
        self._add(
            "tissue_back_l",
            1.35,
            1.00,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx - 156, 212), (cx - 46, 168), (cx + 12, 232), (cx - 14, wy - 6), (cx - 178, 398)],
                self.waist,
                p,
                grad_start=(cx - 20, wy - 30),
                grad_end=(cx - 130, 185),
                stops=tissue_stops,
                alpha=215,
                gold_trim=False,
                shadow_blur=8.0,
                shadow_alpha=55,
            ),
        )
        self._add(
            "tissue_back_r",
            1.50,
            1.00,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx + 46, 166), (cx + 158, 210), (cx + 178, 398), (cx + 14, wy - 6), (cx - 12, 232)],
                self.waist,
                p,
                grad_start=(cx + 20, wy - 30),
                grad_end=(cx + 130, 185),
                stops=tissue_stops,
                alpha=215,
                gold_trim=False,
                shadow_blur=8.0,
                shadow_alpha=55,
            ),
        )

        # ===================================================================
        # STAGE 2 (2.2s – 4.2s): Curved Botanical Stems (running down past waist)
        # ===================================================================
        stem_specs = [
            # (start_bottom_cut, ctrl1, ctrl2, head_target, width_bot, width_top)
            ((cx - 28, 728), (cx - 12, 622), (cx - 20, 480), (cx, 224), 5.8, 4.2),
            ((cx + 22, 732), (cx + 8, 620), (cx - 42, 470), (cx - 98, 256), 5.4, 4.0),
            ((cx - 20, 734), (cx - 6, 620), (cx + 46, 470), (cx + 98, 256), 5.4, 4.0),
            ((cx + 32, 722), (cx + 14, 616), (cx - 72, 492), (cx - 154, 344), 5.2, 3.8),
            ((cx - 32, 724), (cx - 16, 616), (cx + 74, 492), (cx + 154, 342), 5.2, 3.8),
            ((cx + 10, 738), (cx + 4, 622), (cx - 28, 495), (cx - 76, 344), 6.0, 4.4),
            ((cx - 10, 738), (cx - 4, 622), (cx + 28, 495), (cx + 76, 342), 6.0, 4.4),
            ((cx + 1,  742), (cx, 622), (cx, 488), (cx, 314), 6.4, 4.6),
            ((cx + 18, 728), (cx + 6, 612), (cx - 46, 515), (cx - 98, 434), 5.4, 4.0),
            ((cx - 16, 728), (cx - 6, 612), (cx + 46, 515), (cx + 98, 432), 5.4, 4.0),
            ((cx - 3,  736), (cx - 2, 612), (cx, 520), (cx, 424), 5.8, 4.4),
        ]
        for idx, (s0, s1, s2, s3, wb, wt) in enumerate(stem_specs):
            t0 = 2.15 + idx * 0.11

            def _make_stem(p0=s0, p1=s1, p2=s2, p3=s3, w0=wb, w1=wt):
                def _draw(img: Image.Image, prog: float) -> None:
                    ep = ease_out_cubic(prog)
                    if ep <= 0.02:
                        return
                    pts = sample_cubic_bezier(p0, p1, p2, p3, steps=24, t_max=ep)
                    draw_aa_tapered_stroke(
                        img,
                        pts,
                        width_start=w0,
                        width_end=lerp(w0, w1, ep),
                        color_dark=(34, 78, 50),
                        color_light=(78, 134, 90),
                    )
                return _draw

            self._add(f"stem_{idx}", t0, 0.95, _make_stem())

        # ===================================================================
        # STAGE 3 (3.0s – 5.8s): Eucalyptus Sprays & Detailed Veined Rose Leaves
        # ===================================================================
        eucalyptus_specs = [
            ((cx - 40, 390), (cx - 122, 312), (cx - 186, 244), (cx - 210, 178), 6, 17.5),
            ((cx + 40, 390), (cx + 124, 310), (cx + 188, 242), (cx + 212, 176), 6, 17.5),
            ((cx - 60, 446), (cx - 148, 404), (cx - 212, 362), (cx - 244, 310), 5, 16.0),
            ((cx + 60, 446), (cx + 148, 404), (cx + 212, 362), (cx + 244, 310), 5, 16.0),
            ((cx - 12, 310), (cx - 48, 224), (cx - 82, 178), (cx - 102, 134), 5, 15.0),
            ((cx + 12, 310), (cx + 48, 224), (cx + 82, 178), (cx + 102, 134), 5, 15.0),
        ]
        for idx, (e0, e1, e2, e3, pairs, r_max) in enumerate(eucalyptus_specs):
            t0 = 3.00 + idx * 0.24
            self._add(
                f"eucalyptus_{idx}",
                t0,
                1.15,
                lambda img, prog, a=e0, b=e1, c=e2, d=e3, n=pairs, r=r_max: draw_eucalyptus_sprig(
                    img, a, b, c, d, n, r, prog
                ),
            )

        # Halo of detailed veined emerald rose leaves framing the bouquet dome
        leaf_specs = [
            # (base_xy, angle_deg, length, width, tone)
            ((cx - 12, 224), -114, 78, 38, "dark"),
            ((cx + 12, 224), -66, 78, 38, "emerald"),
            ((cx - 94, 246), -148, 84, 42, "emerald"),
            ((cx - 76, 232), -122, 72, 35, "bright"),
            ((cx + 94, 246), -32, 84, 42, "emerald"),
            ((cx + 76, 232), -58, 72, 35, "bright"),
            ((cx - 150, 326), -168, 86, 44, "dark"),
            ((cx - 152, 356), 166, 82, 42, "emerald"),
            ((cx + 150, 326), -12, 86, 44, "dark"),
            ((cx + 152, 356), 14, 82, 42, "emerald"),
            ((cx - 134, 426), 148, 82, 40, "bright"),
            ((cx - 104, 448), 126, 74, 38, "dark"),
            ((cx + 134, 426), 32, 82, 40, "bright"),
            ((cx + 104, 448), 54, 74, 38, "dark"),
            # Interior contrast leaves tucked between roses
            ((cx - 46, 286), -135, 62, 32, "dark"),
            ((cx + 46, 286), -45, 62, 32, "dark"),
            ((cx - 64, 392), 165, 64, 32, "dark"),
            ((cx + 64, 392), 15, 64, 32, "dark"),
        ]
        for idx, (base, ang, length, wid, tone) in enumerate(leaf_specs):
            t0 = 3.75 + idx * 0.095
            self._add(
                f"leaf_{idx}",
                t0,
                0.72,
                lambda img, prog, b=base, a=ang, ln=length, w=wid, tn=tone: draw_rose_leaf(
                    img, b, a, ln, w, tn, prog
                ),
            )

        # ===================================================================
        # STAGE 4 (5.2s – 6.6s): Four Romantic Half-Opened Crown Rosebuds
        # ===================================================================
        bud_specs = [
            ((cx - 56, 206), -18, 40, "deep_ruby"),
            ((cx + 56, 204), 19, 40, "soft_blush"),
            ((cx - 178, 284), -44, 38, "velvet_crimson"),
            ((cx + 178, 284), 44, 38, "champagne_pearl"),
        ]
        for idx, (b_base, b_ang, b_sz, b_theme) in enumerate(bud_specs):
            self._add(
                f"bud_{idx}",
                5.20 + idx * 0.22,
                0.85,
                lambda img, prog, bp=b_base, ba=b_ang, bs=b_sz, bt=b_theme: draw_rose_bud(
                    img, bp, ba, bs, bt, prog
                ),
            )

        # ===================================================================
        # STAGE 5 (5.9s – 14.8s): 11 Ultra-Detailed Spiral Multi-Whorl Roses
        # Ordered strictly back-to-front so overlapping roses layer naturally!
        # ===================================================================
        roses: List[RoseSpec] = [
            # Back / upper dome arc
            RoseSpec(cx,       226, 56, "soft_blush",      seed=101, tilt_squash=0.90, rotation_offset=0.2),
            RoseSpec(cx - 98,  258, 56, "velvet_crimson",  seed=202, tilt_squash=0.91, rotation_offset=1.1),
            RoseSpec(cx + 98,  258, 56, "champagne_pearl", seed=303, tilt_squash=0.91, rotation_offset=2.3),
            RoseSpec(cx - 152, 344, 54, "dusty_rose",      seed=404, tilt_squash=0.90, rotation_offset=0.7),
            RoseSpec(cx + 152, 344, 54, "deep_ruby",       seed=505, tilt_squash=0.90, rotation_offset=1.8),
            # Mid-heart lush hero roses
            RoseSpec(cx - 76,  346, 65, "deep_ruby",       seed=606, tilt_squash=0.93, rotation_offset=0.5),
            RoseSpec(cx + 76,  344, 64, "soft_blush",      seed=707, tilt_squash=0.93, rotation_offset=2.7),
            RoseSpec(cx,       316, 70, "scarlet_rose",    seed=808, tilt_squash=0.94, rotation_offset=1.4),
            # Front lower roses nestled above the florist paper collar
            RoseSpec(cx - 96,  432, 56, "champagne_pearl", seed=909, tilt_squash=0.90, rotation_offset=0.9),
            RoseSpec(cx + 96,  430, 56, "velvet_crimson",  seed=1010, tilt_squash=0.90, rotation_offset=2.1),
            RoseSpec(cx,       424, 66, "velvet_crimson",  seed=1111, tilt_squash=0.92, rotation_offset=0.3),
        ]

        # Each rose blooms smoothly whorl-by-whorl (6 whorls per rose -> 66 bloom beats!)
        for r_idx, spec in enumerate(roses):
            rose_start = 5.90 + r_idx * 0.72
            for w_idx in range(6):
                w_start = rose_start + w_idx * 0.145
                self._add(
                    f"rose_{r_idx}_whorl_{w_idx}",
                    w_start,
                    0.46,
                    lambda img, prog, sp=spec, wi=w_idx: draw_rose_whorl(img, sp, wi, prog),
                )

        # ===================================================================
        # STAGE 6 (14.4s – 16.5s): Baby's Breath (Gypsophila) Star Sprigs
        # Tucked gracefully into crevices between roses & around the bouquet halo
        # so the centerpiece scarlet rose face stays pristine!
        # ===================================================================
        bb_configs = [
            ((cx - 48, 232), (cx - 72, 166), 24, 11, 11),
            ((cx + 48, 232), (cx + 72, 166), 24, 11, 22),
            ((cx - 122, 268), (cx - 186, 214), 26, 11, 33),
            ((cx + 122, 268), (cx + 186, 214), 26, 11, 44),
            ((cx - 146, 356), (cx - 214, 334), 24, 10, 55),
            ((cx + 146, 356), (cx + 214, 334), 24, 10, 66),
            ((cx - 118, 392), (cx - 166, 408), 20, 9, 77),
            ((cx + 118, 392), (cx + 166, 408), 20, 9, 88),
            ((cx - 56, 286), (cx - 58, 264), 14, 6, 99),
            ((cx + 56, 286), (cx + 58, 264), 14, 6, 109),
            ((cx - 134, 456), (cx - 178, 464), 22, 9, 119),
            ((cx + 134, 456), (cx + 178, 464), 22, 9, 129),
        ]
        for idx, (orig, tip, spr, cnt, sd) in enumerate(bb_configs):
            sprig = make_babys_breath_sprig(orig, tip, spr, cnt, sd)
            self._add(
                f"babys_breath_{idx}",
                14.40 + idx * 0.11,
                0.78,
                lambda img, prog, sp=sprig: draw_babys_breath(img, sp, prog),
            )

        # ===================================================================
        # STAGE 7 (16.1s – 17.9s): Front Sculpted Florist Paper Cone Wrap
        # ===================================================================
        # Lower flared pleated paper skirt below waist (wraps around cut stems)
        self._add(
            "paper_skirt_back",
            16.10,
            0.75,
            lambda img, p: _draw_paper_sheet(
                img,
                [(wx - 40, wy - 4), (wx + 40, wy - 4), (wx + 86, 706), (wx + 24, 718), (wx - 24, 718), (wx - 86, 706)],
                self.waist,
                p,
                grad_start=(wx - 70, 650),
                grad_end=(wx + 70, 650),
                stops=[
                    (0.0, PALETTE["kraft_dark"]),
                    (0.32, PALETTE["kraft_light"]),
                    (0.50, PALETTE["kraft_mid"]),
                    (0.70, PALETTE["kraft_light"]),
                    (1.0, PALETTE["kraft_shadow"]),
                ],
                creases=[
                    ((wx - 16, wy + 6), (wx - 42, 706)),
                    ((wx + 16, wy + 6), (wx + 42, 706)),
                ],
                shadow_offset=(0, 8),
                shadow_blur=10.0,
                shadow_alpha=90,
            ),
        )
        # Front-left cream tissue edge peek
        self._add(
            "front_tissue_l",
            16.35,
            0.75,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx - 196, 440), (cx - 64, 488), (wx + 22, wy + 4), (wx - 42, wy + 6), (cx - 178, 496)],
                self.waist,
                p,
                grad_start=(wx, wy),
                grad_end=(cx - 170, 444),
                stops=tissue_stops,
                alpha=230,
                gold_trim=False,
                shadow_blur=6.0,
                shadow_alpha=60,
            ),
        )
        # Front-left diagonal kraft wrap fold
        self._add(
            "front_wrap_l",
            16.50,
            0.85,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx - 198, 452), (cx - 72, 502), (wx + 32, wy + 2), (wx + 12, wy + 12), (wx - 42, wy + 8), (cx - 174, 518)],
                self.waist,
                p,
                grad_start=(cx - 186, 480),
                grad_end=(wx + 26, wy),
                stops=[
                    (0.0, PALETTE["kraft_light"]),
                    (0.55, PALETTE["kraft_mid"]),
                    (1.0, PALETTE["kraft_dark"]),
                ],
                creases=[((cx - 152, 486), (wx - 12, wy + 4))],
                shadow_offset=(3, 6),
                shadow_blur=8.0,
                shadow_alpha=95,
            ),
        )
        # Front-right cream tissue edge peek
        self._add(
            "front_tissue_r",
            16.70,
            0.75,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx + 64, 488), (cx + 196, 440), (cx + 178, 496), (wx + 42, wy + 6), (wx - 22, wy + 4)],
                self.waist,
                p,
                grad_start=(wx, wy),
                grad_end=(cx + 170, 444),
                stops=tissue_stops,
                alpha=235,
                gold_trim=False,
                shadow_blur=6.0,
                shadow_alpha=60,
            ),
        )
        # Front-right diagonal kraft wrap fold crossing cleanly over left fold
        self._add(
            "front_wrap_r",
            16.85,
            0.90,
            lambda img, p: _draw_paper_sheet(
                img,
                [(cx + 72, 502), (cx + 198, 452), (cx + 174, 518), (wx + 42, wy + 8), (wx - 34, wy + 10), (wx - 26, wy - 2)],
                self.waist,
                p,
                grad_start=(wx - 28, wy),
                grad_end=(cx + 186, 474),
                stops=[
                    (0.0, PALETTE["kraft_dark"]),
                    (0.35, PALETTE["kraft_mid"]),
                    (0.88, PALETTE["kraft_light"]),
                    (1.0, (232, 208, 188)),
                ],
                creases=[((cx + 150, 486), (wx + 10, wy + 4))],
                shadow_offset=(-5, 6),
                shadow_blur=9.0,
                shadow_alpha=115,
            ),
        )

        # ===================================================================
        # STAGE 8 (17.7s – 19.5s): Luminous Satin Silk Ribbon & Bow
        # ===================================================================
        self._add(
            "ribbon_tails",
            17.70,
            1.05,
            lambda img, prog: draw_ribbon_tails(img, self.waist, prog),
        )
        self._add(
            "ribbon_bow",
            18.25,
            1.15,
            lambda img, prog: draw_ribbon_bow(img, self.waist, prog),
        )

    def render_bouquet_layer(self, t: float) -> Image.Image:
        """Returns the composited RGBA bouquet layer at timeline time `t` seconds."""
        # If time jumped backward (e.g., Replay pressed), reset baked cache
        if self._baked_count > 0 and t < self.elements[self._baked_count - 1].end_t:
            self.reset_cache()

        # Advance baked prefix strictly in Z-order for every completed element
        while (
            self._baked_count < len(self.elements)
            and t >= self.elements[self._baked_count].end_t
        ):
            self.elements[self._baked_count].draw_fn(self._baked_layer, 1.0)
            self._baked_count += 1

        # If every element is finished, return the cached layer directly!
        if self._baked_count >= len(self.elements):
            return self._baked_layer

        # Otherwise copy baked prefix and render active elements in Z-order
        frame = self._baked_layer.copy()
        for elem in self.elements[self._baked_count :]:
            if t < elem.start_t:
                continue
            if t >= elem.end_t:
                elem.draw_fn(frame, 1.0)
            else:
                dur = max(1e-4, elem.end_t - elem.start_t)
                elem.draw_fn(frame, (t - elem.start_t) / dur)
        return frame

    def is_bloom_complete(self, t: float) -> bool:
        return len(self.elements) > 0 and t >= self.elements[-1].end_t

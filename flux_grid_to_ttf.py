import argparse
import math
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from glyph_metrics import normalize_metrics
from scripts.atlas_to_ttf import PRESET_CHARSETS

try:
    from skimage import measure
except ImportError:
    raise SystemExit("Please install scikit-image: pip install scikit-image")


def detect_background_is_white(img: Image.Image, border: int = 4) -> bool:
    gray = np.array(img.convert("L"), dtype=np.float32) / 255.0
    border = max(1, int(border))
    top = gray[:border, :].ravel()
    bottom = gray[-border:, :].ravel()
    left = gray[:, :border].ravel()
    right = gray[:, -border:].ravel()
    if top.size + bottom.size + left.size + right.size == 0:
        return gray.mean() > 0.5
    border_vals = np.concatenate([top, bottom, left, right])
    return border_vals.mean() > 0.5


def baseline_from_cell(
    cell_img: Image.Image,
    invert: bool,
    threshold: int,
    quantile: float,
    min_pixels: int,
) -> float | None:
    arr = np.array(cell_img.convert("L"))
    if invert:
        mask = arr < threshold
    else:
        mask = arr > threshold
    ys = np.where(mask)[0]
    if ys.size < min_pixels:
        return None
    return float(np.quantile(ys, quantile))


def compute_grid(count: int, width: int, height: int) -> tuple[int, int, int, int, int]:
    best = None
    best_grid = (1, count, min(width, height) // count if count else min(width, height), 0, 0)
    for cols in range(1, count + 1):
        rows = math.ceil(count / cols)
        cell = min(width // cols, height // rows)
        if cell <= 0:
            continue
        used_w = cell * cols
        used_h = cell * rows
        unused = (width - used_w) + (height - used_h)
        aspect_diff = abs((cols / rows) - (width / height))
        candidate = (cell, -unused, -aspect_diff)
        if best is None or candidate > best:
            best = candidate
            offset_x = (width - used_w) // 2
            offset_y = (height - used_h) // 2
            best_grid = (cols, rows, cell, offset_x, offset_y)
    return best_grid


def upscale_for_tracing(img: Image.Image, factor: float, max_pixels: int) -> tuple[Image.Image, float]:
    """Enlarge the whole atlas before anything measures it.

    Tracing a bigger image is markedly more faithful than enlarging each cell
    inside the tracer: the grid, the baselines and the contours are all fitted
    at the higher resolution instead of being quantised back to source pixels.
    Measured against the source photo, a 4x enlargement here cut the mean ink
    disagreement from 11.6% to 7.6% on the bundled example.

    factor <= 1 leaves the image alone. "auto" is resolved by the caller.
    Returns the image and the factor actually applied, which is reduced if the
    result would exceed max_pixels.
    """
    if factor <= 1.0:
        return img, 1.0
    if img.width * img.height * factor * factor > max_pixels:
        factor = math.sqrt(max_pixels / float(img.width * img.height))
        if factor <= 1.0:
            return img, 1.0
    w = max(1, int(round(img.width * factor)))
    h = max(1, int(round(img.height * factor)))
    return img.resize((w, h), resample=Image.Resampling.LANCZOS), factor


def auto_upscale_factor(img: Image.Image, charset_len: int, target_cell: int) -> float:
    """How much to enlarge so a cell reaches target_cell pixels."""
    _, _, cell, _, _ = compute_grid(charset_len, img.width, img.height)
    if cell <= 0:
        return 1.0
    return max(1.0, target_cell / float(cell))


def chaikin_smooth(points: np.ndarray, iterations: int = 1) -> np.ndarray:
    if len(points) < 3:
        return points
    for _ in range(iterations):
        new_points = []
        num_pts = len(points)
        for i in range(num_pts):
            p0 = points[i]
            p1 = points[(i + 1) % num_pts]
            Q = 0.75 * p0 + 0.25 * p1
            R = 0.25 * p0 + 0.75 * p1
            new_points.append(Q)
            new_points.append(R)
        points = np.array(new_points)
    return points


def keep_hairlines(ink: np.ndarray, level: float, src_px: float, floor: float) -> np.ndarray:
    """Redraw strokes thinner than a source pixel so they cross `level`.

    Such a stroke is stored as a gray smear about a pixel and a half wide, which
    a half-ink level drops. A lower level brings it back, but too fat, and broken
    into beads where the smear crosses the pixel grid. The ink itself is intact
    though: across the smear it adds up to the width of the real stroke. So find
    the middle of the smear, and draw a stroke there as wide as its ink.

    The smear's cross-section is close to a Gaussian, whose logarithm is a
    parabola. Its slope over its curvature is the distance to the middle, its
    curvature gives the blur, and the two with the ink's height give the width.

    Only thin detail qualifies. A gray area wider than a few source pixels, such
    as a paper shadow, is removed by the opening and left alone, and strokes that
    already reach the level keep their outline.
    """
    rows, cols = np.nonzero(ink >= floor)
    if not len(rows):
        return ink
    # Most of a cell is empty paper, so work on the letter and a margin.
    edge = int(np.ceil(8 * src_px))
    window = (slice(max(0, rows.min() - edge), rows.max() + edge + 1),
              slice(max(0, cols.min() - edge), cols.max() + edge + 1))
    whole, ink = ink.copy(), ink[window]
    size = 2 * max(1, int(round(2.0 * src_px))) + 1
    thin = ink - ndimage.grey_opening(ink, size=(size, size))
    near = 2 * max(1, int(round(1.5 * src_px))) + 1
    faint = ndimage.maximum_filter(thin, size=(near, near)) >= floor
    if not faint.any():
        return whole
    blur = 0.75 * src_px
    even, dy, dx, dyy, dxx, dxy = (ndimage.gaussian_filter(thin, blur, order=o)
                                   for o in ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)))
    smear = faint & (even > 0.3 * ndimage.maximum_filter(even, size=(near, near)))
    safe = np.maximum(even, 1e-4)
    dy, dx = dy / safe, dx / safe
    dyy, dxx, dxy = dyy / safe - dy * dy, dxx / safe - dx * dx, dxy / safe - dx * dy
    # Across the stroke is the direction in which the log of the ink bends most.
    root = np.sqrt(((dxx - dyy) / 2.0) ** 2 + dxy ** 2)
    bend = (dxx + dyy) / 2.0 - root
    angle = 0.5 * np.arctan2(2.0 * dxy, dxx - dyy) + np.pi / 2.0
    smear &= bend < 0
    # Variance of the smear. Where two strokes meet the ink bends less than one
    # smeared line can, which would read as a wide stroke and leave a blob.
    spread = np.minimum(1.0 / np.maximum(-bend, 1e-6), blur ** 2 + (0.6 * src_px) ** 2)
    away = np.abs(dx * np.cos(angle) + dy * np.sin(angle)) * spread
    width = even * np.exp(np.minimum(away ** 2 / (2.0 * spread), 4.0)) * np.sqrt(2.0 * np.pi * spread)
    weight = np.where(smear, even, 0.0)
    width = (ndimage.gaussian_filter(width * weight, src_px)
             / np.maximum(ndimage.gaussian_filter(weight, src_px), 1e-6))
    # From about a pixel up the ordinary outline is right, so never go beyond it.
    width = np.minimum(width, 0.8 * src_px)
    stroke = level + (width / 2.0 - away) / (2.0 * src_px)
    stroke = np.where(smear, stroke, 0.0)
    # The corner of a heavy letter is thin detail too, but it has no length.
    pieces, count = ndimage.label(stroke >= level, np.ones((3, 3)))
    if count:
        heavy = distance_transform_edt(ink < level) <= 1.5 * src_px
        speck = np.zeros(count + 1, dtype=bool)
        speck[np.unique(pieces[heavy])] = True
        speck[0] = False
        for index, (rows, cols) in enumerate(ndimage.find_objects(pieces), 1):
            if np.hypot(rows.stop - rows.start, cols.stop - cols.start) >= 3.0 * src_px:
                speck[index] = False
        stroke[ndimage.maximum_filter(speck[pieces], size=5)] = 0.0
    whole[window] = np.maximum(ink, stroke)
    return whole


def contours_from_image(
    img: Image.Image,
    level: float,
    simplify: float,
    trace_scale: int,
    trace_blur: float,
    smooth_iters: int,
    invert: bool,
    edge_blur: float = 0.45,
    skip_smoothing: bool = False,
    hairline_floor: float = 0.0,
    source_px: float = 1.0,
    context: Image.Image | None = None,
    bleed: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> tuple[list[np.ndarray], tuple[float, float, float, float] | None]:
    
    # Подготовка
    work = img.convert("L")
    # Work in source pixels, so smoothing does not vanish at high trace scales.
    # A background border also closes contours touching an extraction boundary.
    pad = 3
    padded = Image.new("L", (work.width + 2 * pad, work.height + 2 * pad), 255 if invert else 0)
    padded.paste(work, (pad, pad))
    work = padded
    if edge_blur > 0:
        work = work.filter(ImageFilter.GaussianBlur(radius=edge_blur))
    
    # Upscale для более плавного контура
    if trace_scale > 1:
        work = work.resize((work.width * trace_scale, work.height * trace_scale), resample=Image.Resampling.LANCZOS)
    
    if trace_blur > 0:
        work = work.filter(ImageFilter.GaussianBlur(radius=trace_blur))

    arr = np.array(work, dtype=np.float32) / 255.0
    
    # Normalize foreground to white for contour extraction.
    if invert:
        arr = 1.0 - arr

    if hairline_floor > 0:
        # `context` is the same cell with a wider margin. Judging thinness there
        # stops a neighbor's stem, cut by the cell edge, passing for a hairline.
        wide = work if context is None else context.convert("L")
        if context is not None:
            if edge_blur > 0:
                wide = wide.filter(ImageFilter.GaussianBlur(radius=edge_blur))
            if trace_scale > 1:
                wide = wide.resize((wide.width * trace_scale, wide.height * trace_scale), resample=Image.Resampling.LANCZOS)
            if trace_blur > 0:
                wide = wide.filter(ImageFilter.GaussianBlur(radius=trace_blur))
        ink = np.array(wide, dtype=np.float32) / 255.0
        if invert:
            ink = 1.0 - ink
        ink = keep_hairlines(ink, level, source_px * trace_scale, hairline_floor)
        edge = pad * trace_scale
        my, mx = (ink.shape[0] - arr.shape[0]) // 2, (ink.shape[1] - arr.shape[1]) // 2
        inside = (slice(edge, arr.shape[0] - edge), slice(edge, arr.shape[1] - edge))
        lifted = ink[my:my + arr.shape[0], mx:mx + arr.shape[1]][inside]
        # A hairline lying wholly in the bleed margin belongs to the next letter.
        labels, count = ndimage.label((lifted >= level) | (arr[inside] >= level), np.ones((3, 3)))
        left, top, right, bottom = (b * trace_scale for b in bleed)
        core = labels[top:labels.shape[0] - bottom, left:labels.shape[1] - right]
        mine = np.zeros(count + 1, dtype=bool)
        mine[np.unique(core)] = True
        mine[0] = True
        arr[inside] = np.where(mine[labels], np.maximum(arr[inside], lifted), arr[inside])

    contours = measure.find_contours(arr, level=level)

    simplified = []
    all_points = []

    for contour in contours:
        if contour.shape[0] < 3:
            continue
        # skimage возвращает (row, col) -> (y, x). Нам нужно (x, y)
        pts = np.stack([contour[:, 1], contour[:, 0]], axis=1)
        # Simplification tolerance is in source pixels, independent of sampling.
        pts = (pts + 0.5) / float(trace_scale) - 0.5 - pad
        
        # 1. Сначала упрощаем, чтобы убрать шум пикселей
        if simplify > 0:
            pts = measure.approximate_polygon(pts, tolerance=simplify)
        if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        
        # Smooth the simplified closed contour without a duplicate endpoint.
        # With quadratic output the simplified polygon is already the spline's
        # control polygon, so subdividing it here would only re-add points.
        if smooth_iters > 0 and pts.shape[0] > 3 and not skip_smoothing:
            pts = chaikin_smooth(pts, iterations=smooth_iters)

        if pts.shape[0] >= 3:
            simplified.append(pts)
            all_points.append(pts)
            
    bbox = None
    if all_points:
        all_pts_concat = np.vstack(all_points)
        min_x, min_y = all_pts_concat.min(axis=0)
        max_x, max_y = all_pts_concat.max(axis=0)
        bbox = (min_x, min_y, max_x, max_y)

    return simplified, bbox


def detect_texture(points: np.ndarray, window: int = 3, flip_ratio: float = 0.4) -> set[int]:
    """Indices sitting in genuinely textured stretches of the contour.

    Pen or brush texture is high-frequency noise: the direction of turn flips
    sign again and again over a few units. A drawn curve holds its turn
    direction over a long run. Vertices in a flipping stretch are returned so
    the caller can keep them on-curve, reproducing the stroke exactly, while
    smooth stretches become curves.

    This is what lets a scratchy photographed letter stay scratchy where it is
    scratchy and still curve where the hand drew a curve.
    """
    n = len(points)
    if n < 2 * window + 3:
        return set()
    signs = np.zeros(n, dtype=np.int8)
    for i in range(n):
        a = points[i] - points[(i - 1) % n]
        b = points[(i + 1) % n] - points[i]
        cross = a[0] * b[1] - a[1] * b[0]
        signs[i] = 0 if abs(cross) < 1e-9 else (1 if cross > 0 else -1)
    rough: set[int] = set()
    span = 2 * window + 1
    for i in range(n):
        idx = [(i + k) % n for k in range(-window, window + 1)]
        local = signs[idx]
        flips = int(np.sum(local[:-1] != local[1:]))
        if flips / float(span - 1) >= flip_ratio:
            rough.add(i)
    return rough


def detect_corners(points: np.ndarray, angle_threshold_deg: float = 72.0) -> set[int]:
    """Indices of vertices sharp enough to stay on-curve.

    The interior angle is measured between the edges meeting at each vertex of a
    closed polygon. Anything sharper than the threshold is treated as a corner and
    is preserved exactly; everything else becomes a smooth off-curve control point.
    """
    n = len(points)
    if n < 3:
        return set(range(n))
    corners: set[int] = set()
    cos_limit = np.cos(np.deg2rad(angle_threshold_deg))
    for i in range(n):
        prev_v = points[i] - points[(i - 1) % n]
        next_v = points[(i + 1) % n] - points[i]
        ln_p = float(np.hypot(*prev_v))
        ln_n = float(np.hypot(*next_v))
        if ln_p < 1e-9 or ln_n < 1e-9:
            continue
        # Angle of deviation from straight: 0 means collinear, 180 means a spike.
        cosang = float(np.dot(prev_v, next_v)) / (ln_p * ln_n)
        cosang = max(-1.0, min(1.0, cosang))
        if cosang < cos_limit:
            corners.add(i)
    return corners


def _quad_extrema_params(p0, p1, p2) -> list[float]:
    """Parameters in (0, 1) where a quadratic Bezier reaches an axis extreme."""
    out: list[float] = []
    for a0, a1, a2 in ((p0[0], p1[0], p2[0]), (p0[1], p1[1], p2[1])):
        denom = a0 - 2.0 * a1 + a2
        if abs(denom) < 1e-12:
            continue
        t = (a0 - a1) / denom
        if 1e-6 < t < 1.0 - 1e-6:
            out.append(t)
    return sorted(set(out))


def _split_quad(p0, p1, p2, t):
    """de Casteljau split of a quadratic at t -> (left, right) control triples."""
    a = (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
    b = (p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t)
    m = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    return (p0, a, m), (m, b, p2)


def insert_extrema(points: list[tuple[float, float]], on_flags: list[bool]):
    """Add on-curve points where each quadratic segment reaches an extreme.

    Fonts are expected to carry on-curve points at the top, bottom, left and
    right of every curve. Hinting relies on them, and editors such as Glyphs
    and FontForge report their absence as an error. The B-spline written by
    draw_contour_quadratic has none except at corners, so they are added here.
    """
    n = len(points)
    if n < 3:
        return points, on_flags
    # Expand to explicit on-curve points: TrueType implies one midway between
    # consecutive off-curve points.
    seq: list[tuple[tuple[float, float], bool]] = []
    for i in range(n):
        pt, on = points[i], on_flags[i]
        if not on and not on_flags[(i - 1) % n]:
            prev = points[(i - 1) % n]
            seq.append((((prev[0] + pt[0]) / 2.0, (prev[1] + pt[1]) / 2.0), True))
        seq.append((pt, on))
    if not any(on for _, on in seq):
        return points, on_flags

    # Rotate so the contour starts on-curve, then walk segment by segment.
    start = next(i for i, (_, on) in enumerate(seq) if on)
    seq = seq[start:] + seq[:start]
    out_pts: list[tuple[float, float]] = []
    out_on: list[bool] = []
    m = len(seq)
    i = 0
    while i < m:
        pt, on = seq[i]
        if on:
            out_pts.append(pt)
            out_on.append(True)
            nxt = seq[(i + 1) % m]
            if not nxt[1]:
                end = seq[(i + 2) % m][0]
                p0, p1, p2 = pt, nxt[0], end
                ts = _quad_extrema_params(p0, p1, p2)
                if ts:
                    cur = (p0, p1, p2)
                    prev_t = 0.0
                    for t in ts:
                        local = (t - prev_t) / (1.0 - prev_t)
                        left, cur = _split_quad(cur[0], cur[1], cur[2], local)
                        out_pts.append(left[1]); out_on.append(False)
                        out_pts.append(left[2]); out_on.append(True)
                        prev_t = t
                    out_pts.append(cur[1]); out_on.append(False)
                else:
                    out_pts.append(p1); out_on.append(False)
                i += 2
                continue
        i += 1
    return out_pts, out_on


def draw_contour_quadratic(pen, pts: list[tuple[float, float]], corners: set[int],
                           add_extrema: bool = True) -> None:
    """Emit one closed contour as a TrueType quadratic B-spline.

    Vertices marked as corners are written as on-curve points so they stay sharp.
    Every other vertex is an off-curve control point; TrueType implies an on-curve
    point midway between consecutive off-curve points, which is exactly the limit
    curve Chaikin subdivision converges to. The result is the same shape the old
    polygon approximated, with real curves instead of straight facets.

    With add_extrema set, on-curve points are also placed where each curve reaches
    its top, bottom, left or right, which hinting needs and font editors expect.
    """
    n = len(pts)
    if n < 3:
        return
    on_flags = [i in corners for i in range(n)]
    if add_extrema:
        pts, on_flags = insert_extrema(list(pts), on_flags)
        n = len(pts)
        if n < 3:
            return

    if not any(on_flags):
        pen.qCurveTo(*pts, None)
        pen.closePath()
        return

    start = on_flags.index(True)
    pen.moveTo(pts[start])
    pending: list[tuple[float, float]] = []
    for step in range(1, n + 1):
        idx = (start + step) % n
        pt = pts[idx]
        if on_flags[idx]:
            if pending:
                pen.qCurveTo(*pending, pt)
                pending = []
            else:
                pen.lineTo(pt)
        else:
            pending.append(pt)
    if pending:
        pen.qCurveTo(*pending, pts[start])
    pen.closePath()


# Characters that can be built from glyphs the atlas already contains, so they
# cost no generation. Each entry: glyph name -> (codepoint, source char, recipe).
DERIVED_GLYPHS: dict[str, tuple[int, str, str]] = {
    "quotesingle":      (0x0027, ",", "raise"),
    "quoteright":       (0x2019, ",", "raise"),
    "quoteleft":        (0x2018, ",", "raise-flip"),
    "quotedblright":    (0x201D, ",", "raise-double"),
    "quotedblleft":     (0x201C, ",", "raise-flip-double"),
    "endash":           (0x2013, "-", "widen-1.6"),
    "emdash":           (0x2014, "-", "widen-2.4"),
    "ellipsis":         (0x2026, ".", "triple"),
    "periodcentered":   (0x00B7, ".", "raise-half"),
}


class _DrawableGlyph:
    """Adapter so TTGlyphPen can decompose a component that carries a transform."""

    def __init__(self, glyph, table):
        self._glyph = glyph
        self._table = table

    def draw(self, pen):
        self._glyph.draw(pen, self._table)


def build_derived_glyphs(glyph_dict, metrics, charset, upm, cap_height):
    """Create composite glyphs for characters derivable from existing ones.

    A raised comma is the standard way to draw an apostrophe, and repeating it
    gives the quotation marks; dashes are a stretched hyphen and the ellipsis is
    three periods. Each result is a real composite referencing the source glyph,
    so it keeps the face's own shape and follows any later edit to it.
    """
    made: dict[str, tuple[int, int, int]] = {}
    drawable = {n: _DrawableGlyph(g, glyph_dict) for n, g in glyph_dict.items()}
    # Measure the cap height from the drawn letters themselves. The cap_height
    # carried through from metrics normalisation is in atlas pixels, not font
    # units, so it cannot be compared against a glyph's yMax.
    caps = [getattr(glyph_dict[c], "yMax", None) for c in "HEFTILABDMNPRU"
            if c in glyph_dict and getattr(glyph_dict[c], "numberOfContours", 0) > 0]
    caps = [c for c in caps if c is not None]
    top = int(max(caps)) if caps else int(upm * 0.7)
    for name, (code, srcchar, recipe) in DERIVED_GLYPHS.items():
        if srcchar not in charset or srcchar not in glyph_dict:
            continue
        src = glyph_dict[srcchar]
        src_adv, src_lsb = metrics[srcchar]
        y_max = getattr(src, "yMax", None)
        if y_max is None:
            continue
        pen = TTGlyphPen(drawable)
        lift = max(0, top - int(y_max))
        if recipe == "raise":
            pen.addComponent(srcchar, (1, 0, 0, 1, 0, lift))
            adv = src_adv
        elif recipe == "raise-half":
            pen.addComponent(srcchar, (1, 0, 0, 1, 0, max(0, top // 2 - int(y_max))))
            adv = src_adv
        elif recipe == "raise-flip":
            # 180 degree turn about the glyph's own box, then lifted.
            pen.addComponent(srcchar, (-1, 0, 0, -1, src_adv, int(y_max) + lift + int(y_max)))
            adv = src_adv
        elif recipe in ("raise-double", "raise-flip-double"):
            gap = max(int(src_adv * 0.15), 1)
            if recipe == "raise-double":
                pen.addComponent(srcchar, (1, 0, 0, 1, 0, lift))
                pen.addComponent(srcchar, (1, 0, 0, 1, src_adv + gap, lift))
            else:
                flip_y = int(y_max) + lift + int(y_max)
                pen.addComponent(srcchar, (-1, 0, 0, -1, src_adv, flip_y))
                pen.addComponent(srcchar, (-1, 0, 0, -1, src_adv * 2 + gap, flip_y))
            adv = src_adv * 2 + gap
        elif recipe.startswith("widen-"):
            factor = float(recipe.split("-", 1)[1])
            pen.addComponent(srcchar, (factor, 0, 0, 1, 0, 0))
            adv = int(src_adv * factor)
        elif recipe == "triple":
            gap = max(int(src_adv * 0.1), 1)
            step = src_adv + gap
            for i in range(3):
                pen.addComponent(srcchar, (1, 0, 0, 1, step * i, 0))
            adv = step * 3
        else:
            continue
        glyph_dict[name] = pen.glyph()
        metrics[name] = (adv, src_lsb)
        made[name] = (code, adv, src_lsb)
    return made


def draw_glyph_fixed_grid(
    pen: TTGlyphPen, 
    contours: list[np.ndarray], 
    cell_bbox: tuple[int, int, int, int] | None, # Опционально для ширины
    scale: float, 
    side_bearing: int,
    cell_height: int,
    pixel_baseline: float,
    cell_width_ref: int,
    y_shift_px: float = 0.0,
    align_mode: str = "geometric",
    visual_center_x: float | None = None,
    use_curves: bool = True,
    corner_angle: float = 72.0,
    preserve_texture: bool = True,
    texture_window: int = 3,
    texture_ratio: float = 0.4,
) -> int:
    """
    Рисует глиф, полагаясь на координаты внутри ячейки, а не на bbox глифа.
    Это предотвращает "пляску" букв.
    """
    
    # Y-координата базовой линии в пикселях картинки (сверху вниз)
    # pixel_baseline is in cell-local pixel coords (Y down from top).

    if not contours:
        return int(cell_width_ref * scale * 0.5)

    # Compute glyph bounds in cell-local coordinates.
    g_min_x = float("inf")
    g_max_x = float("-inf")
    for contour in contours:
        xs = contour[:, 0]
        g_min_x = min(g_min_x, xs.min())
        g_max_x = max(g_max_x, xs.max())
    content_width = max(0.0, g_max_x - g_min_x)

    x_anchor = g_min_x
    if align_mode == "visual" and visual_center_x is not None:
        # Keep advance width from geometric bounds, but center by visual mass.
        x_anchor = float(visual_center_x) - (content_width * 0.5)
        # Keep optical corrections within the available side bearings.
        limit = side_bearing / max(scale, 1e-9)
        x_anchor = float(np.clip(x_anchor, g_min_x - limit, g_min_x + limit))

    for contour in contours:
        # contour points are in cell-local coordinates (0..cell_w, 0..cell_h)
        # Convert to TTF coords (Y up). 0 is the baseline.
        # Formula: (pixel_baseline - y) * scale
        placed = [
            (
                (pt[0] - x_anchor) * scale + side_bearing,
                (pixel_baseline - (pt[1] - y_shift_px)) * scale,
            )
            for pt in contour
        ]
        if use_curves and len(placed) >= 3:
            arr = np.asarray(placed, dtype=float)
            corners = detect_corners(arr, corner_angle)
            if preserve_texture:
                # Textured stretches stay literal; smooth stretches become curves.
                corners = corners | detect_texture(arr, texture_window, texture_ratio)
            draw_contour_quadratic(pen, placed, corners)
        else:
            pen.moveTo(placed[0])
            for px, py in placed[1:]:
                pen.lineTo((px, py))
            pen.closePath()
    
    # Advance width: ширина контента + боковые отступы
    # Либо фиксированная ширина ячейки, если шрифт моноширинный
    content_width = max(0.0, g_max_x - g_min_x)
    
    # Если хотим "плотный" шрифт, берем ширину контента.
    # Если хотим, как в атласе (моноширинно), берем cell_width_ref.
    # Обычно для Flux атласов лучше брать контент + bearing, иначе пробелы огромные.
    return int(content_width * scale + 2 * side_bearing)


def visual_centroid_from_cell(cell_img: Image.Image, invert: bool, threshold: int) -> tuple[float, float] | None:
    arr = np.array(cell_img.convert("L"))
    if invert:
        fg = arr < threshold
    else:
        fg = arr > threshold
    ys, xs = np.where(fg)
    if xs.size == 0:
        return None
    return (float(xs.mean()) + 0.5, float(ys.mean()) + 0.5)

def contours_bounds(contours: list[np.ndarray]) -> tuple[float, float, float, float] | None:
    if not contours:
        return None
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    for contour in contours:
        if contour.size == 0:
            continue
        xs = contour[:, 0]
        ys = contour[:, 1]
        min_x = min(min_x, float(xs.min()))
        min_y = min(min_y, float(ys.min()))
        max_x = max(max_x, float(xs.max()))
        max_y = max(max_y, float(ys.max()))
    if min_x == float("inf"):
        return None
    return (min_x, min_y, max_x, max_y)


def clean_cell_components(
    cell_img: Image.Image,
    invert: bool,
    threshold: int,
    keep_components: int,
    min_component_area: int,
    center_bias: float,
    core_overlap_min: float,
    core_box: tuple[int, int, int, int] | None = None,
    hairline_floor: float = 0.0,
    source_px: float = 1.0,
    context: Image.Image | None = None,
) -> Image.Image:
    arr = np.array(cell_img.convert("L"), dtype=np.uint8)
    bg_val = 255 if invert else 0
    if invert:
        fg = arr < threshold
    else:
        fg = arr > threshold
    has_hairlines = False
    if hairline_floor > 0:
        # Hairlines are gray, so the threshold alone would clean them away.
        wide = np.asarray(cell_img if context is None else context, dtype=np.float32) / 255.0
        thin = keep_hairlines(1.0 - wide if invert else wide, 0.5, source_px, hairline_floor) >= 0.5
        my, mx = (thin.shape[0] - fg.shape[0]) // 2, (thin.shape[1] - fg.shape[1]) // 2
        thin = thin[my:my + fg.shape[0], mx:mx + fg.shape[1]] & ~fg
        fg = fg | thin
        has_hairlines = bool(thin.any())

    if not np.any(fg):
        return Image.fromarray(np.full_like(arr, bg_val, dtype=np.uint8), mode="L")

    if has_hairlines:
        # A faint stroke can still have a gap. Count pieces about a source pixel
        # apart as one, or the component limit throws half a letter away.
        joined = distance_transform_edt(~fg) <= max(1.0, 1.5 * source_px)
        labels = np.where(fg, measure.label(joined, connectivity=2), 0)
    else:
        labels = measure.label(fg, connectivity=2)
    if labels.max() <= 0:
        return Image.fromarray(np.full_like(arr, bg_val, dtype=np.uint8), mode="L")

    h, w = fg.shape
    if core_box is None:
        core_box = (0, 0, w, h)
    core_x0, core_y0, core_x1, core_y1 = core_box
    core_x0 = max(0, min(w, int(core_x0)))
    core_y0 = max(0, min(h, int(core_y0)))
    core_x1 = max(core_x0, min(w, int(core_x1)))
    core_y1 = max(core_y0, min(h, int(core_y1)))
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    diag = max(1.0, math.hypot(cx, cy))

    candidates_core: list[tuple[float, int]] = []
    for region in measure.regionprops(labels):
        area = int(region.area)
        if area < int(min_component_area):
            continue
        label_id = int(region.label)
        region_mask = labels == label_id
        core_overlap = int(region_mask[core_y0:core_y1, core_x0:core_x1].sum())
        overlap_ratio = float(core_overlap) / float(area) if area > 0 else 0.0
        intersects_core = overlap_ratio >= float(core_overlap_min)
        ry, rx = region.centroid
        dist_norm = float(math.hypot(float(rx) - cx, float(ry) - cy) / diag)
        score = float(area) * (1.0 - float(center_bias) * dist_norm)
        if intersects_core:
            candidates_core.append((score, label_id))

    if candidates_core:
        candidates_core.sort(key=lambda x: x[0], reverse=True)
        keep_labels = {label for _, label in candidates_core[: max(1, int(keep_components))]}
    else:
        # Do not resurrect rejected noise or steal a neighbor for an empty cell.
        keep_labels = set()

    cleaned = np.isin(labels, list(keep_labels))
    # Retain the grayscale fringe belonging to a kept component. Thresholding
    # it away creates a staircase before the contour tracer even starts.
    fringe = max(2.0, 1.5 * source_px) if hairline_floor > 0 else 2.0
    distance, nearest = distance_transform_edt(labels == 0, return_indices=True)
    nearest_labels = labels[tuple(nearest)]
    cleaned |= (labels == 0) & (distance <= fringe) & np.isin(nearest_labels, list(keep_labels))
    out = np.full_like(arr, bg_val, dtype=np.uint8)
    out[cleaned] = arr[cleaned]
    return Image.fromarray(out, mode="L")


def component_limit_for_char(ch: str, max_keep: int) -> int:
    multi = {
        "%",
        "=",
        '"',
        "'",
        "*",
        "+",
        "i",
        "j",
        ":",
        ";",
        "!",
        "?",
        "A",
        "B",
        "E",
        "F",
        "H",
        "K",
        "R",
        "X",
        "Z",
        "a",
        "b",
        "e",
        "f",
        "h",
        "k",
        "r",
        "x",
        "z",
    }
    recommended_min = 2 if ch in multi else 1
    return max(1, max(int(max_keep), recommended_min))


def main() -> None:
    parser = argparse.ArgumentParser(description="Flux Grid to TTF (Fixed Alignment)")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--font-name", default="FluxFont")
    parser.add_argument("--language", choices=PRESET_CHARSETS, default="latin")
    parser.add_argument("--charset", default=None)
    parser.add_argument("--derive-extras", action="store_true",
                        help="Add apostrophes, quotes, dashes and the ellipsis as composites built from the comma, hyphen and period already in the atlas.")
    parser.add_argument("--metrics-mode", choices=["normalized", "legacy"], default="normalized",
                        help="Normalize letter heights and baselines, or retain atlas placement.")
    parser.add_argument("--debug-dir", default=None)
    parser.add_argument("--canvas", type=int, default=2048)

    # Grid override
    parser.add_argument("--cols", type=int, default=None, help="Force number of columns")
    parser.add_argument("--rows", type=int, default=None, help="Force number of rows")

    # Metrics
    parser.add_argument("--upm", type=int, default=1024)
    parser.add_argument("--side-bearing", type=int, default=40)
    parser.add_argument(
        "--align-mode",
        choices=["geometric", "visual"],
        default="geometric",
        help="Horizontal alignment mode: geometric bbox-left or visual centroid-center.",
    )
    parser.add_argument("--baseline-ratio", type=float, default=0.75, help="Where is the baseline in the cell (0.0 top, 1.0 bottom)")
    parser.add_argument("--baseline-mode", choices=["fixed", "auto"], default="fixed", help="Baseline mode for grid alignment.")
    parser.add_argument("--baseline-quantile", type=float, default=0.9, help="Quantile for auto baseline (0..1).")
    parser.add_argument("--baseline-min-pixels", type=int, default=20, help="Min pixels to trust auto baseline in a cell.")
    parser.add_argument("--padding", type=float, default=0.1, help="Visual padding ratio in em units.")
    parser.add_argument(
        "--descender-chars",
        default="gjpqy",
        help="Characters to lift slightly to reduce descender clipping.",
    )
    parser.add_argument(
        "--descender-lift",
        type=float,
        default=0.02,
        help="Lift amount for descender chars as a fraction of cell height.",
    )
    parser.add_argument(
        "--glyph-post-scale",
        type=float,
        default=None,
        help="Optional final glyph scale multiplier before TTF save (e.g. 1.1).",
    )
    parser.add_argument(
        "--clean-components",
        action="store_true",
        help="Clean per-cell connected components to remove small neighbor leaks.",
    )
    parser.add_argument(
        "--keep-components",
        type=int,
        default=3,
        help="How many connected components to keep per cell (for clean-components).",
    )
    parser.add_argument(
        "--min-component-area",
        type=int,
        default=6,
        help="Minimum connected-component area in pixels (for clean-components).",
    )
    parser.add_argument(
        "--component-center-bias",
        type=float,
        default=0.25,
        help="Center preference when ranking components, 0..1 (for clean-components).",
    )
    parser.add_argument(
        "--cell-bleed",
        type=float,
        default=0.08,
        help="Extra margin around each cell for contour extraction, as a fraction of cell size.",
    )
    parser.add_argument(
        "--cell-bleed-max",
        type=int,
        default=24,
        help="Maximum bleed in pixels around each cell.",
    )
    parser.add_argument(
        "--core-overlap-min",
        type=float,
        default=0.25,
        help="Minimum fraction of component area that must lie inside the core cell box.",
    )

    # Vectorization
    parser.add_argument("--threshold", type=int, default=127)
    parser.add_argument("--contour-level", type=float, default=0.5)
    parser.add_argument("--hairline-floor", type=float, default=0.2,
                        help="Keep strokes thinner than a pixel whose ink peaks above this share of full black; 0 traces at --contour-level only.")
    parser.add_argument("--simplify", type=float, default=0.25, help="Contour tolerance in source pixels.")
    parser.add_argument("--no-curves", dest="curves", action="store_false",
                        help="Emit straight-line outlines instead of quadratic curves (legacy).")
    parser.set_defaults(curves=True)
    parser.add_argument("--no-preserve-texture", dest="preserve_texture", action="store_false",
                        help="Curve every smooth-looking run, including pen and brush texture.")
    parser.set_defaults(preserve_texture=True)
    parser.add_argument("--texture-window", type=int, default=3,
                        help="Half-width in vertices of the window used to spot texture.")
    parser.add_argument("--texture-ratio", type=float, default=0.4,
                        help="Share of turn-direction flips in that window that counts as texture.")
    parser.add_argument("--corner-angle", type=float, default=72.0,
                        help="Deviation angle in degrees above which a vertex stays a sharp corner.")
    parser.add_argument("--edge-blur", type=float, default=0.45, help="Edge smoothing radius in source pixels.")
    parser.add_argument("--pre-upscale", default="auto",
                        help="Enlarge the atlas before tracing: a number, 1 to disable, or auto to reach --target-cell-px.")
    parser.add_argument("--target-cell-px", type=int, default=560,
                        help="Cell size in pixels that --pre-upscale auto aims for.")
    parser.add_argument("--max-pixels", type=int, default=80_000_000,
                        help="Ceiling on the enlarged atlas, to bound memory.")
    parser.add_argument("--trace-scale", type=int, default=1,
                        help="Enlarge each cell inside the tracer. Superseded by --pre-upscale, which fits the grid and baselines at the higher resolution too.")
    parser.add_argument("--trace-blur", type=float, default=1.0)
    parser.add_argument("--smooth-iters", type=int, default=2)
    parser.add_argument("--invert", action="store_true", help="Force inversion before tracing.")
    parser.add_argument("--no-auto-invert", action="store_true", help="Disable auto inversion from background.")

    # Legacy args ignored but kept for compatibility with pipeline
    parser.add_argument("--vectorize", default="contours")
    parser.add_argument("--fixed-metrics", action="store_true")

    args = parser.parse_args()
    if args.charset is None:
        args.charset = PRESET_CHARSETS[args.language]
    if not args.charset or len(set(args.charset)) != len(args.charset):
        parser.error("charset must be nonempty and contain no duplicate characters")
    if (args.cols is None) != (args.rows is None):
        parser.error("--cols and --rows must be specified together")
    if args.cols is not None and (min(args.cols, args.rows) < 1 or args.cols * args.rows < len(args.charset)):
        parser.error("grid must have positive dimensions and fit the charset")
    if args.upm < 16 or args.upm > 16384 or args.side_bearing < 0:
        parser.error("upm must be in [16, 16384] and side-bearing must be nonnegative")
    if args.trace_scale < 1 or min(args.edge_blur, args.trace_blur, args.simplify, args.smooth_iters) < 0:
        parser.error("trace-scale must be >= 1; smoothing parameters must be nonnegative")
    if not 0 < args.contour_level < 1 or not 0 <= args.threshold <= 255:
        parser.error("contour-level must be in (0, 1); threshold must be in [0, 255]")
    if not 0 <= args.hairline_floor < 1:
        parser.error("hairline-floor must be in [0, 1)")
    if not 0 <= args.baseline_quantile <= 1:
        parser.error("baseline-quantile must be in [0, 1]")

    if not (0 < args.baseline_ratio < 1):
        raise SystemExit("baseline-ratio must be between 0 and 1")
    if args.padding < 0 or args.padding >= 0.5:
        raise SystemExit("padding must be in [0, 0.5)")
    if args.descender_lift < 0:
        raise SystemExit("descender-lift must be >= 0")
    if args.glyph_post_scale is not None and args.glyph_post_scale <= 0:
        raise SystemExit("glyph-post-scale must be > 0")
    if args.keep_components < 1:
        raise SystemExit("keep-components must be >= 1")
    if args.min_component_area < 1:
        raise SystemExit("min-component-area must be >= 1")
    if args.component_center_bias < 0 or args.component_center_bias > 1:
        raise SystemExit("component-center-bias must be in [0, 1]")
    if args.cell_bleed < 0:
        raise SystemExit("cell-bleed must be >= 0")
    if args.cell_bleed_max < 0:
        raise SystemExit("cell-bleed-max must be >= 0")
    if args.core_overlap_min < 0 or args.core_overlap_min > 1:
        raise SystemExit("core-overlap-min must be in [0, 1]")

    image_path = Path(args.image)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(image_path).convert("L")
    if args.pre_upscale == "auto":
        factor = auto_upscale_factor(img, len(args.charset), args.target_cell_px)
    else:
        factor = float(args.pre_upscale)
    source_px = 1.0
    if factor > 1.0:
        before = img.size
        img, applied = upscale_for_tracing(img, factor, args.max_pixels)
        source_px = max(1.0, applied)
        if applied > 1.0:
            print(f"Pre-upscale: {before[0]}x{before[1]} -> {img.width}x{img.height} ({applied:.2f}x)")
    bg_is_white = detect_background_is_white(img)
    invert = args.invert or (not args.no_auto_invert and bg_is_white)

    if args.cols and args.rows:
        cols, rows = args.cols, args.rows
        cell_size = min(img.width // cols, img.height // rows)
        cell_w = cell_size
        cell_h = cell_size
        offset_x = (img.width - cell_size * cols) // 2
        offset_y = (img.height - cell_size * rows) // 2
    else:
        cols, rows, cell_size_sq, offset_x, offset_y = compute_grid(len(args.charset), img.width, img.height)
        cell_w = cell_size_sq
        cell_h = cell_size_sq

    print(f"Grid: {cols}x{rows}, Cell: {cell_w}x{cell_h}")
    if min(cell_w, cell_h) < 1:
        parser.error("image is too small for the requested grid")

    row_baselines: dict[int, float] = {}
    baseline_ratio_used = args.baseline_ratio
    if args.baseline_mode == "auto":
        per_row: dict[int, list[float]] = {r: [] for r in range(rows)}
        for idx, _ch in enumerate(args.charset):
            row = idx // cols
            col = idx % cols
            x0 = offset_x + col * cell_w
            y0 = offset_y + row * cell_h
            cell_img = img.crop((x0, y0, x0 + cell_w, y0 + cell_h))
            baseline = baseline_from_cell(
                cell_img, invert, args.threshold, args.baseline_quantile, args.baseline_min_pixels
            )
            if baseline is not None:
                per_row[row].append(baseline)
        for row, vals in per_row.items():
            if vals:
                row_baselines[row] = float(np.median(vals))
        if row_baselines:
            baseline_ratio_used = float(np.median(list(row_baselines.values()))) / float(cell_h)

    descender_chars = set(args.descender_chars or "")
    glyph_entries: list[dict] = []
    max_above = 0.0
    max_below = 0.0

    for idx, ch in enumerate(args.charset):
        row = idx // cols
        col = idx % cols
        x0 = offset_x + col * cell_w
        y0 = offset_y + row * cell_h
        bleed = min(int(round(cell_h * args.cell_bleed)), int(args.cell_bleed_max))
        ex0 = max(0, x0 - bleed)
        ey0 = max(0, y0 - bleed)
        ex1 = min(img.width, x0 + cell_w + bleed)
        ey1 = min(img.height, y0 + cell_h + bleed)
        cell_img = img.crop((ex0, ey0, ex1, ey1))
        context = None
        if args.hairline_floor > 0:
            margin = 3 + int(np.ceil(4 * source_px))
            context = Image.new("L", (cell_img.width + 2 * margin, cell_img.height + 2 * margin), 255 if invert else 0)
            box = (max(0, ex0 - margin), max(0, ey0 - margin), min(img.width, ex1 + margin), min(img.height, ey1 + margin))
            context.paste(img.crop(box), (box[0] - ex0 + margin, box[1] - ey0 + margin))
        contour_invert = invert
        if args.clean_components:
            cell_img = clean_cell_components(
                cell_img=cell_img,
                invert=invert,
                threshold=args.threshold,
                keep_components=component_limit_for_char(ch, args.keep_components),
                min_component_area=args.min_component_area,
                center_bias=args.component_center_bias,
                core_overlap_min=args.core_overlap_min,
                core_box=(x0 - ex0, y0 - ey0, x0 - ex0 + cell_w, y0 - ey0 + cell_h),
                hairline_floor=args.hairline_floor,
                source_px=source_px,
                context=context,
            )
            context = None  # the cleaned cell has no neighbors left to misjudge
            contour_invert = invert

        contours, _ = contours_from_image(
            cell_img,
            level=args.contour_level,
            simplify=args.simplify,
            trace_scale=args.trace_scale,
            trace_blur=args.trace_blur,
            smooth_iters=args.smooth_iters,
            invert=contour_invert,
            edge_blur=args.edge_blur,
            skip_smoothing=args.curves,
            hairline_floor=args.hairline_floor,
            source_px=source_px,
            context=context,
            bleed=(x0 - ex0, y0 - ey0, ex1 - x0 - cell_w, ey1 - y0 - cell_h),
        )
        visual_center_x = None
        visual_centroid = visual_centroid_from_cell(cell_img, contour_invert, args.threshold)
        if visual_centroid is not None:
            vcx, _vcy = visual_centroid
            visual_center_x = float(vcx)
        if ex0 != x0 or ey0 != y0:
            dx = float(ex0 - x0)
            dy = float(ey0 - y0)
            shifted: list[np.ndarray] = []
            for contour in contours:
                pts = contour.copy()
                pts[:, 0] += dx
                pts[:, 1] += dy
                shifted.append(pts)
            contours = shifted
            if visual_center_x is not None:
                visual_center_x += dx

        baseline_px = float(row_baselines.get(row, cell_h * baseline_ratio_used))
        y_shift_px = float(cell_h * args.descender_lift) if ch in descender_chars else 0.0

        bounds = contours_bounds(contours)
        if bounds is not None:
            _, min_y, _, max_y = bounds
            min_y -= y_shift_px
            max_y -= y_shift_px
            max_above = max(max_above, max(0.0, baseline_px - min_y))
            max_below = max(max_below, max(0.0, max_y - baseline_px))

        glyph_entries.append(
            {
                "char": ch,
                "row": row,
                "contours": contours,
                "baseline_px": baseline_px,
                "y_shift_px": y_shift_px,
                "visual_center_x": visual_center_x,
            }
        )

    cap_height = x_height = None
    if args.metrics_mode == "normalized":
        cap_height, x_height = normalize_metrics(glyph_entries)
        max_above = max_below = 0.0
        for entry in glyph_entries:
            bounds = contours_bounds(entry["contours"])
            if bounds is not None:
                max_above = max(max_above, -bounds[1])
                max_below = max(max_below, bounds[3])

    fallback_scale = args.upm / float(cell_h) * (1.0 - args.padding)
    padding_units = int(args.upm * args.padding)
    usable_upm = args.upm - 2 * padding_units
    total_height = max_above + max_below

    if total_height > 0 and usable_upm > 0:
        scale = usable_upm / total_height
        ascent = max(1, int(max_above * scale + padding_units))
        descent = -max(1, int(max_below * scale + padding_units))
    else:
        scale = fallback_scale
        ascent = max(1, int(args.upm * baseline_ratio_used))
        descent = -max(1, int(args.upm * (1.0 - baseline_ratio_used)))

    glyph_post_scale = args.glyph_post_scale if args.glyph_post_scale is not None else 1.0
    if glyph_post_scale != 1.0:
        scale *= glyph_post_scale
        ascent = max(1, int(ascent * glyph_post_scale))
        descent = -max(1, int(abs(descent) * glyph_post_scale))

    font_name = str(args.font_name).strip() or "FluxFont"
    ps_name = "-".join(font_name.split())
    out_file_stem = "_".join(font_name.split())

    fb = FontBuilder(args.upm, isTTF=True)
    glyph_order = [".notdef"] + list(args.charset)
    derived_names = [n for n, (_, srcchar, _) in DERIVED_GLYPHS.items()
                     if args.derive_extras and srcchar in args.charset]
    glyph_order += derived_names
    has_space = " " in args.charset
    if not has_space:
        glyph_order.append("space")
    fb.setupGlyphOrder(glyph_order)
    fb.setupNameTable(
        dict(
            familyName=font_name,
            styleName="Regular",
            uniqueFontIdentifier=font_name,
            fullName=font_name,
            psName=ps_name,
            version="Version 1.0",
        )
    )
    # Use post format 3.0 to avoid latin-1 glyph-name constraints.
    fb.setupPost(keepGlyphNames=False)

    glyph_dict = {}
    metrics = {}

    pen = TTGlyphPen(None)
    pen.moveTo((50, 0))
    pen.lineTo((50, ascent - padding_units))
    pen.lineTo((450, ascent - padding_units))
    pen.lineTo((450, 0))
    pen.closePath()
    glyph_dict[".notdef"] = pen.glyph()
    metrics[".notdef"] = (500, 50)

    for glyph_entry in glyph_entries:
        ch = glyph_entry["char"]
        contours = glyph_entry["contours"]

        pen = TTGlyphPen(None)
        advance = draw_glyph_fixed_grid(
            pen,
            contours,
            None,
            scale,
            args.side_bearing,
            cell_h,
            glyph_entry["baseline_px"],
            cell_w,
            y_shift_px=glyph_entry["y_shift_px"],
            align_mode=args.align_mode,
            visual_center_x=glyph_entry.get("visual_center_x", None),
            use_curves=args.curves,
            corner_angle=args.corner_angle,
            preserve_texture=args.preserve_texture,
            texture_window=args.texture_window,
            texture_ratio=args.texture_ratio,
        )

        glyph_dict[ch] = pen.glyph()
        glyph_dict[ch].recalcBounds(None)
        metrics[ch] = (advance, getattr(glyph_dict[ch], "xMin", 0))

    if not has_space:
        space_pen = TTGlyphPen(None)
        glyph_dict["space"] = space_pen.glyph()
        space_advance = max(int(args.upm * 0.33), args.side_bearing * 2)
        metrics["space"] = (space_advance, 0)

    derived_made = {}
    if args.derive_extras:
        derived_made = build_derived_glyphs(glyph_dict, metrics, args.charset, args.upm, cap_height)
        for name in derived_names:
            if name not in glyph_dict:
                pen_empty = TTGlyphPen(None)
                glyph_dict[name] = pen_empty.glyph()
                metrics[name] = (0, 0)
        print(f"Derived {len(derived_made)} extra glyphs: {', '.join(sorted(derived_made))}")

    fb.setupGlyf(glyph_dict)
    cmap = {ord(c): c for c in args.charset}
    for name, (code, _adv, _lsb) in derived_made.items():
        cmap.setdefault(code, name)
    if not has_space:
        cmap[ord(" ")] = "space"
    fb.setupCharacterMap(cmap)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupOS2(
        version=4,
        sTypoAscender=ascent,
        sTypoDescender=descent,
        usWinAscent=ascent,
        usWinDescent=abs(descent),
        sTypoLineGap=0,
        fsSelection=0xC0,  # Regular + USE_TYPO_METRICS, consistent line layout.
        sCapHeight=round(cap_height * scale) if cap_height else 0,
        sxHeight=round(x_height * scale) if x_height else 0,
    )

    out_path = output_dir / f"{out_file_stem}.ttf"
    fb.save(out_path)
    print(f"Saved: {out_path}")
    if args.debug_dir:
        debug_dir = Path(args.debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        report = {"font": font_name, "ascent": ascent, "descent": descent, "glyphs": {}}
        for ch in args.charset:
            glyph = glyph_dict[ch]
            report["glyphs"][ch] = {
                "advance": metrics[ch][0], "lsb": metrics[ch][1],
                "bounds": [getattr(glyph, name, 0) for name in ("xMin", "yMin", "xMax", "yMax")],
                "contours": glyph.numberOfContours,
            }
        (debug_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

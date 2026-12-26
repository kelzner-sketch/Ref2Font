"""Fit-to-tracing-image: measure a built font against the photo it came from.

Renders each glyph back at source resolution and reports how much of the ink
disagrees with the original atlas cell. Lower means a more faithful trace.
Uses the pipeline's own grid maths so the cells line up exactly.
"""
import sys, glob
import numpy as np
from PIL import Image, ImageFont, ImageDraw

sys.path.insert(0, ".")
from flux_grid_to_ttf import compute_grid
from scripts.atlas_to_ttf import PRESET_CHARSETS


def ink(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def cell_mask(atlas_arr, light_ink, cols, cell, ox, oy, idx):
    r, c = divmod(idx, cols)
    y0, x0 = oy + r * cell, ox + c * cell
    a = atlas_arr[y0:y0 + cell, x0:x0 + cell]
    return ink(a > 128 if light_ink else a < 128)


def glyph_mask(font_path, ch, px):
    f = ImageFont.truetype(font_path, px)
    img = Image.new("L", (px * 3, px * 3), 255)
    ImageDraw.Draw(img).text((px, px), ch, font=f, fill=0)
    return ink(np.asarray(img) < 128)


def score(a, b):
    """Disagreeing ink as a percentage of the two shapes' union."""
    h = max(a.shape[0], b.shape[0])
    w = max(a.shape[1], b.shape[1])
    ra = np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((w, h), Image.LANCZOS)) > 127
    rb = np.asarray(Image.fromarray(b.astype(np.uint8) * 255).resize((w, h), Image.LANCZOS)) > 127
    union = np.logical_or(ra, rb).sum()
    return None if union == 0 else 100.0 * np.logical_xor(ra, rb).sum() / union


def main():
    atlas_path = sys.argv[1]
    charset = PRESET_CHARSETS["latin"]
    atlas = Image.open(atlas_path).convert("L")
    arr = np.asarray(atlas)
    light = float(arr.mean()) < 128
    cols, rows, cell, ox, oy = compute_grid(len(charset), atlas.width, atlas.height)
    print(f"  grid {cols}x{rows} cell {cell} offset ({ox},{oy}), "
          f"{'light ink on dark' if light else 'dark ink on light'}")
    print(f"  {'font':<16}{'glyphs':>7}{'mean':>9}{'median':>9}{'worst':>9}")
    for pat in sys.argv[2:]:
        hits = sorted(glob.glob(pat))
        if not hits:
            print(f"  {pat}: not found"); continue
        fp = hits[0]
        scores = []
        for idx, ch in enumerate(charset):
            src = cell_mask(arr, light, cols, cell, ox, oy, idx)
            if src is None or src.size < 40:
                continue
            try:
                got = glyph_mask(fp, ch, 240)
            except Exception:
                continue
            if got is None:
                continue
            s = score(src, got)
            if s is not None:
                scores.append((s, ch))
        if scores:
            vals = sorted(v for v, _ in scores)
            worst = max(scores)
            print(f"  {fp.split('/')[-1]:<16}{len(vals):>7}{sum(vals)/len(vals):>8.2f}%"
                  f"{vals[len(vals)//2]:>8.2f}%{worst[0]:>8.2f}% ({worst[1]})")


if __name__ == "__main__":
    main()

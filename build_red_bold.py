import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from build_font import (
    ALPHABET,
    DIGITS,
    EXPORT_DIR,
    GODOT_DIR,
    LATIN_ALPHABET,
    LATIN_LOWER,
    LATIN_SHARED_MAP,
    LATIN_UNIQUE,
    LOWER_ALPHABET,
    PREVIEW_DIR,
    PUNCT_FILENAMES,
    PUNCTUATION_SPECS,
    make_parchment,
    pack_bmfont,
)

WORKSPACE = Path(__file__).resolve().parent
BLUE_DIR = EXPORT_DIR / "blue"
CAPITALS_DIR = EXPORT_DIR / "capitals"
RED_BOLD_DIR = EXPORT_DIR / "red_bold"

RED_INK_RGB = np.array([161.0, 49.0, 34.0], dtype=np.float32)  # #A13122


def dilate_elliptical_alpha(alpha_2x: np.ndarray, rx: int = 5, ry: int = 3) -> np.ndarray:
    """Dilate a 2D float/uint8 alpha array using an elliptical footprint via pure NumPy shift-max."""
    h, w = alpha_2x.shape
    padded = np.pad(alpha_2x, ((ry, ry), (rx, rx)), mode="constant", constant_values=0)
    out = np.zeros_like(alpha_2x)
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            if (dx / float(rx)) ** 2 + (dy / float(ry)) ** 2 <= 1.0:
                y0 = ry + dy
                x0 = rx + dx
                shifted = padded[y0 : y0 + h, x0 : x0 + w]
                out = np.maximum(out, shifted)
    return out


def make_red_bold_glyph(src_png: Path, pad_x: int = 10, rx: int = 5, ry: int = 3) -> Image.Image:
    """Convert a blue uncial RGBA glyph PNG into a medieval crimson bold glyph (#A13122)."""
    im = Image.open(src_png).convert("RGBA")
    w, h = im.size
    padded = Image.new("RGBA", (w + pad_x * 2, h), (0, 0, 0, 0))
    padded.alpha_composite(im, (pad_x, 0))

    pw, ph = padded.size
    up = padded.resize((pw * 2, ph * 2), Image.Resampling.LANCZOS)
    arr = np.array(up, dtype=np.float32)

    orig_alpha = arr[:, :, 3]
    # Compute subtle hand-painted luminance texture from opaque ink pixels only
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    opaque = orig_alpha > 200.0
    if np.any(opaque):
        med_lum = float(np.median(lum[opaque]))
        var = np.where(opaque, lum / max(1.0, med_lum), 1.0)
        var = np.clip(var, 0.84, 1.16)
    else:
        var = np.ones_like(orig_alpha)

    # Dilate alpha with elliptical calligraphic footprint (thicker stems, open counters)
    bold_alpha = dilate_elliptical_alpha(orig_alpha, rx=rx, ry=ry)
    bold_alpha_img = Image.fromarray(np.clip(bold_alpha, 0, 255).astype(np.uint8), "L")
    bold_alpha_img = bold_alpha_img.filter(ImageFilter.GaussianBlur(radius=0.6))

    # Build RGB at 2x without white background bleed
    rgb_2x = np.clip(RED_INK_RGB[None, None, :] * var[:, :, None], 0, 255).astype(np.uint8)
    rgba_2x = np.dstack([rgb_2x, np.array(bold_alpha_img, dtype=np.uint8)])

    out = Image.fromarray(rgba_2x, "RGBA").resize((pw, ph), Image.Resampling.LANCZOS)
    return out


def build_red_bold_previews(capitals: dict, blues: dict, red_bolds: dict):
    # 1. Red Bold 43-glyph showcase (8 columns x 6 rows)
    order = ALPHABET + [ch for ch, _, _, _ in PUNCTUATION_SPECS]
    cols, rows = 8, 6
    cell_w, cell_h = 195, 180
    gap = 24
    margin = 48
    w = margin * 2 + cols * cell_w + (cols - 1) * gap
    h = margin * 2 + rows * cell_h + (rows - 1) * gap
    bg = make_parchment(w, h)
    for idx, ch in enumerate(order):
        r, c = divmod(idx, cols)
        im = red_bolds[ch]
        scale = min(1.0, (cell_w - 10) / max(1, im.size[0]), (cell_h - 10) / max(1, im.size[1]))
        im_s = im.resize(
            (max(1, int(im.size[0] * scale)), max(1, int(im.size[1] * scale))),
            Image.Resampling.LANCZOS,
        )
        ox = margin + c * (cell_w + gap) + (cell_w - im_s.size[0]) // 2
        oy = margin + r * (cell_h + gap) + (cell_h - im_s.size[1]) // 2
        bg.alpha_composite(im_s, (ox, oy))
    bg.convert("RGB").save(PREVIEW_DIR / "alphabet_red_bold_sheet.png", "PNG")

    # 2. Authentic 3-style Shrek storybook preview:
    # Illuminated "О" + Red Bold "ДНАЖДЫ" + blue paragraph text with Red Bold sentence capitals
    pw, ph = 1600, 620
    page = make_parchment(pw, ph)
    drop_o = capitals["О"].resize((265, 265), Image.Resampling.LANCZOS)
    page.alpha_composite(drop_o, (70, 65))

    def draw_glyph_run(text: str, start_x: int, baseline_y: int, scale: float, mode: str):
        """mode: 'red_bold' (all red bold) or 'paragraph' (uppercase=red_bold, lowercase/punct=blue)."""
        cx = start_x
        for ch in text:
            if ch == " ":
                cx += int(68 * scale)
                continue
            if mode == "red_bold":
                key = ch.upper()
                im = red_bolds.get(key)
            else:
                if ch in red_bolds and ch.isupper():
                    im = red_bolds[ch]
                else:
                    im = blues.get(ch.upper(), blues.get(ch))
            if im is None:
                continue
            nw = max(1, int(round(im.size[0] * scale)))
            nh = max(1, int(round(im.size[1] * scale)))
            im_s = im.resize((nw, nh), Image.Resampling.LANCZOS)
            top_y = int(round(baseline_y - 188 * scale))
            page.alpha_composite(im_s, (cx, top_y))
            adv_trim = 24 if im in red_bolds.values() else 12
            cx += nw - int(adv_trim * scale)

    # Line 1: Red Bold "ДНАЖДЫ" next to illuminated "О" (like "ONCE" next to "O")
    draw_glyph_run("ДНАЖДЫ", 360, 212, scale=0.72, mode="red_bold")
    # Line 2: Paragraph text next to bottom of drop-cap
    draw_glyph_run("В далёком сказочном", 360, 326, scale=0.40, mode="paragraph")
    # Line 3 & 4: Full-width paragraph with Red Bold capitals, Cyrillic, Latin & Digits
    draw_glyph_run("царстве: Жила Принцесса!", 70, 442, scale=0.39, mode="paragraph")
    draw_glyph_run("Once upon a time 2026!", 70, 558, scale=0.40, mode="paragraph")

    page.convert("RGB").save(PREVIEW_DIR / "sample_storybook_3styles_preview.png", "PNG")

    # 3. Latin + Digits Red Bold sheet
    ld_order = LATIN_ALPHABET + DIGITS
    cols3, rows3 = 6, 6
    w3 = margin * 2 + cols3 * cell_w + (cols3 - 1) * gap
    h3 = margin * 2 + rows3 * cell_h + (rows3 - 1) * gap
    bg3 = make_parchment(w3, h3)
    for idx, ch in enumerate(ld_order):
        r, c = divmod(idx, cols3)
        im = red_bolds[ch]
        scale = min(1.0, (cell_w - 10) / max(1, im.size[0]), (cell_h - 10) / max(1, im.size[1]))
        im_s = im.resize(
            (max(1, int(im.size[0] * scale)), max(1, int(im.size[1] * scale))),
            Image.Resampling.LANCZOS,
        )
        ox = margin + c * (cell_w + gap) + (cell_w - im_s.size[0]) // 2
        oy = margin + r * (cell_h + gap) + (cell_h - im_s.size[1]) // 2
        bg3.alpha_composite(im_s, (ox, oy))
    bg3.convert("RGB").save(PREVIEW_DIR / "latin_digits_red_bold_sheet.png", "PNG")


def main():
    RED_BOLD_DIR.mkdir(parents=True, exist_ok=True)
    GODOT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    all_cap_keys = ALPHABET + LATIN_ALPHABET + DIGITS
    capitals = {ch: Image.open(CAPITALS_DIR / f"{ch}.png").convert("RGBA") for ch in all_cap_keys}
    blues = {}
    red_bolds = {}

    unique_alpha_digits = ALPHABET + LATIN_UNIQUE + DIGITS
    for ch in unique_alpha_digits:
        src = BLUE_DIR / f"{ch}.png"
        blues[ch] = Image.open(src).convert("RGBA")
        rb = make_red_bold_glyph(src)
        red_bolds[ch] = rb
        rb.save(RED_BOLD_DIR / f"{ch}.png", "PNG")

    # Save shared Latin lookalikes (A, B, C, E, H, K, M, O, P, T, X)
    for lat_ch, cyr_ch in LATIN_SHARED_MAP.items():
        blues[lat_ch] = blues[cyr_ch]
        red_bolds[lat_ch] = red_bolds[cyr_ch]
        red_bolds[lat_ch].save(RED_BOLD_DIR / f"{lat_ch}.png", "PNG")

    for ch, fname in PUNCT_FILENAMES.items():
        src = BLUE_DIR / f"{fname}.png"
        blues[ch] = Image.open(src).convert("RGBA")
        rb = make_red_bold_glyph(src)
        red_bolds[ch] = rb
        rb.save(RED_BOLD_DIR / f"{fname}.png", "PNG")

    unique_red_map = {
        ch: red_bolds[ch]
        for ch in unique_alpha_digits + [p for p, _, _, _ in PUNCTUATION_SPECS]
    }

    lower_to_upper = {lo: up for up, lo in zip(ALPHABET, LOWER_ALPHABET)}
    red_aliases = dict(lower_to_upper)
    for lat_up, lat_lo in zip(LATIN_ALPHABET, LATIN_LOWER):
        src_ch = LATIN_SHARED_MAP.get(lat_up, lat_up)
        if lat_up != src_ch:
            red_aliases[lat_up] = src_ch
        red_aliases[lat_lo] = src_ch
    red_aliases["—"] = "-"
    red_aliases["–"] = "-"
    red_aliases["−"] = "-"
    red_aliases["‐"] = "-"
    red_aliases["‘"] = "'"
    red_aliases["’"] = "'"
    red_aliases["“"] = '"'
    red_aliases["”"] = '"'
    red_aliases["„"] = '"'

    pack_bmfont(
        "shrek_cyrillic_red_bold",
        unique_red_map,
        line_height=224,
        base=188,
        space_advance=72,
        out_dir=GODOT_DIR,
        extra_aliases=red_aliases,
    )

    # Paragraph font: UPPERCASE -> Red Bold, lowercase & digits & punctuation -> Blue
    para_map = {}
    for up, lo in zip(ALPHABET, LOWER_ALPHABET):
        para_map[up] = red_bolds[up]
        para_map[lo] = blues[up]
    for up, lo in zip(LATIN_UNIQUE, [c.lower() for c in LATIN_UNIQUE]):
        para_map[up] = red_bolds[up]
        para_map[lo] = blues[up]
    for d in DIGITS:
        para_map[d] = blues[d]
    for ch, _, _, _ in PUNCTUATION_SPECS:
        if ch in blues:
            para_map[ch] = blues[ch]
    para_aliases = {}
    for lat_up, cyr_up in LATIN_SHARED_MAP.items():
        para_aliases[lat_up] = cyr_up
        para_aliases[lat_up.lower()] = cyr_up.lower()
    para_aliases["—"] = "-"
    para_aliases["–"] = "-"
    para_aliases["−"] = "-"
    para_aliases["‐"] = "-"
    para_aliases["‘"] = "'"
    para_aliases["’"] = "'"
    para_aliases["“"] = '"'
    para_aliases["”"] = '"'
    para_aliases["„"] = '"'

    pack_bmfont(
        "shrek_cyrillic_paragraph",
        para_map,
        line_height=224,
        base=188,
        space_advance=72,
        out_dir=GODOT_DIR,
        extra_aliases=para_aliases,
    )

    # Update manifest.json
    manifest_path = EXPORT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    keys = all_cap_keys + [ch for ch, _, _, _ in PUNCTUATION_SPECS if ch in red_bolds]
    manifest["count"] = {
        "capitals": len(capitals),
        "blue": len(blues),
        "red_bold": len(keys),
    }
    manifest["red_bold"] = {
        ch: {
            "file": f"red_bold/{PUNCT_FILENAMES.get(ch, ch)}.png",
            "unicode": f"U+{ord(ch):04X}",
            "width": red_bolds[ch].size[0],
            "height": red_bolds[ch].size[1],
            "baseline_y": 188,
        }
        for ch in keys
    }
    godot_fonts = manifest.get("godot_fonts", [])
    for gf in ["godot/shrek_cyrillic_red_bold.fnt", "godot/shrek_cyrillic_paragraph.fnt"]:
        if gf not in godot_fonts:
            godot_fonts.append(gf)
    manifest["godot_fonts"] = godot_fonts
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    build_red_bold_previews(capitals, blues, red_bolds)
    print(f"SUCCESS: Exported {len(keys)} red_bold PNGs, 2 new Godot BMFonts, and 3 previews.")


if __name__ == "__main__":
    main()

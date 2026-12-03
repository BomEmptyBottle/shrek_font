import json
import math
import os
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

WORKSPACE = Path(__file__).resolve().parent
EXPORT_DIR = WORKSPACE / "export"
CAPITALS_DIR = EXPORT_DIR / "capitals"
BLUE_DIR = EXPORT_DIR / "blue"
GODOT_DIR = EXPORT_DIR / "godot"
PREVIEW_DIR = EXPORT_DIR / "previews"
RAW_DIR = WORKSPACE / "raw_sheets"

ALPHABET = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
LOWER_ALPHABET = list("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
LATIN_ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LATIN_LOWER = list("abcdefghijklmnopqrstuvwxyz")
LATIN_UNIQUE = list("DFGIJLNQRSUVWYZ")
LATIN_SHARED_MAP = {
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
}
DIGITS = list("0123456789")

# Sheet layouts: (filename_key, rows, cols, letters)
GRID_SPECS = [
    ("sheet1", 3, 3, list("АБВГДЕЁЖЗ")),
    ("sheet2", 3, 3, list("ИЙКЛМНОПР")),
    ("sheet3", 3, 3, list("СТУФХЦЧШЩ")),
    ("sheet4", 2, 3, list("ЪЫЬЭЮЯ")),
]

# Letters with above-cap diacritics or below-baseline descenders in the blue font
ABOVE_DIACRITIC = {"Ё": 1.18, "Й": 1.18}
BELOW_DESCENDER = {"Ц": 1.14, "Щ": 1.14, "Д": 1.10, "Q": 1.12}

# Punctuation 4x2 grid: (char, safe_filename, target_h, y_pos) on 224px canvas (baseline_y=188, cap_height=152)
BASE_PUNCTUATION_SPECS = [
    (".", "punct_period", 34, 154),
    (",", "punct_comma", 56, 154),
    ("!", "punct_exclamation", 152, 36),
    ("?", "punct_question", 154, 34),
    ("-", "punct_hyphen", 26, 107),
    (":", "punct_colon", 112, 76),
    (";", "punct_semicolon", 132, 76),
    ("#", "punct_hash", 148, 38),
]
PARENS_SPECS = [
    ("(", "punct_lparen", 168, 32),
    (")", "punct_rparen", 168, 32),
]
QUOTES_SPECS = [
    ("'", "punct_squote", 54, 34),
    ('"', "punct_dquote", 54, 34),
]
PUNCTUATION_SPECS = BASE_PUNCTUATION_SPECS + PARENS_SPECS + QUOTES_SPECS
PUNCT_FILENAMES = {ch: fname for ch, fname, _, _ in PUNCTUATION_SPECS}
PUNCT_METRICS = {ch: (th, yp) for ch, _, th, yp in PUNCTUATION_SPECS}


def ensure_dirs():
    for d in [EXPORT_DIR, CAPITALS_DIR, BLUE_DIR, GODOT_DIR, PREVIEW_DIR, RAW_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def find_content_bbox(arr_rgb: np.ndarray, white_thresh: int = 235):
    """Find tight bounding box of non-white content."""
    mask = np.min(arr_rgb, axis=2) < white_thresh
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def extract_capital_tile(cell_img: Image.Image, target_size: int = 256) -> Image.Image:
    """Extract illuminated square tile by snapping to the dark-blue border frame, eliminating any white gutters."""
    rgb = np.array(cell_img.convert("RGB"), dtype=np.float32)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    non_white = lum < 215.0
    row_frac = non_white.mean(axis=1)
    col_frac = non_white.mean(axis=0)
    ys = np.where(row_frac > 0.30)[0]
    xs = np.where(col_frac > 0.30)[0]
    if len(xs) == 0 or len(ys) == 0:
        return Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    x0, y0, x1, y1 = int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1
    # Inset by 1px to remove any JPEG white transition pixel on the very outer boundary
    if (x1 - x0) > 20 and (y1 - y0) > 20:
        x0 += 1
        y0 += 1
        x1 -= 1
        y1 -= 1
    crop = cell_img.convert("RGBA").crop((x0, y0, x1, y1))
    return crop.resize((target_size, target_size), Image.Resampling.LANCZOS)


def extract_blue_glyph(cell_img: Image.Image, letter: str, cap_height: int = 152, canvas_h: int = 224, baseline_y: int = 188) -> Image.Image:
    """Extract blue uncial glyph with halo-free anti-aliased alpha and uniform baseline/cap-height."""
    rgb = np.array(cell_img.convert("RGB"), dtype=np.float32)
    bbox = find_content_bbox(rgb.astype(np.uint8), white_thresh=238)
    if bbox is None:
        return Image.new("RGBA", (cap_height, canvas_h), (0, 0, 0, 0))
    x0, y0, x1, y1 = bbox
    # Expand bbox by 2px safely for anti-aliased edges
    h_img, w_img, _ = rgb.shape
    x0 = max(0, x0 - 2)
    y0 = max(0, y0 - 2)
    x1 = min(w_img, x1 + 2)
    y1 = min(h_img, y1 + 2)
    sub = rgb[y0:y1, x0:x1]

    # Luminance-based alpha matte on pure white background
    lum = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    # Ink luminance is ~65-120; white is 255.
    hi = 246.0
    lo = 155.0
    alpha = np.clip((hi - lum) / (hi - lo), 0.0, 1.0)

    # Un-premultiply white background to eliminate white fringe on dark/parchment surfaces
    safe_a = np.maximum(alpha, 0.05)[..., None]
    unpremul = np.clip((sub - (1.0 - alpha[..., None]) * 255.0) / safe_a, 0.0, 255.0)
    # For very faint edge pixels, clamp color toward median ink color to prevent bright artifacts
    ink_mask = alpha > 0.85
    if np.any(ink_mask):
        median_ink = np.median(sub[ink_mask], axis=0)
    else:
        median_ink = np.array([59.0, 66.0, 112.0])
    blend_t = np.clip((alpha - 0.15) / 0.35, 0.0, 1.0)[..., None]
    clean_rgb = blend_t * unpremul + (1.0 - blend_t) * median_ink

    rgba = np.zeros((sub.shape[0], sub.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(clean_rgb, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    glyph_img = Image.fromarray(rgba, "RGBA")
    # Re-tighten crop on non-zero alpha
    alpha_bbox = glyph_img.getbbox()
    if alpha_bbox:
        glyph_img = glyph_img.crop(alpha_bbox)

    gw, gh = glyph_img.size
    # Determine target height & vertical placement
    if letter in PUNCT_METRICS:
        target_h, y_pos = PUNCT_METRICS[letter]
    elif letter in ABOVE_DIACRITIC:
        target_h = int(round(cap_height * ABOVE_DIACRITIC[letter]))
        y_pos = baseline_y - target_h
    elif letter in BELOW_DESCENDER:
        target_h = int(round(cap_height * BELOW_DESCENDER[letter]))
        y_pos = baseline_y - cap_height
    else:
        target_h = cap_height
        y_pos = baseline_y - target_h

    scale = target_h / max(1, gh)
    target_w = max(1, int(round(gw * scale)))
    resized = glyph_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    pad_x = 12
    out = Image.new("RGBA", (target_w + pad_x * 2, canvas_h), (0, 0, 0, 0))
    out.alpha_composite(resized, (pad_x, max(0, y_pos)))
    return out


def find_bands(mask_1d: np.ndarray, expected: int):
    """Find `expected` contiguous True intervals in a 1D boolean mask."""
    bands = []
    in_band = False
    start = 0
    for i, val in enumerate(mask_1d):
        if val and not in_band:
            start = i
            in_band = True
        elif not val and in_band:
            bands.append((start, i))
            in_band = False
    if in_band:
        bands.append((start, len(mask_1d)))
    # Filter tiny noise speckles (< 5% of total length)
    min_len = max(10, len(mask_1d) // (expected * 4))
    bands = [b for b in bands if (b[1] - b[0]) >= min_len]
    if len(bands) == expected:
        return bands
    # Fallback to uniform division
    step = len(mask_1d) / expected
    return [(int(round(i * step)), int(round((i + 1) * step))) for i in range(expected)]


def slice_grid(sheet_path: Path, rows: int, cols: int, detect_gutters: bool = False):
    img = Image.open(sheet_path).convert("RGBA")
    w, h = img.size
    if detect_gutters:
        rgb = np.array(img.convert("RGB"), dtype=np.float32)
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        non_white = lum < 220.0
        row_bands = find_bands(non_white.mean(axis=1) > 0.15, rows)
        col_bands = find_bands(non_white.mean(axis=0) > 0.15, cols)
        cells = []
        for y0, y1 in row_bands:
            for x0, x1 in col_bands:
                cells.append(img.crop((x0, y0, x1, y1)))
        return cells

    cell_w = w / cols
    cell_h = h / rows
    cells = []
    for r in range(rows):
        for c in range(cols):
            x0 = int(round(c * cell_w))
            y0 = int(round(r * cell_h))
            x1 = int(round((c + 1) * cell_w))
            y1 = int(round((r + 1) * cell_h))
            cells.append(img.crop((x0, y0, x1, y1)))
    return cells


def pack_bmfont(
    font_name: str,
    glyph_map: dict,
    line_height: int,
    base: int,
    space_advance: int,
    out_dir: Path,
    extra_aliases: dict | None = None,
):
    """Pack RGBA glyphs into a PNG atlas and write Godot-compatible AngelCode BMFont (.fnt)."""
    padding = 8
    unique_keys = list(glyph_map.keys())
    # Compute atlas width/height nicely (power-of-two or clean grid)
    max_w = max(im.size[0] for im in glyph_map.values())
    max_h = max(im.size[1] for im in glyph_map.values())
    cols = max(1, int(math.ceil(math.sqrt(len(unique_keys)))))
    rows = int(math.ceil(len(unique_keys) / cols))
    cell_w = max_w + padding * 2
    cell_h = max_h + padding * 2
    atlas_w = cols * cell_w
    atlas_h = rows * cell_h

    atlas = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    coords = {}
    for idx, ch in enumerate(unique_keys):
        im = glyph_map[ch]
        r = idx // cols
        c = idx % cols
        x = c * cell_w + padding
        y = r * cell_h + padding
        atlas.alpha_composite(im, (x, y))
        gw, gh = im.size
        coords[ch] = (x, y, gw, gh)

    png_name = f"{font_name}.png"
    fnt_name = f"{font_name}.fnt"
    atlas.save(out_dir / png_name, "PNG")

    # Build char entries
    char_entries = []
    # Space character
    char_entries.append((32, 0, 0, 0, 0, 0, 0, space_advance))

    for ch, (x, y, gw, gh) in coords.items():
        # Slightly tighten xadvance for proportional spacing
        xadv = gw - 10 if gw > 40 else gw
        yoff = line_height - gh if gh < line_height else 0
        char_entries.append((ord(ch), x, y, gw, gh, 0, yoff, xadv))

    if extra_aliases:
        for alias_ch, src_ch in extra_aliases.items():
            if src_ch in coords:
                x, y, gw, gh = coords[src_ch]
                xadv = gw - 10 if gw > 40 else gw
                yoff = line_height - gh if gh < line_height else 0
                char_entries.append((ord(alias_ch), x, y, gw, gh, 0, yoff, xadv))

    lines = [
        f'info face="{font_name}" size={line_height} bold=0 italic=0 charset="" unicode=1 stretchH=100 smooth=1 aa=1 padding=0,0,0,0 spacing=1,1 outline=0',
        f"common lineHeight={line_height} base={base} scaleW={atlas_w} scaleH={atlas_h} pages=1 packed=0 alphaChnl=0 redChnl=4 greenChnl=4 blueChnl=4",
        f'page id=0 file="{png_name}"',
        f"chars count={len(char_entries)}",
    ]
    for cid, x, y, gw, gh, xoff, yoff, xadv in char_entries:
        lines.append(
            f"char id={cid:<5d} x={x:<5d} y={y:<5d} width={gw:<4d} height={gh:<4d} xoffset={xoff:<4d} yoffset={yoff:<4d} xadvance={xadv:<4d} page=0 chnl=15"
        )

    (out_dir / fnt_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir / fnt_name, out_dir / png_name


def make_parchment(w: int, h: int) -> Image.Image:
    """Generate a subtle warm fairytale parchment background for previews."""
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (x_grid / max(1, w - 1)) * 2.0 - 1.0
    ny = (y_grid / max(1, h - 1)) * 2.0 - 1.0
    vignette = np.clip(1.0 - 0.14 * (nx**2 + ny**2), 0.78, 1.0)
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 2.2, (h, w, 1)).astype(np.float32)
    base = np.array([232.0, 222.0, 192.0], dtype=np.float32)
    img = np.clip(base * vignette[..., None] + grain, 0, 255).astype(np.uint8)
    return Image.fromarray(img, "RGB").convert("RGBA")


def build_previews(capitals: dict, blues: dict):
    # 1. Capitals full alphabet sheet (6 columns x 6 rows)
    cols, rows = 6, 6
    tile = 200
    gap = 24
    margin = 48
    w = margin * 2 + cols * tile + (cols - 1) * gap
    h = margin * 2 + rows * tile + (rows - 1) * gap
    bg = make_parchment(w, h)
    for idx, ch in enumerate(ALPHABET):
        r, c = divmod(idx, cols)
        im = capitals[ch].resize((tile, tile), Image.Resampling.LANCZOS)
        bg.alpha_composite(im, (margin + c * (tile + gap), margin + r * (tile + gap)))
    bg.convert("RGB").save(PREVIEW_DIR / "alphabet_capitals_sheet.png", "PNG")

    # 2. Blue full alphabet + punctuation sheet (8 columns x 6 rows = 48 cells for 43 glyphs)
    blue_order = ALPHABET + [ch for ch, _, _, _ in PUNCTUATION_SPECS]
    cols2, rows2 = 8, 6
    cell_w, cell_h = 190, 180
    w2 = margin * 2 + cols2 * cell_w + (cols2 - 1) * gap
    h2 = margin * 2 + rows2 * cell_h + (rows2 - 1) * gap
    bg2 = make_parchment(w2, h2)
    for idx, ch in enumerate(blue_order):
        r, c = divmod(idx, cols2)
        im = blues[ch]
        scale = min(1.0, (cell_w - 10) / max(1, im.size[0]), (cell_h - 10) / max(1, im.size[1]))
        im_s = im.resize((int(im.size[0] * scale), int(im.size[1] * scale)), Image.Resampling.LANCZOS)
        ox = margin + c * (cell_w + gap) + (cell_w - im_s.size[0]) // 2
        oy = margin + r * (cell_h + gap) + (cell_h - im_s.size[1]) // 2
        bg2.alpha_composite(im_s, (ox, oy))
    bg2.convert("RGB").save(PREVIEW_DIR / "alphabet_blue_sheet.png", "PNG")

    # 3. Storybook sample preview: illuminated "О" + blue text lines with punctuation
    pw, ph = 1600, 560
    page = make_parchment(pw, ph)
    drop_o = capitals["О"].resize((260, 260), Image.Resampling.LANCZOS)
    page.alpha_composite(drop_o, (70, 70))

    def draw_blue_line(text: str, start_x: int, start_y: int, scale: float = 0.44):
        cx = start_x
        for ch in text.upper():
            if ch == " ":
                cx += int(68 * scale)
                continue
            if ch not in blues:
                continue
            im = blues[ch]
            nw = max(1, int(round(im.size[0] * scale)))
            nh = max(1, int(round(im.size[1] * scale)))
            im_s = im.resize((nw, nh), Image.Resampling.LANCZOS)
            page.alpha_composite(im_s, (cx, start_y))
            cx += nw - int(10 * scale)

    draw_blue_line("ДНАЖДЫ, В ДАЛЁКОМ", 355, 78, scale=0.43)
    draw_blue_line("СКАЗОЧНОМ ЦАРСТВЕ:", 355, 200, scale=0.43)
    draw_blue_line("ЖИЛА-БЫЛА ПРИНЦЕССА!", 70, 360, scale=0.41)
    page.convert("RGB").save(PREVIEW_DIR / "sample_storybook_preview.png", "PNG")

    # 4. Latin + Digits showcase (capitals + blue)
    ld_order = LATIN_ALPHABET + DIGITS
    cols4, rows4 = 6, 6
    w4 = margin * 2 + cols4 * tile + (cols4 - 1) * gap
    h4 = margin * 2 + rows4 * tile + (rows4 - 1) * gap
    bg4 = make_parchment(w4, h4)
    for idx, ch in enumerate(ld_order):
        r, c = divmod(idx, cols4)
        im = capitals[ch].resize((tile, tile), Image.Resampling.LANCZOS)
        bg4.alpha_composite(im, (margin + c * (tile + gap), margin + r * (tile + gap)))
    bg4.convert("RGB").save(PREVIEW_DIR / "latin_digits_capitals_sheet.png", "PNG")

    w5 = margin * 2 + cols4 * cell_w + (cols4 - 1) * gap
    h5 = margin * 2 + rows4 * cell_h + (rows4 - 1) * gap
    bg5 = make_parchment(w5, h5)
    for idx, ch in enumerate(ld_order):
        r, c = divmod(idx, cols4)
        im = blues[ch]
        scale = min(1.0, (cell_w - 10) / max(1, im.size[0]), (cell_h - 10) / max(1, im.size[1]))
        im_s = im.resize((int(im.size[0] * scale), int(im.size[1] * scale)), Image.Resampling.LANCZOS)
        ox = margin + c * (cell_w + gap) + (cell_w - im_s.size[0]) // 2
        oy = margin + r * (cell_h + gap) + (cell_h - im_s.size[1]) // 2
        bg5.alpha_composite(im_s, (ox, oy))
    bg5.convert("RGB").save(PREVIEW_DIR / "latin_digits_blue_sheet.png", "PNG")


def resolve_sheet(cfg_val: str | None, raw_name: str) -> Path:
    """Resolve source sheet path, falling back to raw_sheets/ when running cross-platform."""
    raw_fallback = RAW_DIR / raw_name
    if cfg_val:
        p = Path(cfg_val)
        if not p.is_absolute():
            p = WORKSPACE / p
        if p.exists():
            dst = RAW_DIR / f"{Path(raw_name).stem}{p.suffix}"
            if p.resolve() != dst.resolve():
                shutil.copy2(p, dst)
            return p
    return raw_fallback


def main():
    ensure_dirs()
    config_path = WORKSPACE / "sheets_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    capitals = {}
    blues = {}

    for key, rows, cols, letters in GRID_SPECS:
        cap_src = resolve_sheet(cfg["capitals"].get(key), f"capitals_{key}.jpg")
        cap_cells = slice_grid(cap_src, rows, cols, detect_gutters=True)
        for ch, cell in zip(letters, cap_cells):
            tile = extract_capital_tile(cell, target_size=256)
            capitals[ch] = tile
            tile.save(CAPITALS_DIR / f"{ch}.png", "PNG")

        blue_src = resolve_sheet(cfg["blue"].get(key), f"blue_{key}.jpg")
        blue_cells = slice_grid(blue_src, rows, cols)
        for ch, cell in zip(letters, blue_cells):
            glyph = extract_blue_glyph(cell, ch)
            blues[ch] = glyph
            glyph.save(BLUE_DIR / f"{ch}.png", "PNG")

    # Slice 4x2 blue punctuation sheet
    if "punctuation" in cfg["blue"] or (RAW_DIR / "blue_punctuation.jpg").exists():
        punct_src = resolve_sheet(cfg["blue"].get("punctuation"), "blue_punctuation.jpg")
        punct_cells = slice_grid(punct_src, 2, 4)
        for (ch, fname, _, _), cell in zip(BASE_PUNCTUATION_SPECS, punct_cells):
            glyph = extract_blue_glyph(cell, ch)
            blues[ch] = glyph
            glyph.save(BLUE_DIR / f"{fname}.png", "PNG")

    # Slice 2x1 blue parentheses sheet: ( )
    if "parens" in cfg["blue"] or (RAW_DIR / "blue_parens.jpg").exists():
        parens_src = resolve_sheet(cfg["blue"].get("parens"), "blue_parens.jpg")
        parens_cells = slice_grid(parens_src, 1, 2)
        for (ch, fname, _, _), cell in zip(PARENS_SPECS, parens_cells):
            glyph = extract_blue_glyph(cell, ch)
            blues[ch] = glyph
            glyph.save(BLUE_DIR / f"{fname}.png", "PNG")

    # Slice 2x1 blue quotes sheet: ' "
    if "quotes" in cfg["blue"] or (RAW_DIR / "blue_quotes.jpg").exists():
        quotes_src = resolve_sheet(cfg["blue"].get("quotes"), "blue_quotes.jpg")
        quotes_cells = slice_grid(quotes_src, 1, 2)
        for (ch, fname, _, _), cell in zip(QUOTES_SPECS, quotes_cells):
            glyph = extract_blue_glyph(cell, ch)
            blues[ch] = glyph
            glyph.save(BLUE_DIR / f"{fname}.png", "PNG")

    # Slice illuminated Latin (3x3 + 3x2) and Digits (5x2)
    for key, rows, cols, letters in [
        ("latin1", 3, 3, list("DFGIJLNQR")),
        ("latin2", 2, 3, list("SUVWYZ")),
        ("digits", 2, 5, DIGITS),
    ]:
        if key in cfg["capitals"] or (RAW_DIR / f"capitals_{key}.jpg").exists():
            src = resolve_sheet(cfg["capitals"].get(key), f"capitals_{key}.jpg")
            cells = slice_grid(src, rows, cols, detect_gutters=True)
            for ch, cell in zip(letters, cells):
                tile = extract_capital_tile(cell, target_size=256)
                capitals[ch] = tile
                tile.save(CAPITALS_DIR / f"{ch}.png", "PNG")

    # Slice blue Latin (5x3) and Digits (5x2)
    for key, rows, cols, letters in [
        ("latin", 3, 5, LATIN_UNIQUE),
        ("digits", 2, 5, DIGITS),
    ]:
        if key in cfg["blue"] or (RAW_DIR / f"blue_{key}.jpg").exists():
            src = resolve_sheet(cfg["blue"].get(key), f"blue_{key}.jpg")
            cells = slice_grid(src, rows, cols)
            for ch, cell in zip(letters, cells):
                glyph = extract_blue_glyph(cell, ch)
                blues[ch] = glyph
                glyph.save(BLUE_DIR / f"{ch}.png", "PNG")

    # Save shared Latin lookalikes (A, B, C, E, H, K, M, O, P, T, X) as individual PNGs for Godot sprites
    for lat_ch, cyr_ch in LATIN_SHARED_MAP.items():
        if cyr_ch in capitals:
            capitals[lat_ch] = capitals[cyr_ch]
            capitals[lat_ch].save(CAPITALS_DIR / f"{lat_ch}.png", "PNG")
        if cyr_ch in blues:
            blues[lat_ch] = blues[cyr_ch]
            blues[lat_ch].save(BLUE_DIR / f"{lat_ch}.png", "PNG")

    # Optional per-letter overrides if any single letter was regenerated
    for style_name, target_dict, target_dir, extractor in [
        ("capitals_overrides", capitals, CAPITALS_DIR, lambda im, ch: extract_capital_tile(im, 256)),
        ("blue_overrides", blues, BLUE_DIR, lambda im, ch: extract_blue_glyph(im, ch)),
    ]:
        for ch, override_path in cfg.get(style_name, {}).items():
            im = Image.open(override_path).convert("RGBA")
            processed = extractor(im, ch)
            target_dict[ch] = processed
            out_name = PUNCT_FILENAMES.get(ch, ch)
            processed.save(target_dir / f"{out_name}.png", "PNG")

    # Build Godot BMFont (.fnt + .png) files (avoid duplicating shared Latin lookalikes in atlas)
    unique_cap_map = {ch: capitals[ch] for ch in ALPHABET + LATIN_UNIQUE + DIGITS if ch in capitals}
    unique_blue_map = {
        ch: blues[ch]
        for ch in ALPHABET + LATIN_UNIQUE + DIGITS + [p for p, _, _, _ in PUNCTUATION_SPECS]
        if ch in blues
    }

    lower_to_upper = {lo: up for up, lo in zip(ALPHABET, LOWER_ALPHABET)}
    cap_aliases = dict(lower_to_upper)
    for lat_up, lat_lo in zip(LATIN_ALPHABET, LATIN_LOWER):
        src_ch = LATIN_SHARED_MAP.get(lat_up, lat_up)
        if lat_up != src_ch:
            cap_aliases[lat_up] = src_ch
        cap_aliases[lat_lo] = src_ch

    blue_aliases = dict(cap_aliases)
    blue_aliases["—"] = "-"
    blue_aliases["–"] = "-"
    blue_aliases["−"] = "-"
    blue_aliases["‐"] = "-"
    blue_aliases["‘"] = "'"
    blue_aliases["’"] = "'"
    blue_aliases["“"] = '"'
    blue_aliases["”"] = '"'
    blue_aliases["„"] = '"'

    pack_bmfont(
        "shrek_cyrillic_blue",
        unique_blue_map,
        line_height=224,
        base=188,
        space_advance=72,
        out_dir=GODOT_DIR,
        extra_aliases=blue_aliases,
    )
    pack_bmfont(
        "shrek_cyrillic_capitals",
        unique_cap_map,
        line_height=256,
        base=256,
        space_advance=128,
        out_dir=GODOT_DIR,
        extra_aliases=cap_aliases,
    )
    # Combined font: Uppercase + Digits -> illuminated drop-caps, Lowercase & punctuation -> blue uniform glyphs
    combined_map = {}
    for up, lo in zip(ALPHABET, LOWER_ALPHABET):
        combined_map[up] = capitals[up]
        combined_map[lo] = blues[up]
    for up, lo in zip(LATIN_UNIQUE, [c.lower() for c in LATIN_UNIQUE]):
        combined_map[up] = capitals[up]
        combined_map[lo] = blues[up]
    for d in DIGITS:
        combined_map[d] = capitals[d]
    for ch, _, _, _ in PUNCTUATION_SPECS:
        if ch in blues:
            combined_map[ch] = blues[ch]
    combined_aliases = {}
    for lat_up, cyr_up in LATIN_SHARED_MAP.items():
        combined_aliases[lat_up] = cyr_up
        combined_aliases[lat_up.lower()] = cyr_up.lower()
    combined_aliases["—"] = "-"
    combined_aliases["–"] = "-"
    combined_aliases["−"] = "-"
    combined_aliases["‐"] = "-"
    combined_aliases["‘"] = "'"
    combined_aliases["’"] = "'"
    combined_aliases["“"] = '"'
    combined_aliases["”"] = '"'
    combined_aliases["„"] = '"'
    pack_bmfont(
        "shrek_cyrillic_combined",
        combined_map,
        line_height=256,
        base=220,
        space_advance=72,
        out_dir=GODOT_DIR,
        extra_aliases=combined_aliases,
    )

    # Save manifest.json for Godot scripting convenience
    all_cap_keys = ALPHABET + LATIN_ALPHABET + DIGITS
    all_blue_keys = all_cap_keys + [ch for ch, _, _, _ in PUNCTUATION_SPECS if ch in blues]
    manifest = {
        "alphabet": ALPHABET,
        "latin": LATIN_ALPHABET,
        "digits": DIGITS,
        "punctuation": [ch for ch, _, _, _ in PUNCTUATION_SPECS if ch in blues],
        "count": {"capitals": len(all_cap_keys), "blue": len(all_blue_keys)},
        "capitals": {
            ch: {
                "file": f"capitals/{ch}.png",
                "unicode": f"U+{ord(ch):04X}",
                "width": capitals[ch].size[0],
                "height": capitals[ch].size[1],
            }
            for ch in all_cap_keys
        },
        "blue": {
            ch: {
                "file": f"blue/{PUNCT_FILENAMES.get(ch, ch)}.png",
                "unicode": f"U+{ord(ch):04X}",
                "width": blues[ch].size[0],
                "height": blues[ch].size[1],
                "baseline_y": 188,
            }
            for ch in all_blue_keys
        },
        "godot_fonts": [
            "godot/shrek_cyrillic_blue.fnt",
            "godot/shrek_cyrillic_capitals.fnt",
            "godot/shrek_cyrillic_combined.fnt",
        ],
    }
    (EXPORT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    build_previews(capitals, blues)
    print(f"SUCCESS: Exported {len(capitals)} capitals, {len(blues)} blue glyphs, 3 Godot BMFonts, and 3 previews.")


if __name__ == "__main__":
    main()

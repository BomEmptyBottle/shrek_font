import copy
import io
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import vtracer
from PIL import Image, ImageDraw, ImageFont
from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.fontBuilder import FontBuilder
from fontTools.misc.transform import Transform
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.svgLib.path import SVGPath
from fontTools.ttLib import TTFont

WORKSPACE = Path(__file__).resolve().parent
EXPORT_DIR = WORKSPACE / "export"
CAPITALS_DIR = EXPORT_DIR / "capitals"
BLUE_DIR = EXPORT_DIR / "blue"
WIN_FONTS_DIR = EXPORT_DIR / "windows_fonts"
PREVIEW_DIR = EXPORT_DIR / "previews"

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
UNIQUE_SYMBOLS = ALPHABET + LATIN_UNIQUE + DIGITS
PUNCT_FILES = {
    ".": "punct_period.png",
    ",": "punct_comma.png",
    "!": "punct_exclamation.png",
    "?": "punct_question.png",
    "-": "punct_hyphen.png",
    ":": "punct_colon.png",
    ";": "punct_semicolon.png",
    "#": "punct_hash.png",
    "(": "punct_lparen.png",
    ")": "punct_rparen.png",
    "'": "punct_squote.png",
    '"': "punct_dquote.png",
}

UPM = 1000
ASCENDER = 880
DESCENDER = -200
PNG_BASELINE_Y = 188.0
PNG_CAP_H = 152.0
TARGET_CAP_H = 700.0
SCALE = TARGET_CAP_H / PNG_CAP_H

MEDIEVAL_PALETTE_RGB = [
    (43, 45, 92),    # #2B2D5C navy
    (30, 32, 66),    # #1E2042 dark navy
    (198, 164, 72),  # #C6A448 antique gold
    (222, 192, 107), # #DEC06B light gold
    (158, 127, 50),  # #9E7F32 dark gold
    (164, 35, 26),   # #A4231A crimson
    (117, 23, 16),   # #751710 dark crimson
    (196, 54, 39),   # #C43627 bright red
    (52, 117, 54),   # #347536 emerald
    (84, 153, 75),   # #54994B light green
    (32, 77, 36),    # #204D24 dark green
    (44, 38, 32),    # #2C2620 dark outline
]


def parse_svg_color(fill_str: str):
    """Parse #RRGGBB or rgb(r,g,b) into (r, g, b) ints."""
    s = (fill_str or "").strip().lower()
    if s.startswith("#") and len(s) == 7:
        return int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)
    if s.startswith("#") and len(s) == 4:
        return int(s[1] * 2, 16), int(s[2] * 2, 16), int(s[3] * 2, 16)
    m = re.match(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", s)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return (0, 0, 0)


def nearest_medieval_rgba(r: int, g: int, b: int):
    """Map RGB to nearest color in the 12-color medieval CPAL palette."""
    best = min(
        MEDIEVAL_PALETTE_RGB,
        key=lambda c: (c[0] - r) ** 2 + (c[1] - g) ** 2 + (c[2] - b) ** 2,
    )
    return (best[0] / 255.0, best[1] / 255.0, best[2] / 255.0, 1.0)


def vtracer_png_to_svg(png_bytes: bytes, colormode: str = "binary", **kwargs) -> str:
    """Compat wrapper supporting both vtracer 0.6.x and 1.0+."""
    if hasattr(vtracer, "convert_raw_image_to_svg"):
        return vtracer.convert_raw_image_to_svg(
            png_bytes, img_format="png", colormode=colormode, **kwargs
        )
    clustering = "bw" if colormode == "binary" else "color-cluster"
    cfg = vtracer.Config(clustering=clustering, **kwargs)
    return vtracer.convert_bytes(png_bytes, config=cfg, format="png")


def png_to_svg_paths(png_path: Path):
    """Trace an RGBA glyph PNG (dark ink on transparent) into SVG path strings using vtracer."""
    im = Image.open(png_path).convert("RGBA")
    w, h = im.size
    up_w, up_h = w * 2, h * 2
    im_up = im.resize((up_w, up_h), Image.Resampling.LANCZOS)
    arr = np.array(im_up)
    alpha = arr[:, :, 3]

    bw = np.full((up_h, up_w, 3), 255, dtype=np.uint8)
    bw[alpha >= 115] = 0
    bw_img = Image.fromarray(bw, "RGB")

    buf = io.BytesIO()
    bw_img.save(buf, format="PNG")
    svg_str = vtracer_png_to_svg(
        buf.getvalue(),
        colormode="binary",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=6,
        corner_threshold=55,
        length_threshold=3.5,
        max_iterations=10,
        splice_threshold=45,
        path_precision=2,
    )

    root = ET.fromstring(svg_str)
    paths = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag != "path":
            continue
        fill = (elem.attrib.get("fill") or "").strip().lower()
        if fill in ("#ffffff", "white", "#fff", "rgb(255,255,255)"):
            continue
        d = elem.attrib.get("d", "").strip()
        if not d:
            continue
        tr = elem.attrib.get("transform", "")
        tx, ty = 0.0, 0.0
        m = re.search(r"translate\(\s*([-\d.]+)(?:[\s,]+([-\d.]+))?\s*\)", tr)
        if m:
            tx = float(m.group(1))
            ty = float(m.group(2)) if m.group(2) else 0.0
        paths.append((d, tx, ty))
    return paths, w, h


def trace_blue_to_ttglyph(png_path: Path):
    """Return (TTGlyph, advance_width)."""
    paths, w, _h = png_to_svg_paths(png_path)
    tt_pen = TTGlyphPen(None)
    cu2qu_pen = Cu2QuPen(tt_pen, max_err=1.5, reverse_direction=False)

    s = SCALE / 2.0
    for d, tx, ty in paths:
        xf_tt = Transform(s, 0, 0, -s, tx * s, (PNG_BASELINE_Y - ty / 2.0) * SCALE)
        tpen = TransformPen(cu2qu_pen, xf_tt)
        svg_path = SVGPath.fromstring(
            f'<svg xmlns="http://www.w3.org/2000/svg"><path d="{d}"/></svg>'
        )
        svg_path.draw(tpen)

    glyph = tt_pen.glyph()
    adv = max(220, int(round((w - 10) * SCALE)))
    return glyph, adv


def make_solid_rect_glyph(x0: int, y0: int, x1: int, y1: int):
    pen = TTGlyphPen(None)
    pen.moveTo((x0, y0))
    pen.lineTo((x0, y1))
    pen.lineTo((x1, y1))
    pen.lineTo((x1, y0))
    pen.closePath()
    return pen.glyph()


def make_framed_capital_fallback(
    letter_glyph, size: int = 860, x_off: int = 20, y_bottom: int = -60
):
    """Build monochrome fallback glyph: square border frame + centered Cyrillic letter inside."""
    pen = TTGlyphPen(None)
    t = 45
    x0, y0, x1, y1 = x_off, y_bottom, x_off + size, y_bottom + size
    # Outer square (clockwise)
    pen.moveTo((x0, y0))
    pen.lineTo((x0, y1))
    pen.lineTo((x1, y1))
    pen.lineTo((x1, y0))
    pen.closePath()
    # Inner cutout (counter-clockwise)
    pen.moveTo((x0 + t, y0 + t))
    pen.lineTo((x1 - t, y0 + t))
    pen.lineTo((x1 - t, y1 - t))
    pen.lineTo((x0 + t, y1 - t))
    pen.closePath()

    if letter_glyph.numberOfContours > 0:
        letter_glyph.recalcBounds(None)
        gw = max(1, letter_glyph.xMax - letter_glyph.xMin)
        gh = max(1, letter_glyph.yMax - letter_glyph.yMin)
        inner = size - 2 * t
        max_dim = inner * 0.78
        sc = min(max_dim / gw, max_dim / gh)
        cx_dst = x_off + size * 0.5
        cy_dst = y_bottom + size * 0.5
        cx_src = (letter_glyph.xMin + letter_glyph.xMax) * 0.5
        cy_src = (letter_glyph.yMin + letter_glyph.yMax) * 0.5
        xf = Transform(
            sc, 0, 0, sc, cx_dst - cx_src * sc, cy_dst - cy_src * sc
        )
        tpen = TransformPen(pen, xf)
        letter_glyph.draw(tpen, {})

    return pen.glyph()


def trace_capital_to_colr_layers(
    png_path: Path, size: int = 860, x_off: int = 20, y_bottom: int = -60
):
    """Trace a 256x256 capital tile into stacked COLR v0 vector layers: [(TTGlyph, rgba_tuple), ...]."""
    im = Image.open(png_path).convert("RGB")
    im_up = im.resize((512, 512), Image.Resampling.LANCZOS)
    im_q = im_up.quantize(
        colors=8, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    ).convert("RGB")

    buf = io.BytesIO()
    im_q.save(buf, format="PNG")
    svg_str = vtracer_png_to_svg(
        buf.getvalue(),
        colormode="color",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=16,
        color_precision=8,
        layer_difference=0,
        corner_threshold=60,
        length_threshold=4.0,
        max_iterations=10,
        splice_threshold=45,
        path_precision=2,
    )

    root = ET.fromstring(svg_str)
    layers = [
        (
            make_solid_rect_glyph(x_off, y_bottom, x_off + size, y_bottom + size),
            (43 / 255.0, 45 / 255.0, 92 / 255.0, 1.0),  # #2B2D5C navy base frame
        )
    ]

    scale = size / 512.0
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag != "path":
            continue
        r, g, b = parse_svg_color(elem.attrib.get("fill", ""))
        if r > 240 and g > 240 and b > 240:
            continue
        d = elem.attrib.get("d", "").strip()
        if not d:
            continue
        tr = elem.attrib.get("transform", "")
        tx, ty = 0.0, 0.0
        m = re.search(r"translate\(\s*([-\d.]+)(?:[\s,]+([-\d.]+))?\s*\)", tr)
        if m:
            tx = float(m.group(1))
            ty = float(m.group(2)) if m.group(2) else 0.0

        tt_pen = TTGlyphPen(None)
        cu2qu_pen = Cu2QuPen(tt_pen, max_err=2.0, reverse_direction=False)
        xf_tt = Transform(
            scale, 0, 0, -scale, x_off + tx * scale, y_bottom + size - ty * scale
        )
        tpen = TransformPen(cu2qu_pen, xf_tt)
        svg_path = SVGPath.fromstring(
            f'<svg xmlns="http://www.w3.org/2000/svg"><path d="{d}"/></svg>'
        )
        svg_path.draw(tpen)
        glyph = tt_pen.glyph()
        if glyph.numberOfContours > 0:
            layers.append((glyph, nearest_medieval_rgba(r, g, b)))

    return layers


def make_notdef_glyph():
    pen = TTGlyphPen(None)
    pen.moveTo((60, 0))
    pen.lineTo((60, 700))
    pen.lineTo((440, 700))
    pen.lineTo((440, 0))
    pen.closePath()
    pen.moveTo((120, 60))
    pen.lineTo((380, 60))
    pen.lineTo((380, 640))
    pen.lineTo((120, 640))
    pen.closePath()
    return pen.glyph()


def make_empty_glyph():
    return TTGlyphPen(None).glyph()


def glyph_lsb(glyph) -> int:
    """Return TrueType xMin for a glyph so hmtx LSB matches actual contour coordinates."""
    if glyph.numberOfContours > 0:
        glyph.recalcBounds(None)
        return int(glyph.xMin)
    return 0


def transform_ttglyph(glyph, xf: Transform):
    """Apply an affine Transform to a TrueType glyph and return a new TTGlyph."""
    if glyph.numberOfContours == 0:
        return make_empty_glyph()
    pen = TTGlyphPen(None)
    tpen = TransformPen(pen, xf)
    glyph.draw(tpen, {})
    return pen.glyph()


def scale_ttglyph(glyph, factor: float):
    """Scale a TrueType glyph uniformly around (0, 0)."""
    return transform_ttglyph(glyph, Transform(factor, 0, 0, factor, 0, 0))


def configure_and_save_ttf(
    out_path: Path,
    family_name: str,
    ps_name: str,
    glyph_order: list,
    cmap: dict,
    glyf_map: dict,
    hmtx_map: dict,
    colr_layers: dict | None = None,
    cpal_palette: list | None = None,
    ascent: int = ASCENDER,
    descent: int = DESCENDER,
):
    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf_map)
    fb.setupHorizontalMetrics(hmtx_map)
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupNameTable(
        {
            "familyName": family_name,
            "styleName": "Regular",
            "uniqueFontIdentifier": f"1.000;FONTMAKER;{ps_name}",
            "fullName": f"{family_name} Regular",
            "version": "Version 1.000",
            "psName": f"{ps_name}-Regular",
        }
    )
    fb.setupOS2(
        sTypoAscender=ascent,
        sTypoDescender=descent,
        sTypoLineGap=100,
        usWinAscent=ascent,
        usWinDescent=abs(descent),
        sxHeight=int(TARGET_CAP_H),
        sCapHeight=int(TARGET_CAP_H),
        usWeightClass=400,
        usWidthClass=5,
        fsSelection=0x40,
        fsType=0,
        ulUnicodeRange1=(1 << 0) | (1 << 9),
        ulCodePageRange1=(1 << 0) | (1 << 2),
    )
    fb.setupPost()
    fb.setupHead(unitsPerEm=UPM)

    font = fb.font
    now_ot = int(time.time()) + 2082844800
    font["head"].created = now_ot
    font["head"].modified = now_ot
    font["head"].flags = 0x000B

    if colr_layers is not None and cpal_palette is not None:
        font["CPAL"] = buildCPAL([cpal_palette])
        font["COLR"] = buildCOLR(colr_layers, version=0)

    font.save(out_path)
    return out_path


def validate_ttf(path: Path):
    tt = TTFont(path)
    glyph_count = len(tt.getGlyphOrder())
    tables = list(tt.keys())
    fs_sel = hex(tt["OS/2"].fsSelection)
    colr_info = ""
    if "COLR" in tt and "CPAL" in tt:
        colr = tt["COLR"].ColorLayers
        # Assert NO self-referencing COLR base glyphs (critical for Windows DirectWrite/Word)
        for base, layers in colr.items():
            for layer in layers:
                assert (
                    layer.name != base
                ), f"Self-referencing COLR glyph found: {base} -> {layer.name}"
        pal_len = len(tt["CPAL"].palettes[0])
        colr_info = f", COLR_glyphs={len(colr)}, CPAL_colors={pal_len}"
    print(
        f"VALIDATED {path.name}: glyphs={glyph_count}, fsSelection={fs_sel}, tables={tables}{colr_info}"
    )
    tt.close()


def glyph_to_contours(glyph_set, glyph_name: str):
    """Extract sampled polygon contours from a TrueType glyph using RecordingPen."""
    rec = RecordingPen()
    glyph_set[glyph_name].draw(rec)
    contours = []
    cur = []
    last_pt = (0.0, 0.0)
    for op, args in rec.value:
        if op == "moveTo":
            if cur:
                contours.append(cur)
            cur = [args[0]]
            last_pt = args[0]
        elif op == "lineTo":
            cur.append(args[0])
            last_pt = args[0]
        elif op == "qCurveTo":
            pts = list(args)
            if pts[-1] is None:
                pts[-1] = pts[0]
            p0 = last_pt
            for i in range(len(pts) - 1):
                p1 = pts[i]
                if i < len(pts) - 2:
                    p2 = (
                        (pts[i][0] + pts[i + 1][0]) * 0.5,
                        (pts[i][1] + pts[i + 1][1]) * 0.5,
                    )
                else:
                    p2 = pts[-1]
                for step in range(1, 5):
                    t = step / 4.0
                    mt = 1.0 - t
                    qx = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0]
                    qy = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]
                    cur.append((qx, qy))
                p0 = p2
            last_pt = p0
        elif op == "curveTo":
            p0 = last_pt
            p1, p2, p3 = args
            for step in range(1, 6):
                t = step / 5.0
                mt = 1.0 - t
                cx = (
                    mt**3 * p0[0]
                    + 3 * mt**2 * t * p1[0]
                    + 3 * mt * t**2 * p2[0]
                    + t**3 * p3[0]
                )
                cy = (
                    mt**3 * p0[1]
                    + 3 * mt**2 * t * p1[1]
                    + 3 * mt * t**2 * p2[1]
                    + t**3 * p3[1]
                )
                cur.append((cx, cy))
            last_pt = p3
        elif op in ("closePath", "endPath"):
            if cur:
                contours.append(cur)
                cur = []
    if cur:
        contours.append(cur)
    return contours


def render_colr_preview(ttf_path: Path, out_png: Path):
    """Directly read COLR + CPAL + glyf from TTF and rasterize sample text & capitals."""
    tt = TTFont(ttf_path)
    cmap = tt.getBestCmap()
    glyph_set = tt.getGlyphSet()
    hmtx = tt["hmtx"]
    colr = tt["COLR"].ColorLayers
    palette = tt["CPAL"].palettes[0]

    W, H = 1600, 600
    canvas = Image.new("RGBA", (W, H), (235, 226, 198, 255))

    def draw_text_line(text: str, start_x: int, baseline_y: int, px_scale: float):
        cx = float(start_x)
        for ch in text:
            gname = cmap.get(ord(ch))
            if gname is None:
                continue
            adv = hmtx[gname][0]
            if gname in colr:
                for layer in colr[gname]:
                    rgba_f = palette[layer.colorID]
                    color = (
                        int(round(rgba_f.red)),
                        int(round(rgba_f.green)),
                        int(round(rgba_f.blue)),
                        int(round(rgba_f.alpha)),
                    )
                    contours = glyph_to_contours(glyph_set, layer.name)
                    if not contours:
                        continue
                    all_pts = [
                        (cx + px * px_scale, baseline_y - py * px_scale)
                        for c in contours
                        for (px, py) in c
                    ]
                    xs = [p[0] for p in all_pts]
                    ys = [p[1] for p in all_pts]
                    bx0 = max(0, int(np.floor(min(xs))) - 1)
                    by0 = max(0, int(np.floor(min(ys))) - 1)
                    bx1 = min(W, int(np.ceil(max(xs))) + 2)
                    by1 = min(H, int(np.ceil(max(ys))) + 2)
                    bw, bh = bx1 - bx0, by1 - by0
                    if bw <= 0 or bh <= 0:
                        continue
                    mask_arr = np.zeros((bh, bw), dtype=np.uint8)
                    for c in contours:
                        if len(c) < 3:
                            continue
                        pts_local = [
                            (cx + px * px_scale - bx0, baseline_y - py * px_scale - by0)
                            for (px, py) in c
                        ]
                        tmp = Image.new("L", (bw, bh), 0)
                        ImageDraw.Draw(tmp).polygon(pts_local, fill=255)
                        mask_arr ^= np.array(tmp, dtype=np.uint8)
                    layer_img = Image.new("RGBA", (bw, bh), color)
                    canvas.paste(layer_img, (bx0, by0), Image.fromarray(mask_arr, "L"))
            cx += adv * px_scale

    draw_text_line("АБВГДЕЁЖЗ012", 45, 195, px_scale=0.115)
    draw_text_line("Once, в царстве 2026!", 45, 390, px_scale=0.14)
    draw_text_line("Жила принцесса: 0123456789 . , ! ?", 45, 550, px_scale=0.105)

    tt.close()
    canvas.convert("RGB").save(out_png, "PNG")
    print("Saved COLR verification preview:", out_png)


def update_manifest(blue_name: str, cap_name: str, storybook_name: str):
    manifest_path = EXPORT_DIR / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {}
    manifest["windows_fonts"] = [
        f"windows_fonts/{blue_name}",
        f"windows_fonts/{cap_name}",
        f"windows_fonts/{storybook_name}",
    ]
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_with_lock_fallback(
    primary_name: str,
    primary_family: str,
    primary_ps: str,
    fallback_name: str,
    fallback_family: str,
    fallback_ps: str,
    glyph_order: list,
    cmap: dict,
    glyf_map: dict,
    hmtx_map: dict,
    colr_layers: dict | None = None,
    cpal_palette: list | None = None,
    ascent: int = ASCENDER,
    descent: int = DESCENDER,
):
    try:
        return configure_and_save_ttf(
            WIN_FONTS_DIR / primary_name,
            primary_family,
            primary_ps,
            glyph_order,
            cmap,
            glyf_map,
            hmtx_map,
            colr_layers=colr_layers,
            cpal_palette=cpal_palette,
            ascent=ascent,
            descent=descent,
        )
    except PermissionError:
        out = configure_and_save_ttf(
            WIN_FONTS_DIR / fallback_name,
            fallback_family,
            fallback_ps,
            glyph_order,
            cmap,
            glyf_map,
            hmtx_map,
            colr_layers=colr_layers,
            cpal_palette=cpal_palette,
            ascent=ascent,
            descent=descent,
        )
        print(f"{primary_name} is locked by Windows/Word; saved to: {out}")
        return out


def main():
    WIN_FONTS_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Tracing {len(UNIQUE_SYMBOLS) + len(PUNCT_FILES)} blue glyphs to vector outlines...")
    traced_blue = {}
    for ch in UNIQUE_SYMBOLS:
        traced_blue[ch] = trace_blue_to_ttglyph(BLUE_DIR / f"{ch}.png")
    for ch, fname in PUNCT_FILES.items():
        traced_blue[ch] = trace_blue_to_ttglyph(BLUE_DIR / fname)

    print(f"Tracing {len(UNIQUE_SYMBOLS)} illuminated capitals/digits into COLR v0 multi-layer vectors...")
    traced_capitals = {}
    for ch in UNIQUE_SYMBOLS:
        traced_capitals[ch] = trace_capital_to_colr_layers(CAPITALS_DIR / f"{ch}.png")
    total_cap_layers = sum(len(v) for v in traced_capitals.values())
    print(f"Total capital vector layers across {len(UNIQUE_SYMBOLS)} tiles: {total_cap_layers}")

    # ---- FONT 1: ShrekCyrillicBlue.ttf (Pure Vector TTF for Word) ----
    glyph_order_1 = [".notdef", "space"]
    glyf_1 = {".notdef": make_notdef_glyph(), "space": make_empty_glyph()}
    hmtx_1 = {".notdef": (500, 60), "space": (320, 0)}
    cmap_1 = {32: "space"}

    for ch in UNIQUE_SYMBOLS:
        gname = f"uni{ord(ch):04X}"
        g, adv = traced_blue[ch]
        glyph_order_1.append(gname)
        glyf_1[gname] = copy.deepcopy(g)
        hmtx_1[gname] = (adv, glyph_lsb(g))
        cmap_1[ord(ch)] = gname
    for up, lo in zip(ALPHABET, LOWER_ALPHABET):
        cmap_1[ord(lo)] = f"uni{ord(up):04X}"
    for lat_up, lat_lo in zip(LATIN_ALPHABET, LATIN_LOWER):
        src_ch = LATIN_SHARED_MAP.get(lat_up, lat_up)
        gname = f"uni{ord(src_ch):04X}"
        cmap_1[ord(lat_up)] = gname
        cmap_1[ord(lat_lo)] = gname

    for ch in PUNCT_FILES:
        gname = f"uni{ord(ch):04X}"
        g, adv = traced_blue[ch]
        glyph_order_1.append(gname)
        glyf_1[gname] = copy.deepcopy(g)
        hmtx_1[gname] = (adv, glyph_lsb(g))
        cmap_1[ord(ch)] = gname
    cmap_1[ord("—")] = f"uni{ord('-'):04X}"
    cmap_1[ord("–")] = f"uni{ord('-'):04X}"
    cmap_1[ord("−")] = f"uni{ord('-'):04X}"
    cmap_1[ord("‐")] = f"uni{ord('-'):04X}"
    for q_alias in ("‘", "’"):
        cmap_1[ord(q_alias)] = f"uni{ord(chr(39)):04X}"
    for dq_alias in ("“", "”", "„"):
        cmap_1[ord(dq_alias)] = f"uni{ord(chr(34)):04X}"

    f1 = save_with_lock_fallback(
        "ShrekCyrillicBlue.ttf",
        "Shrek Cyrillic Blue",
        "ShrekCyrillicBlue",
        "ShrekCyrillicBlue_v3.ttf",
        "Shrek Cyrillic Blue v3",
        "ShrekCyrillicBlueV3",
        glyph_order_1,
        cmap_1,
        glyf_1,
        hmtx_1,
    )
    validate_ttf(f1)

    def build_palette_registry():
        palette = []
        color_to_idx = {}

        def get_idx(rgba):
            if rgba not in color_to_idx:
                color_to_idx[rgba] = len(palette)
                palette.append(rgba)
            return color_to_idx[rgba]

        return palette, get_idx

    # ---- FONT 2: ShrekCyrillicCapitals.ttf (COLR v0 + CPAL Color Font) ----
    glyph_order_2 = [".notdef", "space"]
    glyf_2 = {".notdef": make_notdef_glyph(), "space": make_empty_glyph()}
    hmtx_2 = {".notdef": (500, 60), "space": (420, 0)}
    cmap_2 = {32: "space"}
    colr_2 = {}
    palette_2, get_color_idx_2 = build_palette_registry()

    for ch in UNIQUE_SYMBOLS:
        base_gname = f"cap_{ord(ch):04X}"
        fallback_g = make_framed_capital_fallback(traced_blue[ch][0])
        glyph_order_2.append(base_gname)
        glyf_2[base_gname] = fallback_g
        hmtx_2[base_gname] = (920, glyph_lsb(fallback_g))
        cmap_2[ord(ch)] = base_gname

        layer_entries = []
        for idx, (lglyph, rgba) in enumerate(traced_capitals[ch]):
            lname = f"{base_gname}_l{idx}"
            glyph_order_2.append(lname)
            glyf_2[lname] = copy.deepcopy(lglyph)
            hmtx_2[lname] = (920, glyph_lsb(lglyph))
            layer_entries.append((lname, get_color_idx_2(rgba)))
        colr_2[base_gname] = layer_entries

    for up, lo in zip(ALPHABET, LOWER_ALPHABET):
        cmap_2[ord(lo)] = f"cap_{ord(up):04X}"
    for lat_up, lat_lo in zip(LATIN_ALPHABET, LATIN_LOWER):
        src_ch = LATIN_SHARED_MAP.get(lat_up, lat_up)
        gname = f"cap_{ord(src_ch):04X}"
        cmap_2[ord(lat_up)] = gname
        cmap_2[ord(lat_lo)] = gname

    f2 = save_with_lock_fallback(
        "ShrekCyrillicCapitals.ttf",
        "Shrek Cyrillic Capitals",
        "ShrekCyrillicCapitals",
        "ShrekCyrillicCapitals_v3.ttf",
        "Shrek Cyrillic Capitals v3",
        "ShrekCyrillicCapitalsV3",
        glyph_order_2,
        cmap_2,
        glyf_2,
        hmtx_2,
        colr_layers=colr_2,
        cpal_palette=palette_2,
    )
    validate_ttf(f2)

    # ---- FONT 3: ShrekCyrillicStorybook.ttf (Combined COLR v0 + CPAL Color Font) ----
    # Dramatic drop-cap contrast: uppercase tile 1150 tall (-150..1000) vs lowercase blue scaled 0.66 (~462 cap height)
    story_cap_size = 1150
    story_cap_x = 20
    story_cap_y = -150
    story_cap_adv = 1220
    s_cap = story_cap_size / 860.0
    cap_xf = Transform(
        s_cap,
        0,
        0,
        s_cap,
        story_cap_x - 20.0 * s_cap,
        story_cap_y - (-60.0) * s_cap,
    )
    blue_scale = 0.66

    glyph_order_3 = [".notdef", "space"]
    glyf_3 = {".notdef": make_notdef_glyph(), "space": make_empty_glyph()}
    hmtx_3 = {".notdef": (500, 60), "space": (220, 0)}
    cmap_3 = {32: "space"}
    colr_3 = {}
    palette_3, get_color_idx_3 = build_palette_registry()
    indigo_rgba = (59 / 255.0, 66 / 255.0, 112 / 255.0, 1.0)
    indigo_idx = get_color_idx_3(indigo_rgba)

    for ch in ALPHABET + LATIN_UNIQUE:
        base_gname = f"cap_{ord(ch):04X}"
        fallback_g = make_framed_capital_fallback(
            traced_blue[ch][0],
            size=story_cap_size,
            x_off=story_cap_x,
            y_bottom=story_cap_y,
        )
        glyph_order_3.append(base_gname)
        glyf_3[base_gname] = fallback_g
        hmtx_3[base_gname] = (story_cap_adv, glyph_lsb(fallback_g))
        cmap_3[ord(ch)] = base_gname

        layer_entries = []
        for idx, (lglyph, rgba) in enumerate(traced_capitals[ch]):
            lname = f"{base_gname}_l{idx}"
            scaled_lg = transform_ttglyph(lglyph, cap_xf)
            glyph_order_3.append(lname)
            glyf_3[lname] = scaled_lg
            hmtx_3[lname] = (story_cap_adv, glyph_lsb(scaled_lg))
            layer_entries.append((lname, get_color_idx_3(rgba)))
        colr_3[base_gname] = layer_entries

    for lat_up, cyr_up in LATIN_SHARED_MAP.items():
        cmap_3[ord(lat_up)] = f"cap_{ord(cyr_up):04X}"

    for up, lo in zip(ALPHABET, LOWER_ALPHABET):
        gname = f"blue_{ord(lo):04X}"
        lname = f"{gname}_c"
        g, adv = traced_blue[up]
        sg = scale_ttglyph(g, blue_scale)
        sadv = max(160, int(round(adv * blue_scale)))
        lsb = glyph_lsb(sg)
        glyph_order_3.append(gname)
        glyf_3[gname] = copy.deepcopy(sg)
        hmtx_3[gname] = (sadv, lsb)
        cmap_3[ord(lo)] = gname

        glyph_order_3.append(lname)
        glyf_3[lname] = copy.deepcopy(sg)
        hmtx_3[lname] = (sadv, lsb)
        colr_3[gname] = [(lname, indigo_idx)]

    for lat_up in LATIN_UNIQUE:
        lat_lo = lat_up.lower()
        gname = f"blue_{ord(lat_lo):04X}"
        lname = f"{gname}_c"
        g, adv = traced_blue[lat_up]
        sg = scale_ttglyph(g, blue_scale)
        sadv = max(160, int(round(adv * blue_scale)))
        lsb = glyph_lsb(sg)
        glyph_order_3.append(gname)
        glyf_3[gname] = copy.deepcopy(sg)
        hmtx_3[gname] = (sadv, lsb)
        cmap_3[ord(lat_lo)] = gname

        glyph_order_3.append(lname)
        glyf_3[lname] = copy.deepcopy(sg)
        hmtx_3[lname] = (sadv, lsb)
        colr_3[gname] = [(lname, indigo_idx)]

    for lat_up, cyr_up in LATIN_SHARED_MAP.items():
        cmap_3[ord(lat_up.lower())] = f"blue_{ord(cyr_up.lower()):04X}"

    for ch in DIGITS:
        gname = f"digit_{ord(ch):04X}"
        lname = f"{gname}_c"
        g, adv = traced_blue[ch]
        sg = scale_ttglyph(g, blue_scale)
        sadv = max(160, int(round(adv * blue_scale)))
        lsb = glyph_lsb(sg)
        glyph_order_3.append(gname)
        glyf_3[gname] = copy.deepcopy(sg)
        hmtx_3[gname] = (sadv, lsb)
        cmap_3[ord(ch)] = gname

        glyph_order_3.append(lname)
        glyf_3[lname] = copy.deepcopy(sg)
        hmtx_3[lname] = (sadv, lsb)
        colr_3[gname] = [(lname, indigo_idx)]

    for ch in PUNCT_FILES:
        gname = f"punct_{ord(ch):04X}"
        lname = f"{gname}_c"
        g, adv = traced_blue[ch]
        sg = scale_ttglyph(g, blue_scale)
        sadv = max(160, int(round(adv * blue_scale)))
        lsb = glyph_lsb(sg)
        glyph_order_3.append(gname)
        glyf_3[gname] = copy.deepcopy(sg)
        hmtx_3[gname] = (sadv, lsb)
        cmap_3[ord(ch)] = gname

        glyph_order_3.append(lname)
        glyf_3[lname] = copy.deepcopy(sg)
        hmtx_3[lname] = (sadv, lsb)
        colr_3[gname] = [(lname, indigo_idx)]

    cmap_3[ord("—")] = f"punct_{ord('-'):04X}"
    cmap_3[ord("–")] = f"punct_{ord('-'):04X}"
    cmap_3[ord("−")] = f"punct_{ord('-'):04X}"
    cmap_3[ord("‐")] = f"punct_{ord('-'):04X}"
    for q_alias in ("‘", "’"):
        cmap_3[ord(q_alias)] = f"punct_{ord(chr(39)):04X}"
    for dq_alias in ("“", "”", "„"):
        cmap_3[ord(dq_alias)] = f"punct_{ord(chr(34)):04X}"

    f3 = save_with_lock_fallback(
        "ShrekCyrillicStorybook.ttf",
        "Shrek Cyrillic Storybook",
        "ShrekCyrillicStorybook",
        "ShrekCyrillicStorybook_v3.ttf",
        "Shrek Cyrillic Storybook v3",
        "ShrekCyrillicStorybookV3",
        glyph_order_3,
        cmap_3,
        glyf_3,
        hmtx_3,
        colr_layers=colr_3,
        cpal_palette=palette_3,
        ascent=1060,
        descent=-220,
    )
    validate_ttf(f3)

    update_manifest(f1.name, f2.name, f3.name)

    # ---- Render verification previews ----
    preview = Image.new("RGB", (1500, 680), (235, 226, 198))
    draw = ImageDraw.Draw(preview)
    lines = [
        "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789",
        "Однажды, в далёком царстве: жила-была принцесса!",
        'Once upon a time (2026): . , ! ? - : ; # ( ) \' "test"',
        "Цифры и знаки (0-9): 0 1 2 3 4 5 6 7 8 9 — тест!",
    ]
    y = 40
    for line in lines:
        f_sz = 44 if len(line) > 35 else 52
        fp = ImageFont.truetype(str(f1), size=f_sz)
        draw.text((40, y), line, font=fp, fill=(59, 66, 112))
        y += 120
    preview_out = PREVIEW_DIR / "word_ttf_vector_preview.png"
    preview.save(preview_out, "PNG")
    print("Saved TTF vector verification preview:", preview_out)

    render_colr_preview(f3, PREVIEW_DIR / "word_colr_storybook_preview.png")


if __name__ == "__main__":
    main()

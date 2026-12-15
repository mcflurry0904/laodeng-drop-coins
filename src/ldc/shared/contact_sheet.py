"""Generates visual verification contact_sheet.jpg with IDs and quantitative scores."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

from ldc.shared.schemas.common import ContactSheetItem


def render_contact_sheet(
    items: list[ContactSheetItem],
    base_dir: Path,
    output_path: Path,
    cols: int = 4,
    thumb_size: tuple[int, int] = (320, 420),
    header_px: int = 44,
) -> Path:
    """Render a grid preview sheet so reviewers can accept/reject Colab outputs in seconds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        blank = Image.new("RGB", (640, 200), (24, 24, 28))
        draw = ImageDraw.Draw(blank)
        draw.text((24, 84), "No items generated for contact sheet.", fill=(220, 220, 220))
        blank.save(output_path, quality=90)
        return output_path

    cols = max(1, min(cols, len(items)))
    rows = math.ceil(len(items) / cols)
    cell_w, cell_h = thumb_size[0], thumb_size[1] + header_px
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for idx, item in enumerate(items):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        img_path = base_dir / item.image_rel_path
        if img_path.exists():
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                im_rgb.thumbnail(thumb_size)
                px = x0 + (thumb_size[0] - im_rgb.width) // 2
                py = y0 + header_px + (thumb_size[1] - im_rgb.height) // 2
                canvas.paste(im_rgb, (px, py))
        else:
            draw.rectangle([x0 + 8, y0 + header_px + 8, x0 + cell_w - 8, y0 + cell_h - 8], outline=(160, 70, 70), width=2)
            draw.text((x0 + 16, y0 + header_px + 24), "MISSING IMAGE", fill=(230, 120, 120))

        badge_color = (46, 160, 67) if item.passed else (218, 54, 51)
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + header_px - 1], fill=(32, 34, 40))
        draw.rectangle([x0, y0, x0 + 8, y0 + header_px - 1], fill=badge_color)
        score_txt = f" | {item.score:.3f}" if item.score is not None else ""
        draw.text((x0 + 14, y0 + 6), f"{item.item_id}{score_txt}", fill=(240, 240, 245))
        draw.text((x0 + 14, y0 + 24), item.label[:38], fill=(180, 185, 195))

    canvas.save(output_path, quality=90)
    return output_path

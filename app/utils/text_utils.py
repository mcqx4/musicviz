"""
MusicViz — Text Rendering Utilities
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
from pathlib import Path

from PIL import ImageDraw, ImageFont

from app.config import settings

# Font cache
_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """Load a font by name from assets/fonts directory. Cached."""
    key = (name, size)
    if key not in _font_cache:
        font_path = settings.fonts_dir / name
        if font_path.exists():
            _font_cache[key] = ImageFont.truetype(str(font_path), size)
        else:
            _font_cache[key] = ImageFont.load_default(size)
    return _font_cache[key]


def draw_centered_text(
    draw: ImageDraw.Draw,
    text: str,
    y: int,
    font: ImageFont.FreeTypeFont,
    fill: tuple = (255, 255, 255),
    canvas_width: int = 1080,
    max_width: int | None = None,
    shadow: bool = True,
) -> int:
    """
    Draw horizontally centered text on the canvas.
    Truncates with ellipsis if text exceeds max_width.
    Returns the bottom Y coordinate of the drawn text.
    """
    if max_width is None:
        max_width = canvas_width - 120  # 60px margin each side

    # Truncate if needed
    text = _truncate_text(draw, text, font, max_width)

    bbox = font.getbbox(text)
    text_width = bbox[2] - bbox[0]
    x = (canvas_width - text_width) // 2

    # Shadow for readability
    if shadow:
        draw.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0, 128))

    draw.text((x, y), text, font=font, fill=fill)
    return y + bbox[3] - bbox[1]


def _truncate_text(
    draw: ImageDraw.Draw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> str:
    """Truncate text with ellipsis if it exceeds max_width."""
    bbox = font.getbbox(text)
    if bbox[2] - bbox[0] <= max_width:
        return text

    while len(text) > 0:
        truncated = text + "..."
        bbox = font.getbbox(truncated)
        if bbox[2] - bbox[0] <= max_width:
            return truncated
        text = text[:-1]
    return "..."


def format_time(seconds: float) -> str:
    """Format seconds as M:SS."""
    minutes = int(seconds) // 60
    secs = int(seconds) % 60
    return f"{minutes}:{secs:02d}"

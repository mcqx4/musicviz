"""
MusicViz — Image Processing Utilities
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageEnhance


def prepare_background(
    cover_image: Image.Image, width: int = 1080, height: int = 1920
) -> Image.Image:
    """
    Create blurred darkened background from cover image.
    Cover is resized to fill the canvas, blurred, then darkened.
    """
    bg = ImageOps.fit(cover_image.convert("RGB"), (width, height), Image.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=50))

    # Dark overlay at 45% opacity
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 115))
    bg = bg.convert("RGBA")
    bg = Image.alpha_composite(bg, overlay)
    return bg.convert("RGB")


def prepare_wave_layers(
    palette: list[tuple[int, int, int]],
    width: int = 1080,
    height: int = 1920,
) -> dict:
    """Pre-compute data for animated wave background with distinct colored bands."""
    import colorsys

    colors = list(palette)
    while len(colors) < 3:
        colors = colors + colors
    colors = colors[:3]

    def _adjust(c, sat_mult, val_mult):
        r, g, b = c[0] / 255.0, c[1] / 255.0, c[2] / 255.0
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        s = min(1.0, s * sat_mult)
        v = min(1.0, v * val_mult)
        r2, g2, b2 = colorsys.hsv_to_rgb(h, s, v)
        return np.array([r2 * 255, g2 * 255, b2 * 255], dtype=np.float32)

    # 4 color zones separated by 3 wave boundaries
    zone_colors = [
        _adjust(colors[0], 1.3, 0.25),   # zone 0: very dark primary
        _adjust(colors[1], 1.4, 0.7),    # zone 1: mid-bright secondary
        _adjust(colors[2], 1.5, 0.9),    # zone 2: bright tertiary
        _adjust(colors[0], 1.4, 1.2),    # zone 3: brightest primary
    ]

    half_w = width // 2
    half_h = height // 2

    # X coordinates in pixels for wave computation
    x_px = np.linspace(0.0, half_w, half_w, dtype=np.float32).reshape(1, -1)
    # Y row indices
    y_rows = np.arange(half_h, dtype=np.float32).reshape(-1, 1)

    # 3 wave boundaries at ~30%, 55%, 78% of height
    # Each wave is a sine curve: boundary_y(x) = base_y + amp * sin(x * freq + phase + time * speed)
    wave_defs = [
        {"base_y": 0.30, "amplitude": 0.08, "freq": 1.2 / half_w, "speed": 0.35, "phase": 0.0},
        {"base_y": 0.55, "amplitude": 0.10, "freq": 0.8 / half_w, "speed": -0.25, "phase": 1.8},
        {"base_y": 0.78, "amplitude": 0.07, "freq": 1.5 / half_w, "speed": 0.45, "phase": 3.6},
    ]

    return {
        "x_px": x_px,
        "y_rows": y_rows,
        "wave_defs": wave_defs,
        "zone_colors": zone_colors,
        "half_w": half_w,
        "half_h": half_h,
        "width": width,
        "height": height,
    }


def render_gradient_wave_frame(
    wave_data: dict,
    bass_energy: float,
    frame_index: int,
    fps: int,
) -> Image.Image:
    """Render one frame: colored zones separated by large sine-wave boundaries."""
    half_w = wave_data["half_w"]
    half_h = wave_data["half_h"]
    width = wave_data["width"]
    height = wave_data["height"]
    x_px = wave_data["x_px"]
    y_rows = wave_data["y_rows"]
    defs = wave_data["wave_defs"]
    zone_colors = wave_data["zone_colors"]

    time = frame_index / fps
    bass_amp = 1.0 + bass_energy * 1.0  # waves grow bigger on bass
    two_pi = 2.0 * np.pi

    # Compute 3 wave boundary curves: shape (1, half_w) each — y position per column
    boundaries = []
    for wd in defs:
        curve_y = wd["base_y"] * half_h + (
            wd["amplitude"] * half_h * bass_amp
            * np.sin(x_px * wd["freq"] * two_pi + time * wd["speed"] * two_pi + wd["phase"])
        )
        boundaries.append(curve_y)  # shape (1, half_w)

    # For each pixel, determine which zone it belongs to
    # zone 0: y < boundary[0]
    # zone 1: boundary[0] <= y < boundary[1]
    # zone 2: boundary[1] <= y < boundary[2]
    # zone 3: y >= boundary[2]
    # Use smooth transitions (soft edge ~20px) for anti-aliasing
    edge = 20.0

    canvas = np.zeros((half_h, half_w, 3), dtype=np.float32)
    # Start with zone 0 color everywhere
    canvas[:] = zone_colors[0]

    # Blend each subsequent zone on top
    for i, bnd in enumerate(boundaries):
        # blend_t: 0.0 above boundary, 1.0 below, smooth transition over `edge` pixels
        blend_t = np.clip((y_rows - bnd) / edge, 0.0, 1.0)
        blend_3d = blend_t[:, :, np.newaxis]
        canvas = canvas * (1.0 - blend_3d) + zone_colors[i + 1] * blend_3d

    # Mild darkening for text readability
    canvas *= 0.65

    canvas = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(canvas, "RGB")
    if half_w != width or half_h != height:
        img = img.resize((width, height), Image.BILINEAR)

    return img


def prepare_background_layers(
    cover_image: Image.Image,
    width: int = 1080,
    height: int = 1920,
    palette: list[tuple[int, int, int]] | None = None,
) -> dict:
    """
    Prepare background layers for dynamic animation.
    If palette is provided, pre-computes gradient wave data.
    Falls back to blurred cover background otherwise.
    """
    # Base layer (slightly larger for zoom headroom)
    zoom_margin = 60
    large_w = width + zoom_margin * 2
    large_h = height + zoom_margin * 2

    bg_large = ImageOps.fit(
        cover_image.convert("RGB"), (large_w, large_h), Image.LANCZOS
    )
    bg_large = bg_large.filter(ImageFilter.GaussianBlur(radius=50))

    # Dark overlay
    overlay = Image.new("RGBA", (large_w, large_h), (0, 0, 0, 100))
    bg_rgba = bg_large.convert("RGBA")
    bg_base = Image.alpha_composite(bg_rgba, overlay).convert("RGB")

    # Brighter variant (for bass pulse)
    enhancer = ImageEnhance.Brightness(bg_base)
    bg_bright = enhancer.enhance(1.35)

    # Pre-compute gradient wave data if palette is provided
    wave_data = None
    if palette:
        wave_data = prepare_wave_layers(palette, width, height)

    return {
        "base": bg_base,
        "bright": bg_bright,
        "width": width,
        "height": height,
        "margin": zoom_margin,
        "wave_data": wave_data,
    }


def get_dynamic_background(
    layers: dict,
    bass_energy: float,
    frame_index: int,
    fps: int,
) -> Image.Image:
    """
    Create a dynamic background frame.
    Uses gradient waves if palette was provided, otherwise falls back to
    bass-reactive blurred cover.
    """
    # Use gradient waves when available
    wave_data = layers.get("wave_data")
    if wave_data is not None:
        return render_gradient_wave_frame(wave_data, bass_energy, frame_index, fps)

    # Fallback: blurred cover with bass-reactive zoom and brightness
    width = layers["width"]
    height = layers["height"]
    margin = layers["margin"]

    zoom = int(bass_energy * 8)

    if bass_energy > 0.3:
        blend = min(1.0, (bass_energy - 0.3) / 0.5)
        bg = Image.blend(layers["base"], layers["bright"], blend)
    else:
        bg = layers["base"]

    left = margin - zoom
    top = margin - zoom
    right = left + width + zoom * 2
    bottom = top + height + zoom * 2
    bg = bg.crop((left, top, right, bottom))
    bg = bg.resize((width, height), Image.LANCZOS)

    return bg


def prepare_cover_art(
    cover_image: Image.Image, size: int = 600, corner_radius: int = 28
) -> Image.Image:
    """Resize cover art to square with rounded corners (RGBA)."""
    cover = ImageOps.fit(cover_image.convert("RGB"), (size, size), Image.LANCZOS)
    cover = cover.convert("RGBA")

    # Create rounded corner mask
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([0, 0, size - 1, size - 1], radius=corner_radius, fill=255)
    cover.putalpha(mask)
    return cover


def add_cover_shadow(
    base: Image.Image,
    cover: Image.Image,
    position: tuple[int, int],
    shadow_offset: int = 8,
    shadow_blur: int = 20,
) -> Image.Image:
    """Paste cover art onto base with a drop shadow."""
    shadow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    shadow_layer = Image.new("RGBA", cover.size, (0, 0, 0, 80))
    shadow_layer.putalpha(cover.split()[3])
    shadow.paste(
        shadow_layer,
        (position[0] + shadow_offset, position[1] + shadow_offset),
        shadow_layer,
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=shadow_blur))

    result = base.convert("RGBA")
    result = Image.alpha_composite(result, shadow)
    result.paste(cover, position, cover)
    return result.convert("RGB")

"""
MusicViz — Color Utilities
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
import colorsys

import numpy as np
from PIL import Image
from scipy.cluster.vq import kmeans2


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color string to RGB tuple."""
    hex_color = hex_color.lstrip("#")
    return (
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16),
    )


def rgb_to_hex(r: int, g: int, b: int) -> str:
    """Convert RGB to hex string."""
    return f"#{r:02x}{g:02x}{b:02x}"


def interpolate_color(
    color1: tuple[int, int, int],
    color2: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB colors. t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    return (
        int(color1[0] + (color2[0] - color1[0]) * t),
        int(color1[1] + (color2[1] - color1[1]) * t),
        int(color1[2] + (color2[2] - color1[2]) * t),
    )


def shift_hue_rgb(
    base_color: tuple[int, int, int], shift: float
) -> tuple[int, int, int]:
    """
    Shift the hue of an RGB color by `shift` (0.0 to 1.0 maps to 0-360 degrees).
    Uses HSV color space for the rotation.
    """
    r, g, b = base_color[0] / 255.0, base_color[1] / 255.0, base_color[2] / 255.0
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + shift) % 1.0
    r2, g2, b2 = colorsys.hsv_to_rgb(h, s, v)
    return (int(r2 * 255), int(g2 * 255), int(b2 * 255))


def brighten(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Brighten a color by factor (1.0 = no change, 1.5 = 50% brighter)."""
    return (
        min(255, int(color[0] * factor)),
        min(255, int(color[1] * factor)),
        min(255, int(color[2] * factor)),
    )


def extract_dominant_colors(
    image: Image.Image,
    n_colors: int = 3,
) -> list[tuple[int, int, int]]:
    """Extract dominant colors from an image using k-means clustering."""
    img = image.convert("RGB").resize((150, 150), Image.LANCZOS)
    pixels = np.array(img, dtype=np.float64).reshape(-1, 3)

    centroids, labels = kmeans2(pixels, k=n_colors, iter=20, minit="points")

    # Sort by cluster population (most common first)
    counts = np.bincount(labels, minlength=n_colors)
    order = np.argsort(-counts)
    centroids = centroids[order]

    return [
        (int(round(c[0])), int(round(c[1])), int(round(c[2])))
        for c in centroids
    ]


def pick_accent_color(
    colors: list[tuple[int, int, int]],
) -> tuple[int, int, int]:
    """Pick the most vibrant color from a palette for use as accent."""
    DEFAULT = (139, 92, 246)  # #8B5CF6

    best_score = -1.0
    best_color = DEFAULT

    for color in colors:
        r, g, b = color[0] / 255.0, color[1] / 255.0, color[2] / 255.0
        _, s, v = colorsys.rgb_to_hsv(r, g, b)

        # Penalize near-black and near-gray
        if v < 0.15 or s < 0.10:
            score = 0.0
        else:
            score = s * v

        if score > best_score:
            best_score = score
            best_color = color

    # If all colors are too dull, fall back to default purple
    if best_score < 0.05:
        return DEFAULT

    return best_color


def get_color_palette(
    image: Image.Image,
    user_accent: str | None = None,
    n_colors: int = 3,
) -> tuple[tuple[int, int, int], list[tuple[int, int, int]]]:
    """
    Extract a color palette from the cover image and determine accent color.

    Returns (accent_rgb, palette) where:
    - accent_rgb: chosen accent color (user-provided or auto-detected)
    - palette: list of dominant colors for gradient waves
    """
    palette = extract_dominant_colors(image, n_colors)

    if user_accent and user_accent.strip():
        accent_rgb = hex_to_rgb(user_accent)
    else:
        accent_rgb = pick_accent_color(palette)

    return accent_rgb, palette

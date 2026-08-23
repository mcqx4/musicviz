"""
MusicViz — Base Frame Renderer (shared by all templates)
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
from abc import ABC, abstractmethod

from PIL import Image, ImageDraw, ImageFilter

from app.config import settings
from app.utils.color_utils import hex_to_rgb
from app.utils.image_utils import prepare_cover_art
from app.utils.text_utils import get_font, draw_centered_text, format_time


class BaseFrameRenderer(ABC):
    """
    Abstract base class for all visual templates.

    Provides shared functionality:
    - Text overlay (track name, artist, genre, branding)
    - Dark bands for readability
    - Progress bar with timer
    - Branding logo loading
    - Common layout constants

    Subclasses must implement ``render_frame()``.
    """

    WIDTH = settings.video_width
    HEIGHT = settings.video_height

    # Default layout positions (subclasses may override)
    COVER_SIZE = 520
    COVER_CENTER_X = WIDTH // 2
    COVER_CENTER_Y = 580

    TRACK_NAME_Y = 1200
    ARTIST_NAME_Y = 1290
    GENRE_Y = 1360
    BRANDING_Y = 60
    PROGRESS_Y = 1800
    PROGRESS_WIDTH = 800
    TIME_Y = 1830

    def __init__(
        self,
        cover_image: Image.Image,
        track_name: str,
        artist_name: str,
        genre: str | None,
        accent_color: str,
        total_duration: float,
        fps: int,
        palette: list[tuple[int, int, int]] | None = None,
        branding_logo: Image.Image | None = None,
        branding_text: str = "MusicViz",
    ):
        self.accent_rgb = hex_to_rgb(accent_color)
        self.palette = palette
        self.total_duration = total_duration
        self.fps = fps
        self.dt = 1.0 / fps
        self.num_bars = settings.num_bars

        self._cover_image = cover_image
        self._cover_art = prepare_cover_art(cover_image, self.COVER_SIZE)
        self._text_overlay = self._build_text_overlay(
            track_name, artist_name, genre, branding_text, branding_logo
        )
        self._font_time = get_font("Inter-Regular.ttf", 24)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_band(image: Image.Image, y_top: int, y_bottom: int, alpha: int = 160, fade: int = 25):
        """Draw a full-width horizontal dark band with soft gradient edges."""
        w = image.width
        band = Image.new("RGBA", (w, y_bottom - y_top + fade * 2), (0, 0, 0, 0))
        bd = ImageDraw.Draw(band)
        bd.rectangle([0, fade, w, fade + (y_bottom - y_top)], fill=(0, 0, 0, alpha))
        for i in range(fade):
            a = int(alpha * (i / fade))
            bd.line([(0, i), (w, i)], fill=(0, 0, 0, a))
        for i in range(fade):
            a = int(alpha * (1.0 - i / fade))
            bd.line([(0, fade + (y_bottom - y_top) + i), (w, fade + (y_bottom - y_top) + i)],
                    fill=(0, 0, 0, a))
        image.paste(band, (0, y_top - fade), band)

    @staticmethod
    def _load_branding_logo(logo: Image.Image | None, target_w: int = 700) -> Image.Image | None:
        """Load branding logo PNG, trim and resize."""
        if logo is None:
            logo_path = settings.base_dir / "assets" / "branding" / "logo.png"
            if logo_path.exists():
                logo = Image.open(logo_path)
            else:
                return None
        logo = logo.convert("RGBA")
        bbox = logo.getbbox()
        if bbox:
            logo = logo.crop(bbox)
        w, h = logo.size
        new_h = int(h * target_w / w)
        logo = logo.resize((target_w, new_h), Image.LANCZOS)
        return logo

    def _build_text_overlay(self, track_name, artist_name, genre, branding_text, logo):
        f_track = get_font("Inter-Bold.ttf", 56)
        f_artist = get_font("Inter-Regular.ttf", 38)
        f_genre = get_font("Inter-Regular.ttf", 28)

        brand_logo = self._load_branding_logo(logo)
        overlay = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))

        # Band: track name + artist + genre
        text_top = self.TRACK_NAME_Y - 14
        text_bottom = (self.GENRE_Y + 48) if genre else (self.ARTIST_NAME_Y + 52)
        self._draw_band(overlay, text_top, text_bottom, alpha=210, fade=30)

        # Band: progress bar + time
        self._draw_band(overlay, self.PROGRESS_Y - 16, self.TIME_Y + 40,
                        alpha=210, fade=18)

        # Branding logo
        if brand_logo:
            lx = (self.WIDTH - brand_logo.width) // 2
            overlay.paste(brand_logo, (lx, self.BRANDING_Y), brand_logo)

        draw = ImageDraw.Draw(overlay)
        draw_centered_text(draw, track_name, self.TRACK_NAME_Y,
                           f_track, fill=(255, 255, 255, 255), shadow=False)
        draw_centered_text(draw, artist_name, self.ARTIST_NAME_Y,
                           f_artist, fill=(200, 200, 200, 230), shadow=False)
        if genre:
            draw_centered_text(draw, genre, self.GENRE_Y,
                               f_genre, fill=(*self.accent_rgb, 200), shadow=False)

        bx = (self.WIDTH - self.PROGRESS_WIDTH) // 2
        draw.rounded_rectangle(
            [bx, self.PROGRESS_Y, bx + self.PROGRESS_WIDTH, self.PROGRESS_Y + 4],
            radius=2, fill=(255, 255, 255, 35))
        return overlay

    def _draw_progress(self, draw, current_time):
        progress = min(1.0, current_time / self.total_duration) if self.total_duration > 0 else 0
        bx = (self.WIDTH - self.PROGRESS_WIDTH) // 2
        fw = int(self.PROGRESS_WIDTH * progress)
        if fw > 0:
            draw.rounded_rectangle(
                [bx, self.PROGRESS_Y, bx + fw, self.PROGRESS_Y + 4],
                radius=2, fill=(*self.accent_rgb, 200))
            draw.ellipse(
                [bx + fw - 6, self.PROGRESS_Y - 4, bx + fw + 6, self.PROGRESS_Y + 8],
                fill=(*self.accent_rgb, 230))
        ts = f"{format_time(current_time)} / {format_time(self.total_duration)}"
        bb = self._font_time.getbbox(ts)
        draw.text(((self.WIDTH - bb[2] + bb[0]) // 2, self.TIME_Y),
                  ts, font=self._font_time, fill=(140, 140, 140, 200))

    def _composite_text_and_progress(self, frame: Image.Image, frame_index: int) -> Image.Image:
        """Composite text overlay and progress bar onto a frame. Common finish step."""
        frame = Image.alpha_composite(frame, self._text_overlay)
        pl = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        pd = ImageDraw.Draw(pl)
        self._draw_progress(pd, frame_index / self.fps)
        frame = Image.alpha_composite(frame, pl)
        return frame

    def _paste_cover_with_shadow(self, frame: Image.Image, beat_strength: float = 0.0,
                                 bass_energy: float = 0.0) -> Image.Image:
        """Paste cover art with shadow and optional beat pulse."""
        scale = 1.0 + beat_strength * 0.05 + bass_energy * 0.02
        cover = self._cover_art
        new_size = int(self.COVER_SIZE * scale)
        if new_size != self.COVER_SIZE:
            cover = cover.resize((new_size, new_size), Image.LANCZOS)
        cxp = self.COVER_CENTER_X - new_size // 2
        cyp = self.COVER_CENTER_Y - new_size // 2

        sl = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        si = Image.new("RGBA", cover.size, (0, 0, 0, 70))
        si.putalpha(cover.split()[3])
        sl.paste(si, (cxp + 6, cyp + 6), si)
        sl = sl.filter(ImageFilter.GaussianBlur(radius=15))
        frame = Image.alpha_composite(frame, sl)
        frame.paste(cover, (cxp, cyp), cover)
        return frame

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def render_frame(
        self, frame_index: int, bar_heights: list[float],
        bass_energy: float = 0.0, beat_strength: float = 0.0,
    ) -> bytes:
        """Render a single frame and return raw RGB bytes."""
        ...

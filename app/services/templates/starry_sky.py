"""
MusicViz — Starry Sky Template
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.

Starry sky with nebulae, puffy frequency-reactive clouds,
circular cover-as-moon with radial rays, huge bright meteors, and northern aurora.
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.services.base_renderer import BaseFrameRenderer
from app.utils.color_utils import brighten, interpolate_color


# -----------------------------------------------------------------------
# Star
# -----------------------------------------------------------------------
class _Star:
    """Twinkling background star with optional cross-rays for large ones."""

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
        self.base_r = random.uniform(1.0, 4.0)
        self.phase = random.uniform(0, math.pi * 2)
        self.speed = random.uniform(0.03, 0.08)
        self.base_alpha = random.randint(80, 230)

    def draw(self, draw: ImageDraw.Draw, frame_index: int):
        twinkle = 0.5 + 0.5 * math.sin(self.phase + frame_index * self.speed)
        alpha = int(self.base_alpha * twinkle)
        r = max(1, int(self.base_r * (0.7 + 0.3 * twinkle)))
        draw.ellipse(
            [self.x - r, self.y - r, self.x + r, self.y + r],
            fill=(255, 255, 255, alpha),
        )
        if self.base_r > 2.5:
            ray_len = int(r * 2.5)
            ray_alpha = int(alpha * 0.5)
            for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
                draw.line(
                    [(self.x, self.y),
                     (self.x + dx * ray_len, self.y + dy * ray_len)],
                    fill=(255, 255, 255, ray_alpha), width=1,
                )


# -----------------------------------------------------------------------
# Meteor — HUGE, bright, with glowing head and long gradient tail
# -----------------------------------------------------------------------
class _Meteor:
    """Huge bright meteor with massive glowing head and very long fading tail."""

    def __init__(self, w: int, max_y: int, accent: tuple[int, int, int]):
        self.x = random.uniform(80, w - 80)
        self.y = random.uniform(20, max_y * 0.5)
        angle = random.uniform(0.35, 0.85)
        speed = random.uniform(22, 38)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.life = random.randint(25, 45)
        self.age = 0
        self.accent = accent
        self.trail: list[tuple[float, float]] = []
        self.max_trail = 35

    def update(self):
        self.trail.append((self.x, self.y))
        if len(self.trail) > self.max_trail:
            self.trail.pop(0)
        self.x += self.vx
        self.y += self.vy
        self.age += 1

    @property
    def alive(self):
        return self.age < self.life

    def draw(self, draw: ImageDraw.Draw):
        t = 1.0 - self.age / self.life
        head_alpha = int(255 * t)

        # Tail segments — thick gradient from accent to transparent
        if len(self.trail) >= 2:
            n = len(self.trail)
            for i in range(n - 1):
                frac = (i + 1) / n  # 0=oldest, 1=newest
                seg_alpha = int(head_alpha * frac * 0.7)
                seg_w = max(1, int(10 * frac))
                if seg_alpha > 2:
                    cr = int(255 * frac + self.accent[0] * (1 - frac))
                    cg = int(255 * frac + self.accent[1] * (1 - frac))
                    cb = int(255 * frac + self.accent[2] * (1 - frac))
                    draw.line(
                        [self.trail[i], self.trail[i + 1]],
                        fill=(cr, cg, cb, seg_alpha), width=seg_w,
                    )

        # Line from last trail to head — thick white
        if self.trail:
            draw.line(
                [self.trail[-1], (self.x, self.y)],
                fill=(255, 255, 255, head_alpha), width=8,
            )

        # Outer glow halo
        r3 = 24
        glow_alpha = int(head_alpha * 0.2)
        draw.ellipse(
            [self.x - r3, self.y - r3, self.x + r3, self.y + r3],
            fill=(255, 255, 240, glow_alpha),
        )
        # Mid glow
        r2 = 16
        mid_alpha = int(head_alpha * 0.4)
        draw.ellipse(
            [self.x - r2, self.y - r2, self.x + r2, self.y + r2],
            fill=(255, 255, 245, mid_alpha),
        )
        # Bright core
        r1 = 10
        draw.ellipse(
            [self.x - r1, self.y - r1, self.x + r1, self.y + r1],
            fill=(255, 255, 255, head_alpha),
        )


# -----------------------------------------------------------------------
# Cloud mass — cluster of ellipses forming a puffy cloud
# -----------------------------------------------------------------------
class _CloudMass:
    """A puffy cloud with a wave-like boundary that morphs smoothly with music.

    Shape is defined in polar coordinates: r(angle) = base + harmonics.
    Music energy is smoothed with inertia so the boundary never jerks.
    """

    NUM_POINTS = 64  # polygon resolution

    def __init__(self, cx: float, cy: float, base_scale: float,
                 color: tuple[int, int, int], alpha: int, screen_w: int):
        self.cx = cx
        self.cy = cy
        self.color = color
        self.alpha = alpha
        self.screen_w = screen_w
        self.speed = random.uniform(1.5, 3.5) * random.choice([-1, 1])
        # Base radii (elliptical cloud — wider than tall)
        self.base_rx = int(random.randint(180, 300) * base_scale)
        self.base_ry = int(random.randint(90, 150) * base_scale)
        self._half_span = int(self.base_rx * 1.5)
        self._frame = 0
        # Smoothed energy (lerps toward target, never jumps)
        self._smooth_energy = 0.0
        # 4-5 wave harmonics for boundary shape
        self.harmonics: list[dict] = []
        for _ in range(random.randint(4, 5)):
            self.harmonics.append({
                "freq": random.randint(2, 5),          # spatial freq (bumps around edge)
                "amp": random.uniform(0.06, 0.14),     # base amplitude as fraction of r
                "phase": random.uniform(0, math.pi * 2),
                "drift": random.uniform(0.008, 0.02),  # slow smooth drift
            })

    def update(self, beat_strength: float = 0.0, bass_energy: float = 0.0):
        self.cx += self.speed
        self._frame += 1
        if self.cx > self.screen_w + self._half_span:
            self.cx = -self._half_span
        elif self.cx < -self._half_span:
            self.cx = self.screen_w + self._half_span
        # Very smooth energy: gradual rise, very slow decay
        target = max(beat_strength, bass_energy * 0.6)
        if target > self._smooth_energy:
            self._smooth_energy += (target - self._smooth_energy) * 0.08
        else:
            self._smooth_energy += (target - self._smooth_energy) * 0.02

    def draw(self, draw: ImageDraw.Draw):
        c = self.color
        a = self.alpha
        f = self._frame
        energy = self._smooth_energy
        swell = 1.0 + energy * 0.2
        wave_mult = 1.0 + energy * 1.2

        points = []
        for i in range(self.NUM_POINTS):
            angle = (i / self.NUM_POINTS) * math.pi * 2
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            base_r = (self.base_rx * self.base_ry) / max(1, math.sqrt(
                (self.base_ry * cos_a) ** 2 + (self.base_rx * sin_a) ** 2
            ))
            # Sum of wave harmonics — slowly drifting
            wave = 0.0
            for h in self.harmonics:
                wave += h["amp"] * math.sin(
                    angle * h["freq"] + h["phase"] + f * h["drift"]
                )
            r = base_r * swell * (1.0 + wave * wave_mult)
            px = self.cx + cos_a * r
            py = self.cy + sin_a * r
            points.append((px, py))

        if len(points) >= 3:
            draw.polygon(points, fill=(c[0], c[1], c[2], a))


# -----------------------------------------------------------------------
# Northern Aurora
# -----------------------------------------------------------------------
class _Aurora:
    """Semi-transparent aurora wave above clouds, driven by bass."""

    def __init__(self, y_base: int, width: int, color: tuple[int, int, int]):
        self.y_base = y_base
        self.width = width
        self.color = color
        self.phase = random.uniform(0, math.pi * 2)

    def draw(self, layer: Image.Image, frame_index: int, bass_energy: float):
        if bass_energy < 0.1:
            return
        draw = ImageDraw.Draw(layer)
        alpha_base = int(25 + bass_energy * 45)
        height = 100
        for y_off in range(0, height, 2):
            fade = 1.0 - (y_off / height)
            a = int(alpha_base * fade * min(1.0, bass_energy * 1.5))
            if a <= 0:
                continue
            wave_y = self.y_base - y_off
            for x in range(0, self.width, 3):
                wx = x + int(
                    18 * math.sin(x * 0.007 + frame_index * 0.035 + self.phase + y_off * 0.02)
                )
                draw.point((wx, wave_y), fill=(*self.color, a))


# -----------------------------------------------------------------------
# Starry Sky Renderer
# -----------------------------------------------------------------------
class StarrySkyRenderer(BaseFrameRenderer):
    """Starry sky with puffy clouds, nebulae, moon-cover, huge meteors, aurora."""

    # Text block higher than default
    TRACK_NAME_Y = 1050
    ARTIST_NAME_Y = 1140
    GENRE_Y = 1210

    NUM_STARS = 130
    SKY_LIMIT_Y = 950

    SKY_TOP = (5, 3, 25)
    SKY_MID = (15, 10, 50)
    SKY_HORIZON = (35, 18, 65)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Circular moon cover
        self._cover_art = self._make_moon_cover()

        # Stars
        self._stars = [
            _Star(random.uniform(0, self.WIDTH),
                  random.uniform(30, self.SKY_LIMIT_Y))
            for _ in range(self.NUM_STARS)
        ]
        self._meteors: list[_Meteor] = []

        # Cloud colors — light and visible against dark sky
        self._cloud_colors = [
            interpolate_color(self.accent_rgb, (120, 110, 140), 0.4),  # back: muted light
            interpolate_color(self.accent_rgb, (150, 140, 170), 0.3),  # mid: lighter
            brighten(self.accent_rgb, 1.4),                             # front: bright accent
        ]

        # Create cloud masses in 3 layers
        self._cloud_masses = self._create_clouds()

        # Nebulae
        self._nebulae = self._create_nebulae()

        # Aurora
        self._aurora = _Aurora(
            self.SKY_LIMIT_Y + 50, self.WIDTH,
            brighten(self.accent_rgb, 1.2),
        )

        # Pre-render sky gradient
        self._sky_gradient = self._render_sky_gradient()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _make_moon_cover(self) -> Image.Image:
        """Circular cover art as moon with soft glow."""
        size = self.COVER_SIZE
        cover = ImageOps.fit(self._cover_image.convert("RGB"), (size, size), Image.LANCZOS)
        cover = cover.convert("RGBA")
        mask = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(mask)
        d.ellipse([0, 0, size - 1, size - 1], fill=255)
        cover.putalpha(mask)
        return cover

    def _render_sky_gradient(self) -> Image.Image:
        """Pre-render vertical gradient: dark top → purple horizon → dark bottom."""
        W, H = self.WIDTH, self.HEIGHT
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        horizon = self.SKY_LIMIT_Y
        mid_y = int(horizon * 0.4)

        for y in range(H):
            if y <= mid_y:
                t = y / max(mid_y, 1)
                r = int(self.SKY_TOP[0] + (self.SKY_MID[0] - self.SKY_TOP[0]) * t)
                g = int(self.SKY_TOP[1] + (self.SKY_MID[1] - self.SKY_TOP[1]) * t)
                b = int(self.SKY_TOP[2] + (self.SKY_MID[2] - self.SKY_TOP[2]) * t)
            elif y <= horizon:
                t = (y - mid_y) / max(horizon - mid_y, 1)
                r = int(self.SKY_MID[0] + (self.SKY_HORIZON[0] - self.SKY_MID[0]) * t)
                g = int(self.SKY_MID[1] + (self.SKY_HORIZON[1] - self.SKY_MID[1]) * t)
                b = int(self.SKY_MID[2] + (self.SKY_HORIZON[2] - self.SKY_MID[2]) * t)
            else:
                t = min(1.0, (y - horizon) / (H - horizon))
                r = int(self.SKY_HORIZON[0] * (1.0 - t * 0.6))
                g = int(self.SKY_HORIZON[1] * (1.0 - t * 0.6))
                b = int(self.SKY_HORIZON[2] * (1.0 - t * 0.6))
            arr[y, :, 0] = r
            arr[y, :, 1] = g
            arr[y, :, 2] = b
            arr[y, :, 3] = 255
        return Image.fromarray(arr, "RGBA")

    def _create_nebulae(self) -> Image.Image:
        """Pre-render 2-3 nebula blobs — soft colored ellipses."""
        layer = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        palette = self.palette or [self.accent_rgb]
        num = random.randint(2, 3)
        for i in range(num):
            cx = random.randint(100, self.WIDTH - 100)
            cy = random.randint(120, self.SKY_LIMIT_Y - 150)
            rx = random.randint(120, 250)
            ry = random.randint(80, 180)
            color = palette[i % len(palette)]
            alpha = random.randint(18, 35)
            draw.ellipse(
                [cx - rx, cy - ry, cx + rx, cy + ry],
                fill=(*color, alpha),
            )
        layer = layer.filter(ImageFilter.GaussianBlur(radius=60))
        return layer

    def _create_clouds(self) -> list[list[_CloudMass]]:
        """Create 3 layers of puffy cloud masses across the lower screen."""
        W = self.WIDTH
        layers = []
        # Layer configs: (y_center, num_clouds, scale, alpha)
        configs = [
            (1350, 5, 1.4, 200),    # back: large, high
            (1500, 6, 1.1, 220),    # mid
            (1650, 5, 0.9, 240),    # front: brighter, lower
        ]
        for layer_idx, (y_center, num, scale, alpha) in enumerate(configs):
            color = self._cloud_colors[layer_idx]
            cloud_list = []
            for i in range(num):
                cx = (i + 0.5) / num * W + random.uniform(-60, 60)
                cy = y_center + random.uniform(-40, 40)
                cloud_list.append(_CloudMass(cx, cy, scale, color, alpha, W))
            layers.append(cloud_list)
        return layers

    # ------------------------------------------------------------------
    # Moon glow + radial rays
    # ------------------------------------------------------------------

    def _draw_moon_glow(self, frame: Image.Image, bass_energy: float,
                        beat_strength: float) -> Image.Image:
        W, H = self.WIDTH, self.HEIGHT
        cx = self.COVER_CENTER_X
        cy = self.COVER_CENTER_Y

        glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)

        glow_r = self.COVER_SIZE // 2 + 45 + int(bass_energy * 25)
        glow_alpha = int(45 + bass_energy * 35)
        gd.ellipse(
            [cx - glow_r, cy - glow_r, cx + glow_r, cy + glow_r],
            fill=(*self.accent_rgb, glow_alpha),
        )
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=35))

        ray_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(ray_layer)
        num_rays = 5
        ray_len = self.COVER_SIZE // 2 + 90 + int(beat_strength * 50)
        ray_alpha = int(25 + beat_strength * 40)
        for i in range(num_rays):
            angle = (i / num_rays) * math.pi * 2 + 0.3
            ex = cx + int(math.cos(angle) * ray_len)
            ey = cy + int(math.sin(angle) * ray_len)
            rd.line([(cx, cy), (ex, ey)], fill=(255, 255, 255, ray_alpha), width=1)
        ray_layer = ray_layer.filter(ImageFilter.GaussianBlur(radius=3))

        frame = Image.alpha_composite(frame, glow_layer)
        frame = Image.alpha_composite(frame, ray_layer)
        return frame

    # ------------------------------------------------------------------
    # Main render
    # ------------------------------------------------------------------

    def render_frame(
        self, frame_index: int, bar_heights: list[float],
        bass_energy: float = 0.0, beat_strength: float = 0.0,
    ) -> bytes:
        W, H = self.WIDTH, self.HEIGHT
        cx = self.COVER_CENTER_X
        cy = self.COVER_CENTER_Y
        num_bars = len(bar_heights)

        # Sky gradient background
        frame = self._sky_gradient.copy()

        # Nebulae
        frame = Image.alpha_composite(frame, self._nebulae)

        # Stars
        star_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(star_layer)
        for star in self._stars:
            star.draw(sd, frame_index)
        frame = Image.alpha_composite(frame, star_layer)

        # Meteors on beat — huge and bright
        if beat_strength > 0.25 and len(self._meteors) < 3:
            self._meteors.append(_Meteor(W, self.SKY_LIMIT_Y, self.accent_rgb))

        if self._meteors:
            meteor_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            meteor_draw = ImageDraw.Draw(meteor_layer)
            for m in self._meteors:
                m.update()
                m.draw(meteor_draw)
            # Glow pass — heavy blur composited under the sharp layer
            glow = meteor_layer.filter(ImageFilter.GaussianBlur(radius=12))
            meteor_layer = Image.alpha_composite(glow, meteor_layer)
            self._meteors = [m for m in self._meteors if m.alive]
            frame = Image.alpha_composite(frame, meteor_layer)

        # Moon glow + rays
        frame = self._draw_moon_glow(frame, bass_energy, beat_strength)

        # Paste circular cover — smooth rotation like a vinyl
        angle = (frame_index / self.fps) * 36  # 36 deg/sec = 1 full turn per 10s
        cover = self._cover_art.rotate(-angle, resample=Image.BICUBIC, expand=False)
        cxp = cx - self.COVER_SIZE // 2
        cyp = cy - self.COVER_SIZE // 2
        frame.paste(cover, (cxp, cyp), cover)

        # Aurora above clouds
        aurora_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self._aurora.draw(aurora_layer, frame_index, bass_energy)
        frame = Image.alpha_composite(frame, aurora_layer)

        # Clouds — 3 layers of puffy masses (all reactivity smoothed inside)
        cloud_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cloud_layer)
        for clouds in self._cloud_masses:
            for cloud in clouds:
                cloud.update(beat_strength=beat_strength, bass_energy=bass_energy)
                cloud.draw(cd)

        # Blur for soft puffy edges (not too much — keep visible)
        cloud_layer = cloud_layer.filter(ImageFilter.GaussianBlur(radius=8))
        frame = Image.alpha_composite(frame, cloud_layer)

        # Text + progress
        frame = self._composite_text_and_progress(frame, frame_index)

        return frame.convert("RGB").tobytes()

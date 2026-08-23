"""
MusicViz — Ball-Pit Template (Physics + Drawbridge Doors)
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.

Migrated from original frame_renderer.py — no visual changes.
"""
import math
import random
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.config import settings
from app.services.base_renderer import BaseFrameRenderer
from app.utils.color_utils import shift_hue_rgb, brighten
from app.utils.image_utils import (
    prepare_background_layers,
    get_dynamic_background,
)


# ---------------------------------------------------------------------------
# 3D plastic ball-pit sprite renderer
# ---------------------------------------------------------------------------
_sprite_cache: dict[tuple, Image.Image] = {}


def _render_ball_sprite(radius: int, color: tuple[int, int, int]) -> Image.Image:
    """Render a 3D plastic ball-pit ball using Phong shading."""
    pad = 2
    size = radius * 2 + pad * 2
    if size < 6:
        size = 6
    cx = cy = size / 2.0

    y_arr, x_arr = np.ogrid[:size, :size]
    dx = (x_arr - cx) / max(radius, 1)
    dy = (y_arr - cy) / max(radius, 1)
    dist_sq = dx ** 2 + dy ** 2
    mask = dist_sq <= 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - dist_sq))

    lx, ly, lz = -0.35, -0.55, 0.75
    ln = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= ln; ly /= ln; lz /= ln

    ndotl = np.clip(dx * lx + dy * ly + nz * lz, 0.0, 1.0)
    rx = 2.0 * ndotl * dx - lx
    ry = 2.0 * ndotl * dy - ly
    rz = 2.0 * ndotl * nz - lz
    spec = np.clip(rz, 0.0, 1.0) ** 40

    r, g, b = color
    ambient, diff_k, spec_k = 0.30, 0.60, 0.80

    pr = np.clip((ambient + diff_k * ndotl) * r + spec_k * spec * 255, 0, 255)
    pg = np.clip((ambient + diff_k * ndotl) * g + spec_k * spec * 255, 0, 255)
    pb = np.clip((ambient + diff_k * ndotl) * b + spec_k * spec * 255, 0, 255)

    edge = np.clip((1.0 - np.sqrt(dist_sq)) * max(radius, 1) * 1.5, 0.0, 1.0)
    alpha = np.where(mask, (edge * 255).clip(0, 255), 0)

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, 0] = (pr * mask).astype(np.uint8)
    arr[:, :, 1] = (pg * mask).astype(np.uint8)
    arr[:, :, 2] = (pb * mask).astype(np.uint8)
    arr[:, :, 3] = alpha.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def get_ball_sprite(radius: int, color: tuple[int, int, int]) -> Image.Image:
    qr = max(3, (radius // 2) * 2 + 1)
    key = (qr, color)
    if key not in _sprite_cache:
        _sprite_cache[key] = _render_ball_sprite(qr, color)
    return _sprite_cache[key]


# ---------------------------------------------------------------------------
# Spatial grid for efficient collision detection
# ---------------------------------------------------------------------------
class SpatialGrid:
    """Uniform grid for fast neighbor lookups."""

    def __init__(self, width: int, height: int, cell_size: int = 36):
        self.cell_size = cell_size
        self.width = width
        self.height = height
        self.cells: dict[tuple[int, int], list] = defaultdict(list)

    def clear(self):
        self.cells.clear()

    def add(self, ball):
        cx = int(ball.x) // self.cell_size
        cy = int(ball.y) // self.cell_size
        self.cells[(cx, cy)].append(ball)

    def rebuild(self, balls):
        self.cells.clear()
        for b in balls:
            self.add(b)

    def get_nearby(self, x: float, y: float) -> list:
        cx = int(x) // self.cell_size
        cy = int(y) // self.cell_size
        result = []
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                bucket = self.cells.get((cx + dx, cy + dy))
                if bucket:
                    result.extend(bucket)
        return result


# ---------------------------------------------------------------------------
# Ball-pit ball with real circle-circle collision
# ---------------------------------------------------------------------------
class BurstBall:
    """A plastic ball-pit ball with gravity, bounce, and ball-to-ball collision."""

    GRAVITY = 0.42
    RESTITUTION = 0.28
    FRICTION = 0.80
    AIR_DRAG = 0.996

    def __init__(self, x, y, angle, speed, radius, color):
        self.x = x
        self.y = y
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.radius = radius
        self.color = color
        self.settled = False
        self.draining = False
        self.settled_age = 0
        self._settle_frames = 0
        self._sprite = get_ball_sprite(int(radius), color)

    def update_movement(self, dt: float):
        if self.settled:
            return
        self.vy += self.GRAVITY
        self.x += self.vx * dt * 60
        self.y += self.vy * dt * 60
        self.vx *= self.AIR_DRAG

    def resolve_collisions(self, grid: SpatialGrid, screen_w: int, screen_h: int):
        if self.settled:
            return
        if self.y + self.radius >= screen_h:
            self.y = screen_h - self.radius
            self.vy = -abs(self.vy) * self.RESTITUTION
            self.vx *= self.FRICTION
            self.vx += random.uniform(-1.5, 1.5)
        if self.x - self.radius < 0:
            self.x = self.radius
            self.vx = abs(self.vx) * 0.5
        elif self.x + self.radius > screen_w:
            self.x = screen_w - self.radius
            self.vx = -abs(self.vx) * 0.5
        nearby = grid.get_nearby(self.x, self.y)
        for other in nearby:
            dx = self.x - other.x
            dy = self.y - other.y
            dist_sq = dx * dx + dy * dy
            min_dist = self.radius + other.radius
            if dist_sq < min_dist * min_dist and dist_sq > 0.01:
                dist = math.sqrt(dist_sq)
                nx = dx / dist
                ny = dy / dist
                overlap = min_dist - dist
                self.x += nx * overlap * 1.01
                self.y += ny * overlap * 1.01
                vdotn = self.vx * nx + self.vy * ny
                if vdotn < 0:
                    self.vx -= (1 + self.RESTITUTION) * vdotn * nx
                    self.vy -= (1 + self.RESTITUTION) * vdotn * ny
                    self.vx *= self.FRICTION
                    self.vy *= self.FRICTION
        if self.y + self.radius > screen_h:
            self.y = screen_h - self.radius
            if self.vy > 0:
                self.vy = -self.vy * self.RESTITUTION
        speed_sq = self.vx * self.vx + self.vy * self.vy
        if speed_sq < 2.0:
            self._settle_frames += 1
        else:
            self._settle_frames = 0
        if self._settle_frames >= 3:
            self.settled = True
            self.vx = 0
            self.vy = 0

    def paste_onto(self, image: Image.Image):
        sx = int(self.x - self._sprite.width / 2)
        sy = int(self.y - self._sprite.height / 2)
        if -self._sprite.width < sx < image.width and -self._sprite.height < sy < image.height:
            image.paste(self._sprite, (sx, sy), self._sprite)


# ---------------------------------------------------------------------------
# Ambient dots
# ---------------------------------------------------------------------------
class AmbientDot:
    def __init__(self, w, h):
        self.x = random.uniform(0, w)
        self.y = random.uniform(0, h)
        self.r = random.uniform(1.5, 3.5)
        self.sy = random.uniform(-0.3, -0.05)
        self.phase = random.uniform(0, 6.28)
        self.alpha = random.randint(15, 50)
        self.w, self.h = w, h

    def update(self, bass):
        self.x += math.sin(self.phase) * 0.15
        self.y += self.sy - bass * 0.8
        self.phase += 0.01
        if self.y < -10:
            self.y = self.h + 5
            self.x = random.uniform(0, self.w)

    def draw(self, draw, color):
        ir = int(self.r)
        draw.ellipse(
            [int(self.x) - ir, int(self.y) - ir,
             int(self.x) + ir, int(self.y) + ir],
            fill=(*color, self.alpha),
        )


# ---------------------------------------------------------------------------
# Ball-Pit Renderer
# ---------------------------------------------------------------------------
class BallPitRenderer(BaseFrameRenderer):
    """
    Ball-pit explosion renderer with real ball-to-ball collision physics.
    """

    NUM_AMBIENT = 40
    DOOR_TRIGGER = 200
    DOOR_HEIGHT = 80
    DOOR_Y = 1420
    DOOR_OPEN_SPEED = 0.04
    DOOR_CLOSE_SPEED = 0.025
    GEAR_RADIUS = 38
    GEAR_TEETH = 14

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self._bg_layers = prepare_background_layers(
            self._cover_image, self.WIDTH, self.HEIGHT, palette=self.palette
        )

        # Ball-pit colors — 10 bright hues
        self._ball_colors = []
        for i in range(10):
            c = shift_hue_rgb(self.accent_rgb, i / 10.0)
            self._ball_colors.append(brighten(c, 1.25))

        # Physics state
        self._active_balls: list[BurstBall] = []
        self._settled_balls: list[BurstBall] = []
        self._pushed_balls: list[BurstBall] = []
        self._grid = SpatialGrid(self.WIDTH, self.HEIGHT, cell_size=72)
        self._pile_layer = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))

        # Door state
        self._door_state = "closed"
        self._door_offset = 0.0
        self._door_cooldown = 0
        self._door_sprites = self._create_door_sprites()
        self._gear_sprite = self._create_gear_sprite()
        self._gear_angle = 0.0

        self._ambient = [AmbientDot(self.WIDTH, self.HEIGHT) for _ in range(self.NUM_AMBIENT)]

    # ------------------------------------------------------------------
    # Pile management
    # ------------------------------------------------------------------
    def _settle_ball(self, ball: BurstBall):
        ball.paste_onto(self._pile_layer)
        self._settled_balls.append(ball)
        self._grid.add(ball)

    def _rebuild_pile(self):
        self._pile_layer = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        self._grid = SpatialGrid(self.WIDTH, self.HEIGHT, cell_size=72)
        for ball in self._settled_balls:
            ball.paste_onto(self._pile_layer)
            self._grid.add(ball)

    def _create_door_sprites(self):
        dh = self.DOOR_HEIGHT
        half_w = self.WIDTH // 2
        rng = np.random.default_rng(42)

        def _make_panel(pw):
            img = np.zeros((dh, pw, 4), dtype=np.uint8)
            y_arr = np.arange(dh, dtype=np.float64)
            cyl = np.sin(y_arr / dh * math.pi)
            base = 95 + 65 * cyl
            for x in range(pw):
                noise = rng.integers(-4, 5, size=dh).astype(np.float64)
                v = np.clip(base + noise, 0, 255)
                img[:, x, 0] = (v * 0.90).astype(np.uint8)
                img[:, x, 1] = (v * 0.92).astype(np.uint8)
                img[:, x, 2] = v.astype(np.uint8)
                img[:, x, 3] = 255
            img[0:2, :, :3] = [160, 163, 170]
            img[-2:, :, :3] = [40, 42, 48]
            for rx in range(50, pw - 30, 90):
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        if dx * dx + dy * dy > 9:
                            continue
                        py = dh // 2 + dy
                        px = rx + dx
                        if 0 <= py < dh and 0 <= px < pw:
                            dist = math.sqrt(dx * dx + dy * dy)
                            hl = 1.0 if (dx + dy) < -1 else 0.65
                            b = max(50, min(210, int((130 + (3 - dist) * 20) * hl)))
                            img[py, px, :3] = [int(b * 0.88), int(b * 0.90), b]
            return img

        left_arr = _make_panel(half_w)
        left_arr[:, -2:, :3] = [50, 53, 60]
        left_arr[:, -1, :3] = [35, 38, 45]
        right_arr = _make_panel(half_w)
        right_arr[:, 0, :3] = [35, 38, 45]
        right_arr[:, :2, :3] = [50, 53, 60]
        return Image.fromarray(left_arr, "RGBA"), Image.fromarray(right_arr, "RGBA")

    def _create_gear_sprite(self) -> Image.Image:
        r = self.GEAR_RADIUS
        pad = 6
        size = r * 2 + pad * 2
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        cx = cy = size / 2.0

        tooth_h = r * 0.22
        inner_r = r - tooth_h
        outer_r = r
        points = []
        n = self.GEAR_TEETH
        for i in range(n * 4):
            angle = (i / (n * 4)) * 2 * math.pi
            phase = i % 4
            cr = outer_r if phase < 2 else inner_r
            points.append((cx + math.cos(angle) * cr, cy + math.sin(angle) * cr))
        draw.polygon(points, fill=(135, 138, 148, 255), outline=(75, 78, 88, 255))

        ir = r * 0.55
        draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir],
                     fill=(110, 113, 123, 255), outline=(70, 73, 83, 255), width=2)
        spoke_w = 5
        for a in range(4):
            angle = a * math.pi / 2
            x1 = cx + math.cos(angle) * r * 0.2
            y1 = cy + math.sin(angle) * r * 0.2
            x2 = cx + math.cos(angle) * ir * 0.9
            y2 = cy + math.sin(angle) * ir * 0.9
            draw.line([(x1, y1), (x2, y2)], fill=(90, 93, 103, 255), width=spoke_w)
        hole_r = r * 0.15
        draw.ellipse([cx - hole_r, cy - hole_r, cx + hole_r, cy + hole_r],
                     fill=(25, 27, 32, 255))
        hl_r = r * 0.7
        for i in range(3):
            draw.arc([cx - hl_r + i, cy - hl_r + i, cx + hl_r - i, cy + hl_r - i],
                     200, 280, fill=(180, 183, 195, 60), width=1)
        return img

    def _update_doors(self):
        if self._door_state == "closed":
            if self._door_cooldown > 0:
                self._door_cooldown -= 1
                return
            if len(self._settled_balls) > self.DOOR_TRIGGER:
                self._door_state = "opening"
                for ball in self._settled_balls:
                    ball.settled = False
                    ball.vy = random.uniform(0.5, 2.0)
                    ball.vx = random.uniform(-1, 1)
                    self._pushed_balls.append(ball)
                self._settled_balls = []
                self._rebuild_pile()
            return
        if self._door_state == "opening":
            self._door_offset += self.DOOR_OPEN_SPEED
            self._gear_angle += 12.0
            if self._door_offset >= 1.0:
                self._door_offset = 1.0
                self._door_state = "open"
            return
        if self._door_state == "open":
            self._door_state = "closing"
            return
        if self._door_state == "closing":
            self._door_offset -= self.DOOR_CLOSE_SPEED
            self._gear_angle -= 12.0
            if self._door_offset <= 0:
                self._door_offset = 0
                self._door_state = "closed"
                self._door_cooldown = self.fps * 4
                for ball in self._active_balls:
                    if ball.y + ball.radius > self.DOOR_Y:
                        ball.y = self.DOOR_Y - ball.radius
                        ball.vy = 0
                        ball.vx *= 0.3
                self._pushed_balls.clear()

    def _update_pushed_balls(self):
        for ball in self._pushed_balls:
            ball.vy += BurstBall.GRAVITY * 0.8
            ball.x += ball.vx * self.dt * 60
            ball.y += ball.vy * self.dt * 60
        self._pushed_balls = [b for b in self._pushed_balls if b.y < self.HEIGHT + 100]

    def _resolve_door_collisions(self):
        frac = self._door_offset
        if self._door_state == "closed" or frac < 0.001:
            return
        angle_rad = frac * 80.0 * math.pi / 180.0
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        tan_a = sin_a / cos_a if cos_a > 0.001 else 1000.0
        half_w = self.WIDTH // 2
        panel_extent = half_w * cos_a
        rest = BurstBall.RESTITUTION
        fric = BurstBall.FRICTION

        for ball in self._active_balls + self._pushed_balls:
            bx, by, r = ball.x, ball.y, ball.radius
            if 0 <= bx <= panel_extent:
                panel_y = self.DOOR_Y + bx * tan_a
                if by + r > panel_y:
                    ball.y = panel_y - r
                    nx, ny = sin_a, -cos_a
                    vdotn = ball.vx * nx + ball.vy * ny
                    if vdotn < 0:
                        ball.vx -= (1 + rest) * vdotn * nx
                        ball.vy -= (1 + rest) * vdotn * ny
                        ball.vx *= fric
                        ball.vy *= fric
            elif bx >= self.WIDTH - panel_extent:
                dist_h = self.WIDTH - bx
                panel_y = self.DOOR_Y + dist_h * tan_a
                if by + r > panel_y:
                    ball.y = panel_y - r
                    nx, ny = -sin_a, -cos_a
                    vdotn = ball.vx * nx + ball.vy * ny
                    if vdotn < 0:
                        ball.vx -= (1 + rest) * vdotn * nx
                        ball.vy -= (1 + rest) * vdotn * ny
                        ball.vx *= fric
                        ball.vy *= fric

    @staticmethod
    def _rotate_panel_around(panel: Image.Image, angle_deg: float,
                             pivot: tuple[int, int]) -> tuple[Image.Image, int, int]:
        w, h = panel.size
        px, py = pivot
        buf = int(math.hypot(w, h)) + 20
        canvas = Image.new("RGBA", (buf * 2, buf * 2), (0, 0, 0, 0))
        cx, cy = buf, buf
        canvas.paste(panel, (cx - px, cy - py), panel)
        rotated = canvas.rotate(-angle_deg, resample=Image.BICUBIC, expand=False)
        return rotated, cx, cy

    def _paste_rotated(self, door_layer: Image.Image, rotated: Image.Image,
                       cx: int, cy: int, frame_px: int, frame_py: int):
        sx0 = max(0, cx - frame_px)
        sy0 = max(0, cy - frame_py)
        sx1 = min(rotated.width, cx - frame_px + self.WIDTH)
        sy1 = min(rotated.height, cy - frame_py + self.HEIGHT)
        if sx1 <= sx0 or sy1 <= sy0:
            return
        cropped = rotated.crop((sx0, sy0, sx1, sy1))
        fx = sx0 - cx + frame_px
        fy = sy0 - cy + frame_py
        door_layer.paste(cropped, (fx, fy), cropped)

    def _draw_doors(self, frame: Image.Image) -> Image.Image:
        left_full, right_full = self._door_sprites
        door_y = self.DOOR_Y
        half_w = self.WIDTH // 2
        frac = self._door_offset

        door_layer = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        angle_deg = frac * 80

        rot_l, cx, cy = self._rotate_panel_around(left_full, angle_deg, (0, 0))
        self._paste_rotated(door_layer, rot_l, cx, cy, 0, door_y)

        rot_r, cx, cy = self._rotate_panel_around(right_full, -angle_deg, (half_w, 0))
        self._paste_rotated(door_layer, rot_r, cx, cy, self.WIDTH, door_y)

        gear_size = self._gear_sprite.width
        gear_cy = door_y

        left_gear = self._gear_sprite.rotate(
            -self._gear_angle, resample=Image.BICUBIC, expand=False,
        )
        door_layer.paste(left_gear, (-gear_size // 4, gear_cy - gear_size // 2), left_gear)

        right_gear = self._gear_sprite.rotate(
            self._gear_angle, resample=Image.BICUBIC, expand=False,
        )
        door_layer.paste(
            right_gear,
            (self.WIDTH - gear_size + gear_size // 4, gear_cy - gear_size // 2),
            right_gear,
        )
        return Image.alpha_composite(frame, door_layer)

    # ------------------------------------------------------------------
    # Beat explosion
    # ------------------------------------------------------------------
    def _explode(self, beat_strength: float, bar_heights: list[float]):
        cx = self.COVER_CENTER_X
        cy = self.COVER_CENTER_Y
        num_balls = int(25 + beat_strength * 55)

        for _ in range(num_balls):
            angle = random.uniform(0, math.pi * 2)
            speed = random.uniform(9, 20) * (0.6 + beat_strength * 0.4)
            radius = random.uniform(18, 34)
            color = random.choice(self._ball_colors)
            spawn_dist = 275 + random.uniform(-10, 10)
            sx = cx + math.cos(angle) * spawn_dist
            sy = cy + math.sin(angle) * spawn_dist
            self._active_balls.append(BurstBall(sx, sy, angle, speed, radius, color))

    # ------------------------------------------------------------------
    # Main frame render
    # ------------------------------------------------------------------
    def render_frame(
        self, frame_index: int, bar_heights: list[float],
        bass_energy: float = 0.0, beat_strength: float = 0.0,
    ) -> bytes:

        if beat_strength > 0.05:
            self._explode(beat_strength, bar_heights)

        self._update_doors()
        self._update_pushed_balls()

        effective_floor = self.DOOR_Y if self._door_state == "closed" else self.HEIGHT + 200

        for ball in self._active_balls:
            ball.update_movement(self.dt)
        for ball in self._active_balls:
            ball.resolve_collisions(self._grid, self.WIDTH, effective_floor)
        self._resolve_door_collisions()

        if self._door_state == "closed":
            newly_settled = [b for b in self._active_balls if b.settled]
            self._active_balls = [b for b in self._active_balls if not b.settled]
            for ball in newly_settled:
                self._settle_ball(ball)
        else:
            for ball in self._active_balls:
                ball.settled = False
                ball._settle_frames = 0

        if len(self._active_balls) > 400:
            self._active_balls = self._active_balls[-400:]
        self._active_balls = [b for b in self._active_balls if b.y < self.HEIGHT + 150]

        # Dynamic background
        bg = get_dynamic_background(self._bg_layers, bass_energy, frame_index, self.fps)
        frame = bg.convert("RGBA")

        # Ambient dots
        ambient_layer = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        ad = ImageDraw.Draw(ambient_layer)
        for p in self._ambient:
            p.update(bass_energy)
            p.draw(ad, self.accent_rgb)
        frame = Image.alpha_composite(frame, ambient_layer)

        # Pile of settled balls
        frame = Image.alpha_composite(frame, self._pile_layer)

        # Flying + falling balls
        moving_balls = self._pushed_balls + self._active_balls
        if moving_balls:
            active_layer = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
            for ball in moving_balls:
                ball.paste_onto(active_layer)
            frame = Image.alpha_composite(frame, active_layer)

        # Doors
        frame = self._draw_doors(frame)

        # Flash ring on beat
        if beat_strength > 0.1:
            ring_layer = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
            rd = ImageDraw.Draw(ring_layer)
            ring_r = 275 + int(beat_strength * 40)
            ring_alpha = int(80 * beat_strength)
            r, g, b = self.accent_rgb
            rd.ellipse(
                [self.COVER_CENTER_X - ring_r, self.COVER_CENTER_Y - ring_r,
                 self.COVER_CENTER_X + ring_r, self.COVER_CENTER_Y + ring_r],
                outline=(r, g, b, ring_alpha), width=4,
            )
            frame = Image.alpha_composite(frame, ring_layer)

        # Cover art
        frame = self._paste_cover_with_shadow(frame, beat_strength, bass_energy)

        # Text + progress
        frame = self._composite_text_and_progress(frame, frame_index)

        return frame.convert("RGB").tobytes()

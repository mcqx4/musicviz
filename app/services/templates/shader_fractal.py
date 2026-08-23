"""
MusicViz — Shader Fractal Template
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.

Fractal Cartoon raymarcher (Kali, shadertoy.com/view/XsBXWt).
Nyan Cat cameo (mu6k). Audio: sun size from bass, waves, brightness.
"""
import numpy as np
import moderngl
from pathlib import Path
from PIL import Image

from app.services.base_renderer import BaseFrameRenderer


_QUAD_VERTICES = np.array([
    -1, -1,  1, -1,  -1, 1,
    -1,  1,  1, -1,   1, 1,
], dtype="f4")

_VERTEX_SHADER = """
#version 410
in vec2 in_vert;
void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_FRAGMENT_SHADER = """
#version 410
precision highp float;

uniform vec3  iResolution;
uniform float iTime;
uniform float iBass;
uniform float iBarEnergy;
uniform sampler2D iChannel1;

out vec4 fragColor;

#define RAY_STEPS 150
#define BRIGHTNESS 1.2
#define GAMMA 1.4
#define SATURATION .65
#define detail .001

// Time with offset so camera starts deep inside fractal
#define T ((iTime + 20.0) * .5)

const vec3 origin = vec3(-1., .7, 0.);
float det = 0.0;
float edge = 0.;

mat2 rot(float a) {
    return mat2(cos(a), sin(a), -sin(a), cos(a));
}

vec4 formula(vec4 p) {
    p.xz = abs(p.xz + 1.) - abs(p.xz - 1.) - p.xz;
    p.y -= .25;
    p.xy *= rot(radians(35.));
    p = p * 2. / clamp(dot(p.xyz, p.xyz), .2, 1.);
    return p;
}

float de(vec3 pos) {
    pos.y += sin(pos.z - T * 6.) * (.15 + iBass * .25);
    float hid = 0.;
    vec3 tpos = pos;
    tpos.z = abs(3. - mod(tpos.z, 6.));
    vec4 p = vec4(tpos, 1.);
    for (int i = 0; i < 4; i++) { p = formula(p); }
    float fr = (length(max(vec2(0.), p.yz - 1.5)) - 1.) / p.w;
    float ro = max(abs(pos.x + 1.) - .3, pos.y - .35);
          ro = max(ro, -max(abs(pos.x + 1.) - .1, pos.y - .5));
    pos.z = abs(.25 - mod(pos.z, .5));
          ro = max(ro, -max(abs(pos.z) - .2, pos.y - .3));
          ro = max(ro, -max(abs(pos.z) - .01, -pos.y + .32));
    float d = min(fr, ro);
    return d;
}

vec3 path(float ti) {
    ti *= 1.5;
    vec3 p = vec3(sin(ti), (1. - sin(ti * 2.)) * .5, -ti * 5.) * .5;
    return p;
}

vec3 normal(vec3 p) {
    vec3 e = vec3(0.0, det * 5., 0.0);
    float d1 = de(p - e.yxx), d2 = de(p + e.yxx);
    float d3 = de(p - e.xyx), d4 = de(p + e.xyx);
    float d5 = de(p - e.xxy), d6 = de(p + e.xxy);
    float d = de(p);
    edge = abs(d - 0.5*(d2+d1)) + abs(d - 0.5*(d4+d3)) + abs(d - 0.5*(d6+d5));
    edge = min(1., pow(edge, .55) * 15.);
    return normalize(vec3(d1-d2, d3-d4, d5-d6));
}

// Rainbow trail — pure math, original code
vec4 rainbow(vec2 p) {
    float q = max(p.x, -0.1);
    float s = sin(p.x * 7.0 + T * 70.0) * 0.08;
    p.y += s;
    p.y *= 1.1;

    vec4 c;
    if (p.x > 0.0) c = vec4(0, 0, 0, 0); else
    if (0.0/6.0 < p.y && p.y < 1.0/6.0) c = vec4(255, 43, 14, 255) / 255.0; else
    if (1.0/6.0 < p.y && p.y < 2.0/6.0) c = vec4(255, 168, 6, 255) / 255.0; else
    if (2.0/6.0 < p.y && p.y < 3.0/6.0) c = vec4(255, 244, 0, 255) / 255.0; else
    if (3.0/6.0 < p.y && p.y < 4.0/6.0) c = vec4(51, 234, 5, 255) / 255.0; else
    if (4.0/6.0 < p.y && p.y < 5.0/6.0) c = vec4(8, 163, 255, 255) / 255.0; else
    if (5.0/6.0 < p.y && p.y < 6.0/6.0) c = vec4(122, 85, 255, 255) / 255.0; else
    if (abs(p.y) - .05 < 0.0001) c = vec4(0., 0., 0., 1.); else
    if (abs(p.y - 1.) - .05 < 0.0001) c = vec4(0., 0., 0., 1.); else
        c = vec4(0, 0, 0, 0);
    c.a *= .8 - min(.8, abs(p.x * .08));
    c.xyz = mix(c.xyz, vec3(length(c.xyz)), .15);
    return c;
}

// Nyan Cat — 1080x126 spritesheet (6 frames of 180x126)
vec4 nyan(vec2 p) {
    float ns = 3.0;
    float frame = floor(mod(iTime * ns, 6.0));

    // Cat region in p-space (isotropic dir.xy × 5)
    // Frame is 180×126, keep correct aspect ratio
    float catW = 1.5;                      // full width in p-units
    float catH = catW * 126.0 / 180.0;    // full height, preserving aspect

    vec2 catuv = vec2(p.x / catW, p.y / catH);  // [-0.5, 0.5] when inside

    float fw = 1.0 / 6.0;
    vec2 texUV = vec2(
        (catuv.x + 0.5) * fw + frame * fw,
        catuv.y + 0.5
    );

    vec4 color = vec4(0.0);
    if (catuv.x > -0.5 && catuv.x < 0.5 && catuv.y > -0.5 && catuv.y < 0.5) {
        color = texture(iChannel1, texUV);
        if (color.a < 0.1 || length(color.rgb) < 0.08) color.a = 0.0;
    }
    return color;
}

vec3 raymarch(in vec3 from, in vec3 dir) {
    edge = 0.;
    vec3 p, norm;
    float d = 100.;
    float totdist = 0.;
    for (int i = 0; i < RAY_STEPS; i++) {
        if (d > det && totdist < 25.0) {
            p = from + totdist * dir;
            d = de(p);
            det = detail * exp(.13 * totdist);
            totdist += d;
        }
    }
    vec3 col = vec3(0.);
    p -= (det - d) * dir;
    norm = normal(p);
    col = (1. - abs(norm)) * max(0., 1. - edge * .8);

    totdist = clamp(totdist, 0., 26.);
    dir.y -= .02;

    // Sun — reacts to bass (original: sunsize = 7 - audioValue * 5)
    float sunsize = 7. - iBass * 5.;
    float an = atan(dir.x, dir.y) + iTime * 1.5;
    float s = pow(clamp(1.0 - length(dir.xy) * sunsize - abs(.2 - mod(an, .4)), 0., 1.), .1);
    float sb = pow(clamp(1.0 - length(dir.xy) * (sunsize - .2) - abs(.2 - mod(an, .4)), 0., 1.), .1);
    float sg = pow(clamp(1.0 - length(dir.xy) * (sunsize - 4.5) - .5 * abs(.2 - mod(an, .4)), 0., 1.), 3.);
    float y = mix(.45, 1.2, pow(smoothstep(0., 1., .75 - dir.y), 2.)) * (1. - sb * .5);

    // Background sky and sun — rays slightly toned down for 9:16
    vec3 backg = vec3(0.5, 0., 1.) * ((1.-s)*(1.-sg)*y + (1.-sb)*sg*vec3(1.,.8,0.15)*2.);
         backg += vec3(1., .9, .1) * s;
         backg = max(backg, sg * vec3(1., .9, .5) * .7);

    col = mix(vec3(1., .9, .3), col, exp(-.004 * totdist * totdist));
    if (totdist > 25.) col = backg;
    col = pow(col, vec3(GAMMA)) * BRIGHTNESS;
    col = mix(vec3(length(col)), col, SATURATION);
    col *= vec3(1., .9, .85);

    // Nyan Cat + rainbow
    dir.yx *= rot(dir.x);
    vec2 ncatpos = (dir.xy + vec2(-3. + mod(-T, 6.), -.27));
    vec4 ncat = nyan(ncatpos * 5.);
    vec4 rain = rainbow(ncatpos * 10. + vec2(.8, .5));
    if (totdist > 8.) col = mix(col, max(vec3(.2), rain.xyz), rain.a * .9);
    if (totdist > 8.) col = mix(col, max(vec3(.2), ncat.xyz), ncat.a * .9);

    return col;
}

vec3 move(inout vec3 dir) {
    vec3 go = path(T);
    vec3 adv = path(T + .7);
    float hd = de(adv);
    vec3 advec = normalize(adv - go);
    float an = adv.x - go.x;
    an *= min(1., abs(adv.z - go.z)) * sign(adv.z - go.z) * .7;
    dir.xy *= mat2(cos(an), sin(an), -sin(an), cos(an));
    an = advec.y * 1.7;
    dir.yz *= mat2(cos(an), sin(an), -sin(an), cos(an));
    an = atan(advec.x, advec.z);
    dir.xz *= mat2(cos(an), sin(an), -sin(an), cos(an));
    return go;
}

void main() {
    vec2 uv = gl_FragCoord.xy / iResolution.xy * 2. - 1.;
    vec2 oriuv = uv;
    uv.y *= iResolution.y / iResolution.x;
    float fov = .9 - max(0., .7 - iTime * .3);  // starts zoomed in, opens up
    vec3 dir = normalize(vec3(uv * fov, 1.));
    dir.yz *= rot(-0.05);
    vec3 from = origin + move(dir);
    vec3 color = raymarch(from, dir);

    // Border vignette
    color = mix(vec3(0.), color, pow(max(0., .95 - length(oriuv * oriuv * oriuv * vec2(1.05, 1.1))), .3));

    fragColor = vec4(color, 1.);
}
"""

_NYAN_SPRITE_PATH = Path(__file__).resolve().parent.parent.parent.parent / "assets" / "nyan_cat.png"


class ShaderFractalRenderer(BaseFrameRenderer):
    """Fractal Cartoon — camera flies through Amazing Surface fractal."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self._ctx = moderngl.create_standalone_context()

        prog = self._ctx.program(
            vertex_shader=_VERTEX_SHADER,
            fragment_shader=_FRAGMENT_SHADER,
        )

        vbo = self._ctx.buffer(_QUAD_VERTICES.tobytes())
        self._vao = self._ctx.vertex_array(prog, [(vbo, "2f", "in_vert")])

        self._u_resolution = prog["iResolution"]
        self._u_time = prog["iTime"]
        self._u_bass = prog["iBass"]
        self._u_resolution.value = (float(self.WIDTH), float(self.HEIGHT), 1.0)
        prog["iChannel1"].value = 1

        # Nyan Cat spritesheet (1080x126, 6 frames, RGBA)
        nyan_img = Image.open(_NYAN_SPRITE_PATH).convert("RGBA")
        nyan_img = nyan_img.transpose(Image.FLIP_TOP_BOTTOM)
        self._nyan_tex = self._ctx.texture(nyan_img.size, 4, nyan_img.tobytes())
        self._nyan_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._nyan_tex.repeat_x = False
        self._nyan_tex.repeat_y = False

        # Framebuffer
        self._fbo = self._ctx.framebuffer(
            color_attachments=[self._ctx.texture(
                (self.WIDTH, self.HEIGHT), 4, dtype="f1"
            )]
        )

        # Smoothing state
        self._out_bass = 0.0

    def render_frame(
        self, frame_index: int, bar_heights: list[float],
        bass_energy: float = 0.0, beat_strength: float = 0.0,
    ) -> bytes:
        # Absolute bass value (like original audio texture) + beat spikes
        # Maps bass_energy ~0.3-0.7 → 0-1, plus beat emphasis
        base_bass = max(0.0, (bass_energy - 0.3)) * 2.5
        target_bass = min(1.0, base_bass + beat_strength * 0.6)

        # Smooth — rise fast, decay moderate
        self._out_bass += (target_bass - self._out_bass) * (0.3 if target_bass > self._out_bass else 0.1)

        self._u_time.value = frame_index / self.fps
        self._u_bass.value = self._out_bass

        self._fbo.use()
        self._nyan_tex.use(location=1)
        self._vao.render(moderngl.TRIANGLES)

        raw = self._fbo.read(components=4)
        img = Image.frombytes("RGBA", (self.WIDTH, self.HEIGHT), raw)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)

        frame = self._paste_cover_with_shadow(img)
        frame = self._composite_text_and_progress(frame, frame_index)

        return frame.convert("RGB").tobytes()

"""
MusicViz — Shader Inversion Template
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.

"The Inversion Machine" raymarcher (Kali, shadertoy.com/view/XljGDz).
Sphere-inverted fractal tubes with atmospheric glow and VHS glitch.
Audio: vibration from bass, core glow pulses, glitch on beats.
"""
import numpy as np
import moderngl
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

out vec4 fragColor;

const float width = .22;
const float scale = 4.;
const float detail = .002;

vec3 lightdir = -vec3(.2, .5, 1.);

mat2 rot;

float rand(vec2 co) {
    return fract(sin(dot(co.xy, vec2(12.9898, 78.233))) * 43758.5453);
}

float de(vec3 p) {
    float t = iTime;
    float dotp = dot(p, p);
    p = p / dotp * scale;
    p = sin(p + vec3(sin(1. + t) * 2., -t, -t * 2.));
    float d = length(p.yz) - width;
    d = min(d, length(p.xz) - width);
    d = min(d, length(p.xy) - width);
    d = min(d, length(p * p * p) - width * .3);
    return d * dotp / scale;
}

vec3 normal(vec3 p) {
    vec3 e = vec3(0.0, detail, 0.0);
    return normalize(vec3(
        de(p + e.yxx) - de(p - e.yxx),
        de(p + e.xyx) - de(p - e.xyx),
        de(p + e.xxy) - de(p - e.xxy)
    ));
}

vec3 light(in vec3 p, in vec3 dir) {
    vec3 ldir = normalize(lightdir);
    vec3 n = normal(p);
    float diff = max(0., dot(ldir, -n)) + .1 * max(0., dot(normalize(dir), -n));
    vec3 r = reflect(ldir, n);
    float spec = max(0., dot(dir, -r));
    float li = diff + pow(spec, 20.) * .7;
    // Surface color from normals — cool blues/purples to warm tones
    vec3 surfCol = .5 + .4 * cos(6.2832 * (n * .5 + vec3(0.0, .33, .67)));
    return surfCol * li;
}

vec3 raymarch(in vec3 from, in vec3 dir, in vec2 fragCoord) {
    vec2 uv = fragCoord.xy / iResolution.xy * 2. - 1.;
    uv.y *= iResolution.y / iResolution.x;
    float st, d, totdist = st = 0.;
    vec3 col;
    vec3 p;
    float ra = rand(uv.xy * iTime) - .5;
    float ras = max(0., sign(-.5 + rand(vec2(1.3456, .3573) * floor(30. + iTime * 20.))));
    float rab = rand(vec2(1.2439, 2.3453) * floor(10. + iTime * 40.)) * ras;
    float rac = rand(vec2(1.1347, 1.0331) * floor(40. + iTime));
    float ral = rand(1. + floor(uv.yy * 300.) * iTime) - .5;
    for (int i = 0; i < 60; i++) {
        p = from + totdist * dir;
        d = de(p);
        if (d < detail || totdist > 2.) break;
        totdist += d;
        st += max(0., .04 - d);
    }
    vec2 li = uv * rot;
    float bg = .45 * pow(1.5 - min(1., length(li + vec2(0., -.6))), 1.5);
    vec3 backg = bg * vec3(.4, .5, .8);  // blue-ish background
    if (d < detail) {
        col = light(p - detail * dir, dir);
    } else {
        col = backg;
    }
    // Atmospheric glow — warm, reacts to audio energy
    col += smoothstep(0., 1., st) * .8 * (.1 + rab + iBarEnergy * .4) * vec3(1., .7, .4);
    // Core glow — purple, pulses with bass
    col += pow(max(0., 1. - length(p)), 8.) * (.5 + 10. * rab + iBass * 6.) * vec3(.7, .4, 1.);
    col += pow(max(0., 1. - length(p)), 30.) * 50. * vec3(1., .9, .8);
    col = mix(col, backg, 1.0 - exp(-.25 * pow(totdist, 3.)));
    // VHS glitch — more likely on bass peaks
    if (rac > .7 - iBass * .2) col = col * .7 + vec3(.3 + ra + ral * .5) * mod(uv.y + iTime * 2., .25);
    col = mix(col, vec3(.5 + ra + ral * .5), max(0., 3. - iTime) / 3.);
    return col + vec3(ra * .03 + (ral * .1 + ra * .1) * rab);
}

void main() {
    float t = iTime * .2;
    vec2 uv = gl_FragCoord.xy / iResolution.xy * 2. - 1.;
    uv.y *= iResolution.y / iResolution.x;
    vec3 from = vec3(0., 0.1, -1.2);
    vec3 dir = normalize(vec3(uv, 1.));
    rot = mat2(cos(t), sin(t), -sin(t), cos(t));
    dir.xy = dir.xy * rot;
    vec3 col = raymarch(from, dir, gl_FragCoord.xy);
    col = pow(max(col, 0.), vec3(1.25));
    fragColor = vec4(col, 1.0);
}
"""


class ShaderInversionRenderer(BaseFrameRenderer):
    """The Inversion Machine — sphere-inverted fractal with VHS glitch."""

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
        self._u_bar_energy = prog["iBarEnergy"]
        self._u_resolution.value = (float(self.WIDTH), float(self.HEIGHT), 1.0)

        # Framebuffer
        self._fbo = self._ctx.framebuffer(
            color_attachments=[self._ctx.texture(
                (self.WIDTH, self.HEIGHT), 4, dtype="f1"
            )]
        )

        # Smoothing state
        self._out_bass = 0.0
        self._out_energy = 0.0

    def render_frame(
        self, frame_index: int, bar_heights: list[float],
        bass_energy: float = 0.0, beat_strength: float = 0.0,
    ) -> bytes:
        avg_energy = sum(bar_heights) / len(bar_heights) if bar_heights else 0.0

        # Absolute bass + beat spikes
        base_bass = max(0.0, (bass_energy - 0.3)) * 2.5
        target_bass = min(1.0, base_bass + beat_strength * 0.5)
        self._out_bass += (target_bass - self._out_bass) * (0.3 if target_bass > self._out_bass else 0.1)

        # Bar energy
        target_energy = min(1.0, avg_energy + beat_strength * 0.3)
        self._out_energy += (target_energy - self._out_energy) * (0.3 if target_energy > self._out_energy else 0.1)

        self._u_time.value = frame_index / self.fps
        self._u_bass.value = self._out_bass
        self._u_bar_energy.value = self._out_energy

        self._fbo.use()
        self._vao.render(moderngl.TRIANGLES)

        raw = self._fbo.read(components=4)
        img = Image.frombytes("RGBA", (self.WIDTH, self.HEIGHT), raw)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)

        frame = self._paste_cover_with_shadow(img)
        frame = self._composite_text_and_progress(frame, frame_index)

        return frame.convert("RGB").tobytes()

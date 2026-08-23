"""
MusicViz — Shader Blob Template
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.

Raymarched organic blob (GLKITTY 2016, shadertoy.com/view/4tcXRr).
Audio reacts through inner glow: brightness pulses with bass,
color shifts with frequencies. Shape stays smooth.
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
uniform sampler2D iChannel0;

out vec4 fragColor;

vec3 rotateY(vec3 v, float t) {
    float cost = cos(t); float sint = sin(t);
    return vec3(v.x * cost + v.z * sint, v.y, -v.x * sint + v.z * cost);
}

float smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5*(b-a)/k, 0.0, 1.0);
    return mix(b, a, h) - k*h*(1.0-h);
}

float noise(vec3 p) {
    float t = iTime;
    vec3 np = normalize(p);
    float a = texture(iChannel0, t/20. + np.xy).x;
    float b = texture(iChannel0, t/20. + .77 + np.yz).x;
    a = mix(a, .5, abs(np.x));
    b = mix(b, .5, abs(np.z));
    float noise = a + b - .4;
    noise = mix(noise, .5, abs(np.y)/2.);
    return noise;
}

float map(vec3 p) {
    // Original SDF
    float d = (-1.*length(p)+3.) + 1.5*noise(p);
    d = min(d, (length(p)-1.5) + 1.5*noise(p));
    float m = 1.5; float s = .03;
    d = smin(d, max(abs(p.x)-s, abs(p.y+p.z*.2)-.07), m);
    d = smin(d, max(abs(p.z)-s, abs(p.x+p.y/2.)-.07), m);
    d = smin(d, max(abs(p.z-p.y*.4)-s, abs(p.x-p.y*.2)-.07), m);
    d = smin(d, max(abs(p.z*.2-p.y)-s, abs(p.x+p.z)-.07), m);
    d = smin(d, max(abs(p.z*(-.2)+p.y)-s, abs(-p.x+p.z)-.07), m);

    return d;
}

void main() {
    vec2 uv = gl_FragCoord.xy * 2.0 / iResolution.xy - 1.0;
    uv.x *= iResolution.x / iResolution.y;
    uv *= 1.3;
    vec3 ray = normalize(vec3(uv, 1.0));

    vec3 color = vec3(0);
    const int rayCount = 1024;

    float t = 0.;
    for (int r = 1; r <= rayCount; r++) {
        vec3 p = vec3(0, 0, -3.) + ray * t;

        // Original rotation & deformation
        p = rotateY(p, iTime/3.);
        float mask = max(0., (1.-length(p/3.)));
        p = rotateY(p, mask*sin(iTime/2.)*1.2);
        p.y += sin(iTime+p.x)*mask*.5;
        p *= 1.1 + (sin(iTime/2.)*mask*.3);

        // Center breathes with audio (mask=1 center, 0 tentacles)
        p *= 1.0 + iBass * mask * 2.0;

        float d = map(p);

        if (t > 20.0) break;
        if ((d < 0.01 && t > 0.8) || r == rayCount) {
            float iter = float(r) / float(rayCount);
            float ao = (1.-iter);
            ao *= ao;
            ao = 1.-ao;

            // === INNER GLOW ===
            float glowMask = max(0., (1.-length(p/2.)));
            glowMask *= abs(sin(iTime*-1.5 + length(p) + p.x) - .2);
            float noiseTerm = max(0., noise(p)*4.-2.6);

            // Base glow — pulses with audio (original mask, only center)
            float glowPulse = 2.0 + iBass * 8.0 + iBarEnergy * 5.0;
            color += glowPulse * vec3(.1, 1., .8) * noiseTerm * glowMask;

            // Audio boost — cycling color on top
            float hue = iBass * 6.2832;
            vec3 reactColor = vec3(
                0.5 + 0.5*sin(hue),
                0.5 + 0.5*sin(hue + 2.094),
                0.5 + 0.5*sin(hue + 4.189)
            );
            color += iBarEnergy * 12.0 * reactColor * noiseTerm * glowMask;

            // Ambient — STATIC (original shader)
            color += vec3(.1, .5, .6) * ao * 6.;

            // Depth fog
            color += vec3(.27, .2, .4) * (t/8.);

            color *= 2.;
            color -= .15;
            color = clamp(color, 0.0, 1.0);

            break;
        }

        t += max(d * .5, 0.005);
    }

    // Vignette
    uv = gl_FragCoord.xy / iResolution.xy;
    uv *= 1.0 - uv.yx;
    float vig = uv.x*uv.y * 20.0;
    vig = pow(vig, 0.25);
    color *= vig;

    // Color adjustment
    color.y *= .8;
    color.x *= 1.5;

    fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
"""


class ShaderBlobRenderer(BaseFrameRenderer):
    """Raymarched blob — original shape, inner glow pulses with audio."""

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

        # Noise texture
        noise_data = np.random.randint(0, 256, (256, 256), dtype=np.uint8)
        self._noise_tex = self._ctx.texture((256, 256), 1, noise_data.tobytes())
        self._noise_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._noise_tex.repeat_x = True
        self._noise_tex.repeat_y = True

        # Framebuffer
        self._fbo = self._ctx.framebuffer(
            color_attachments=[self._ctx.texture(
                (self.WIDTH, self.HEIGHT), 4, dtype="f1"
            )]
        )

        # Smoothing for dynamic range
        self._slow_bass = 0.0
        self._fast_bass = 0.0
        self._slow_energy = 0.0
        self._fast_energy = 0.0
        self._out_bass = 0.0
        self._out_energy = 0.0

    def render_frame(
        self, frame_index: int, bar_heights: list[float],
        bass_energy: float = 0.0, beat_strength: float = 0.0,
    ) -> bytes:
        avg_energy = sum(bar_heights) / len(bar_heights) if bar_heights else 0.0

        # Fast/slow smoothing to extract dynamic range from near-constant values
        self._fast_bass += (bass_energy - self._fast_bass) * 0.3
        self._slow_bass += (bass_energy - self._slow_bass) * 0.02
        reactive_bass = min(1.0, max(0.0, (self._fast_bass - self._slow_bass)) * 12.0)

        self._fast_energy += (avg_energy - self._fast_energy) * 0.3
        self._slow_energy += (avg_energy - self._slow_energy) * 0.02
        reactive_energy = min(1.0, max(0.0, (self._fast_energy - self._slow_energy)) * 12.0)

        # Add beat_strength for spikes on beats
        reactive_bass = min(1.0, reactive_bass + beat_strength * 0.5)
        reactive_energy = min(1.0, reactive_energy + beat_strength * 0.4)

        # Smooth output — rise fast, decay slow
        self._out_bass += (reactive_bass - self._out_bass) * (0.25 if reactive_bass > self._out_bass else 0.08)
        self._out_energy += (reactive_energy - self._out_energy) * (0.25 if reactive_energy > self._out_energy else 0.08)

        self._u_time.value = frame_index / self.fps
        self._u_bass.value = self._out_bass
        self._u_bar_energy.value = self._out_energy

        self._fbo.use()
        self._noise_tex.use(location=0)
        self._vao.render(moderngl.TRIANGLES)

        raw = self._fbo.read(components=4)
        img = Image.frombytes("RGBA", (self.WIDTH, self.HEIGHT), raw)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)

        frame = self._paste_cover_with_shadow(img)
        frame = self._composite_text_and_progress(frame, frame_index)

        return frame.convert("RGB").tobytes()

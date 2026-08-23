<h1 align="center">🎬 MusicViz</h1>

<p align="center">
  <b>A video synthesizer for music: drop in a track and cover art — get a branded 1080×1920 story video with beat-reactive visuals.</b><br>
  FFT audio analysis drives six visual engines: two 2D scenes rendered with Pillow and four GPU raymarchers in GLSL.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/FastAPI-async%20API-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/librosa-FFT%20%2B%20beat%20detection-7c4dff" alt="librosa">
  <img src="https://img.shields.io/badge/moderngl-GLSL%204.1-orange" alt="moderngl">
  <img src="https://img.shields.io/badge/FFmpeg-H.264%20%2B%20AAC-007808" alt="FFmpeg">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

---

## Templates

> ▶️ **Every preview below is clickable — the link opens a 12-second MP4 with sound**, so you can hear how the visuals lock to the beat ([demo/showcase](demo/showcase)).

| `ball_pit` | `starry_sky` | `shader_blob` |
| :---: | :---: | :---: |
| [![ball_pit](docs/media/ball_pit.gif)](demo/showcase/ball_pit.mp4) | [![starry_sky](docs/media/starry_sky.gif)](demo/showcase/starry_sky.mp4) | [![shader_blob](docs/media/shader_blob.gif)](demo/showcase/shader_blob.mp4) |
| Particle balls with collision physics, gear-driven drawbridge gates, gradient waves | Starry sky with nebulae, 3 spline-smoothed mountain layers, cover-as-moon, meteors, bass-driven aurora | Raymarched organic blob — inner glow pulses with the music, core breathes on bass |

| `shader_fractal` | `shader_synth` | `shader_inversion` |
| :---: | :---: | :---: |
| [![shader_fractal](docs/media/shader_fractal.gif)](demo/showcase/shader_fractal.mp4) | [![shader_synth](docs/media/shader_synth.gif)](demo/showcase/shader_synth.mp4) | [![shader_inversion](docs/media/shader_inversion.gif)](demo/showcase/shader_inversion.mp4) |
| Camera flight through a fractal cartoon world — the sun reacts to bass; Nyan Cat cameo | Camera drifts over a modular synth panel — VU meters track energy, LEDs pulse on beats | Sphere-inverted fractal of tubes, atmospheric glow, VHS glitch fired by beats |

The four `shader_*` templates are GPU raymarchers adapted from Shadertoy works (attribution in each file and in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); the audio-reactive uniforms, music mapping and integration are original.

## How it works

```
audio file ──► librosa / scipy ──► per-frame features        cover art ──► k-means palette,
              (FFT spectrum, beat_track + onset peaks,                     rounded corners, shadow,
               bass / energy envelopes)                                    beat-synced pulse
                          │                                                     │
                          ▼                                                     ▼
              template renderer (one per style)  ◄──  branding logo, track title / artist / genre,
              Pillow 2D  or  moderngl GLSL 4.1        progress bar with timer
                          │
                          ▼
              FFmpeg ──► 1080×1920 H.264 + AAC story video
```

The API is fully asynchronous: `POST /generate` returns a task id immediately, a worker renders in the background, the client polls the task until it's `completed` and downloads the result.

## Quick start

Requirements: Python 3.12+, FFmpeg in `PATH`, OpenGL 4.1 for the GPU templates (the two 2D templates run anywhere).

```bash
git clone https://github.com/mcqx4/musicviz.git
cd musicviz
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Swagger UI: http://localhost:8000/docs

Or with Docker:

```bash
docker compose up --build
```

## API

### `POST /api/v1/generate` — `multipart/form-data`

| Field | Type | Required | Description |
| --- | --- | :---: | --- |
| `audio_file` | file | yes | MP3, WAV, FLAC, OGG, M4A |
| `cover_image` | file | yes | JPG, PNG, WebP |
| `track_name` / `artist_name` | string | yes | Shown on the video |
| `genre` | string | no | Shown under the artist |
| `start_time` / `duration` | float | no | Clip window (default: 0 / 30 s) |
| `fps` | int | no | Default 30 |
| `color_accent` | hex | no | Defaults to the dominant cover color (k-means) |
| `template` | string | no | One of the six templates above (default `ball_pit`) |

Returns `202` with `task_id` and `poll_url`.

### `GET /api/v1/tasks/{task_id}`

`pending → processing → completed / failed`, with `progress`, and on success a `download_url`, file size, duration and resolution.

### `GET /api/v1/download/{filename}` · `GET /health`

<details>
<summary><b>curl / Python example</b></summary>

```bash
curl -X POST http://localhost:8000/api/v1/generate \
  -F "audio_file=@my_track.mp3" -F "cover_image=@cover.jpg" \
  -F "track_name=My Song" -F "artist_name=My Artist" \
  -F "genre=Pop" -F "duration=30" -F "template=shader_fractal"

curl http://localhost:8000/api/v1/tasks/TASK_ID
curl -O http://localhost:8000/api/v1/download/TASK_ID.mp4
```

```python
import requests, time

with open("track.mp3", "rb") as audio, open("cover.jpg", "rb") as cover:
    r = requests.post("http://localhost:8000/api/v1/generate",
        files={"audio_file": audio, "cover_image": cover},
        data={"track_name": "My Song", "artist_name": "My Artist",
              "duration": 30, "template": "shader_synth"})
task_id = r.json()["task_id"]

while True:
    s = requests.get(f"http://localhost:8000/api/v1/tasks/{task_id}").json()
    if s["status"] in ("completed", "failed"):
        break
    time.sleep(1)

if s["status"] == "completed":
    open("output.mp4", "wb").write(
        requests.get(f"http://localhost:8000{s['result']['download_url']}").content)
```
</details>

## Project structure

```
app/
├── main.py                    # FastAPI app
├── config.py                  # Settings (env prefix MUSICVIZ_)
├── routers/video.py           # API endpoints
├── models/schemas.py          # Pydantic models
├── services/
│   ├── audio_analyzer.py      # FFT spectrum, beat detection, envelopes
│   ├── base_renderer.py       # Shared frame furniture: cover, text, logo, progress bar
│   ├── template_registry.py   # Template discovery
│   ├── templates/             # 6 visual engines (2 × Pillow, 4 × moderngl/GLSL)
│   ├── video_pipeline.py      # Orchestrates analyze → render → assemble
│   ├── video_assembler.py     # FFmpeg mux (H.264 + AAC)
│   └── task_manager.py        # Async task queue + status
└── utils/                     # color (k-means), image, text helpers
assets/                        # Inter fonts (OFL), MusicViz logo, Nyan Cat sprite
demo/generate_demos.py         # Renders a showcase video per template
demo/showcase/                 # 6 ready demo clips with sound (click the previews above)
```

## Rendering the demo reel

```bash
python demo/generate_demos.py     # writes one 15s video per template to demo/output/
```

## Author

Built by [Artem Protasov](https://art-proto.com) — Head of AI · AI Architect · Founder. More projects on the [profile](https://github.com/mcqx4).

## License

Original code — [MIT](LICENSE). Adapted shaders and bundled assets — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

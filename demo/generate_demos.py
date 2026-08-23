"""
MusicViz — Demo Video Generator (showcase videos — one per template)
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.video_pipeline import generate_video

DEMO_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DEMO_DIR / "output"

_AUDIO = str(DEMO_DIR / "tracks" / "pop_dance.wav")
_COVER = str(DEMO_DIR / "covers" / "pop_pink.jpg")

TEMPLATES = ["ball_pit", "starry_sky", "shader_blob", "shader_fractal",
             "shader_synth", "shader_inversion"]

DEMOS = [
    {
        "audio": _AUDIO,
        "cover": _COVER,
        "track_name": "Pop Dance",
        "artist_name": "MusicViz Demo",
        "genre": "Pop",
        "duration": 15.0,
        "template": tpl,
    }
    for tpl in TEMPLATES
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    branding_logo = str(
        Path(__file__).resolve().parent.parent / "assets" / "branding" / "logo.png"
    )

    print(f"Generating {len(DEMOS)} demo videos...\n")

    for i, demo in enumerate(DEMOS, 1):
        tpl = demo["template"]
        output_path = str(OUTPUT_DIR / f"demo_{i}_{tpl}.mp4")
        print(f"[{i}/{len(DEMOS)}] {demo['track_name']} by {demo['artist_name']} "
              f"({demo['genre']}) — template: {tpl}")

        start = time.time()

        def progress_cb(p, idx=i):
            print(f"  Progress: {p}%", end="\r")

        generate_video(
            audio_path=demo["audio"],
            cover_path=demo["cover"],
            track_name=demo["track_name"],
            artist_name=demo["artist_name"],
            output_path=output_path,
            genre=demo["genre"],
            start_time=demo.get("start_time", 0.0),
            duration=demo["duration"],
            fps=30,
            color_accent="",
            template=tpl,
            branding_logo_path=branding_logo,
            on_progress=progress_cb,
        )

        elapsed = time.time() - start
        size_mb = Path(output_path).stat().st_size / (1024 * 1024)
        print(f"  Done: {output_path} ({size_mb:.1f} MB, {elapsed:.1f}s)")

    print(f"\nAll {len(DEMOS)} demo videos generated in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

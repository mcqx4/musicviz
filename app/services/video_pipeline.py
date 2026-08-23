"""
MusicViz — Video Generation Pipeline Orchestrator
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
import logging
import tempfile
from pathlib import Path

from PIL import Image

from app.config import settings
from app.services.audio_analyzer import analyze_audio, get_audio_duration
from app.services.template_registry import get_renderer_class
from app.services.video_assembler import VideoAssembler, extract_audio_clip
from app.utils.color_utils import get_color_palette, rgb_to_hex

logger = logging.getLogger(__name__)


def generate_video(
    audio_path: str,
    cover_path: str,
    track_name: str,
    artist_name: str,
    output_path: str,
    genre: str | None = None,
    start_time: float = 0.0,
    duration: float | None = None,
    fps: int = settings.default_fps,
    color_accent: str = settings.default_accent_color,
    branding_logo_path: str | None = None,
    template: str = "ball_pit",
    branding_text: str = "MusicViz",
    on_progress: callable = None,
) -> Path:
    """
    Full video generation pipeline.

    1. Resolve duration and clip boundaries
    2. Analyze audio frequencies
    3. Prepare visual assets
    4. Render frames and pipe to FFmpeg
    5. Return path to output MP4
    """
    # Step 1: Resolve clip boundaries
    total_audio_duration = get_audio_duration(audio_path)
    if duration is None:
        duration = min(settings.default_duration, total_audio_duration - start_time)
    duration = min(duration, total_audio_duration - start_time)
    duration = max(1.0, duration)

    logger.info(
        f"Generating video: {track_name} by {artist_name}, "
        f"{start_time:.1f}s - {start_time + duration:.1f}s ({duration:.1f}s), "
        f"{fps}fps, template={template}"
    )

    total_frames = int(duration * fps)

    # Step 2: Analyze audio
    logger.info("Analyzing audio frequencies...")
    if on_progress:
        on_progress(5)

    bar_heights_per_frame, bass_energy_per_frame, beats_per_frame = analyze_audio(
        audio_path=audio_path,
        sr=settings.sample_rate,
        fps=fps,
        num_bars=settings.num_bars,
        fft_size=settings.fft_size,
        offset=start_time,
        duration=duration,
    )

    # Pad or trim to match total_frames
    while len(bar_heights_per_frame) < total_frames:
        bar_heights_per_frame.append([0.0] * settings.num_bars)
    bar_heights_per_frame = bar_heights_per_frame[:total_frames]

    while len(bass_energy_per_frame) < total_frames:
        bass_energy_per_frame.append(0.0)
    bass_energy_per_frame = bass_energy_per_frame[:total_frames]

    while len(beats_per_frame) < total_frames:
        beats_per_frame.append(0.0)
    beats_per_frame = beats_per_frame[:total_frames]

    if on_progress:
        on_progress(20)

    # Step 3: Prepare visual assets
    logger.info("Preparing visual assets...")
    cover_image = Image.open(cover_path)

    # Extract color palette from cover and resolve accent color
    user_accent = color_accent if color_accent.strip() else None
    accent_rgb, palette = get_color_palette(cover_image, user_accent=user_accent)
    resolved_accent = rgb_to_hex(*accent_rgb)
    logger.info(f"Color palette: accent={resolved_accent}, palette={palette}")

    branding_logo = None
    if branding_logo_path and Path(branding_logo_path).exists():
        branding_logo = Image.open(branding_logo_path).convert("RGBA")

    RendererClass = get_renderer_class(template)
    logger.info(f"Using template: {template} ({RendererClass.__name__})")

    renderer = RendererClass(
        cover_image=cover_image,
        track_name=track_name,
        artist_name=artist_name,
        genre=genre,
        accent_color=resolved_accent,
        total_duration=duration,
        fps=fps,
        palette=palette,
        branding_logo=branding_logo,
        branding_text=branding_text,
    )

    if on_progress:
        on_progress(30)

    # Step 4: Extract audio clip and start FFmpeg
    logger.info("Starting video assembly...")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_audio:
        temp_audio_path = tmp_audio.name

    extract_audio_clip(
        input_path=audio_path,
        output_path=temp_audio_path,
        start_time=start_time,
        duration=duration,
    )

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    assembler = VideoAssembler(
        output_path=output_path,
        audio_path=temp_audio_path,
        fps=fps,
    )

    # Step 5: Render frames
    try:
        for i in range(total_frames):
            frame_bytes = renderer.render_frame(
                i, bar_heights_per_frame[i],
                bass_energy_per_frame[i], beats_per_frame[i],
            )
            assembler.write_frame(frame_bytes)

            if on_progress and i % (fps * 2) == 0:  # Update every 2 seconds
                progress = 30 + int(60 * (i / total_frames))
                on_progress(progress)

        result_path = assembler.finalize()
    except Exception:
        # Kill FFmpeg on error
        if assembler.process.poll() is None:
            assembler.process.kill()
        raise
    finally:
        # Cleanup temp audio
        Path(temp_audio_path).unlink(missing_ok=True)

    if on_progress:
        on_progress(100)

    logger.info(f"Video generated: {result_path}")
    return result_path

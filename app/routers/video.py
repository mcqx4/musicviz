"""
MusicViz — Video Generation API Router
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
import asyncio
import logging
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.models.schemas import (
    GenerateResponse,
    TaskResponse,
    TaskStatus,
    VideoResult,
)
from app.services.task_manager import task_manager
from app.services.template_registry import available_templates
from app.services.video_pipeline import generate_video

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["video"])

ALLOWED_AUDIO = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
ALLOWED_IMAGE = {".jpg", ".jpeg", ".png", ".webp"}


def _validate_extension(filename: str, allowed: set, label: str):
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported {label} format '{ext}'. Allowed: {', '.join(sorted(allowed))}",
        )


@router.post("/generate", response_model=GenerateResponse, status_code=202)
async def create_video(
    audio_file: UploadFile = File(..., description="Audio file (MP3, WAV, FLAC, OGG)"),
    cover_image: UploadFile = File(..., description="Cover art (JPG, PNG, WebP)"),
    track_name: str = Form(..., description="Track title"),
    artist_name: str = Form(..., description="Artist name"),
    genre: str = Form(None, description="Genre label"),
    start_time: float = Form(0.0, description="Start offset in seconds"),
    duration: float = Form(None, description="Duration in seconds (default 30)"),
    fps: int = Form(30, description="Frames per second"),
    color_accent: str = Form("", description="Accent color (hex). Leave empty for auto-detection from cover."),
    template: str = Form("ball_pit", description="Visual template: ball_pit, starry_sky, shader_blob, shader_fractal, shader_synth, shader_inversion"),
):
    """
    Submit a track for video generation.
    Returns a task ID for polling progress.
    """
    # Validate file types
    _validate_extension(audio_file.filename, ALLOWED_AUDIO, "audio")
    _validate_extension(cover_image.filename, ALLOWED_IMAGE, "image")

    # Validate params
    if fps < 15 or fps > 60:
        raise HTTPException(422, "FPS must be between 15 and 60")
    if start_time < 0:
        raise HTTPException(422, "start_time must be >= 0")
    if duration is not None and duration <= 0:
        raise HTTPException(422, "duration must be > 0")
    if duration is not None and duration > settings.max_duration:
        raise HTTPException(422, f"duration must be <= {settings.max_duration}s")

    valid_templates = available_templates()
    if template not in valid_templates:
        raise HTTPException(422, f"Unknown template '{template}'. Available: {', '.join(valid_templates)}")

    # Create task
    task = task_manager.create_task()

    # Save uploaded files to temp dir
    task_dir = settings.output_dir / task.task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    audio_ext = Path(audio_file.filename).suffix
    audio_path = task_dir / f"input_audio{audio_ext}"
    cover_ext = Path(cover_image.filename).suffix
    cover_path = task_dir / f"input_cover{cover_ext}"

    with open(audio_path, "wb") as f:
        shutil.copyfileobj(audio_file.file, f)
    with open(cover_path, "wb") as f:
        shutil.copyfileobj(cover_image.file, f)

    output_path = str(task_dir / f"{task.task_id}.mp4")

    # Launch generation in background
    asyncio.get_event_loop().run_in_executor(
        None,
        _run_generation,
        task.task_id,
        str(audio_path),
        str(cover_path),
        track_name,
        artist_name,
        genre,
        start_time,
        duration,
        fps,
        color_accent,
        template,
        output_path,
    )

    return GenerateResponse(
        task_id=task.task_id,
        status=TaskStatus.PENDING,
        message="Video generation started",
        poll_url=f"/api/v1/tasks/{task.task_id}",
    )


def _run_generation(
    task_id: str,
    audio_path: str,
    cover_path: str,
    track_name: str,
    artist_name: str,
    genre: str | None,
    start_time: float,
    duration: float | None,
    fps: int,
    color_accent: str,
    template: str,
    output_path: str,
):
    """Run video generation synchronously (called from executor)."""
    try:
        def on_progress(progress: int):
            task_manager.update_progress(task_id, progress)

        branding_logo_path = str(settings.branding_dir / "logo.png")

        result_path = generate_video(
            audio_path=audio_path,
            cover_path=cover_path,
            track_name=track_name,
            artist_name=artist_name,
            output_path=output_path,
            genre=genre,
            start_time=start_time,
            duration=duration,
            fps=fps,
            color_accent=color_accent,
            template=template,
            branding_logo_path=branding_logo_path,
            on_progress=on_progress,
        )

        file_size_mb = round(result_path.stat().st_size / (1024 * 1024), 2)
        actual_duration = duration or 30.0

        task_manager.complete_task(
            task_id,
            VideoResult(
                download_url=f"/api/v1/download/{task_id}.mp4",
                file_size_mb=file_size_mb,
                duration_seconds=actual_duration,
                resolution=f"{settings.video_width}x{settings.video_height}",
            ),
        )

        # Cleanup input files
        Path(audio_path).unlink(missing_ok=True)
        Path(cover_path).unlink(missing_ok=True)

    except Exception as e:
        logger.exception(f"Video generation failed for task {task_id}")
        task_manager.fail_task(task_id, str(e))


@router.get("/templates")
async def get_templates():
    """Return list of available visual templates."""
    return {"templates": available_templates()}


@router.get("/tasks/{task_id}", response_model=TaskResponse)
async def get_task_status(task_id: str):
    """Get the status of a video generation task."""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    return task.to_response()


@router.get("/download/{filename}")
async def download_video(filename: str):
    """Download a generated video file."""
    # Extract task_id from filename
    task_id = filename.replace(".mp4", "")
    file_path = settings.output_dir / task_id / filename

    if not file_path.exists():
        raise HTTPException(404, "File not found")

    return FileResponse(
        path=str(file_path),
        media_type="video/mp4",
        filename=filename,
    )

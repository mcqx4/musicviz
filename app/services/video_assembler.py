"""
MusicViz — Video Assembler (FFmpeg Pipeline)
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
import subprocess
from pathlib import Path

from app.config import settings


class VideoAssembler:
    """
    Pipes raw RGB frames to FFmpeg along with an audio track
    to produce a final MP4 video.
    """

    def __init__(
        self,
        output_path: str,
        audio_path: str,
        width: int = settings.video_width,
        height: int = settings.video_height,
        fps: int = settings.default_fps,
    ):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_size = width * height * 3  # RGB24

        cmd = [
            settings.ffmpeg_path, "-y",
            # Raw video input from pipe
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "pipe:0",
            # Audio input
            "-i", audio_path,
            # Video encoding
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            # Audio encoding
            "-c:a", "aac",
            "-b:a", "192k",
            # Duration control
            "-shortest",
            # Fast start for streaming
            "-movflags", "+faststart",
            output_path,
        ]

        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_frame(self, frame_bytes: bytes):
        """Write a single raw RGB frame to FFmpeg."""
        if len(frame_bytes) != self.frame_size:
            raise ValueError(
                f"Frame size mismatch: expected {self.frame_size}, "
                f"got {len(frame_bytes)}"
            )
        try:
            self.process.stdin.write(frame_bytes)
        except BrokenPipeError:
            stderr = self.process.stderr.read().decode(errors="replace")
            raise RuntimeError(f"FFmpeg pipe broken: {stderr}")

    def finalize(self) -> Path:
        """Close pipe and wait for FFmpeg to finish encoding."""
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass

        # Read stderr and wait (avoid communicate() which may flush closed stdin)
        stderr = self.process.stderr.read()
        self.process.wait()

        if self.process.returncode != 0:
            error_msg = stderr.decode(errors="replace")
            raise RuntimeError(f"FFmpeg encoding failed: {error_msg}")

        output = Path(self.output_path)
        if not output.exists():
            raise RuntimeError("FFmpeg produced no output file")

        return output


def extract_audio_clip(
    input_path: str,
    output_path: str,
    start_time: float = 0.0,
    duration: float | None = None,
) -> str:
    """Extract a clip from the audio file as WAV for FFmpeg input."""
    cmd = [
        settings.ffmpeg_path, "-y",
        "-i", input_path,
        "-ss", str(start_time),
    ]
    if duration is not None:
        cmd.extend(["-t", str(duration)])
    cmd.extend([
        "-ar", "44100",
        "-ac", "2",
        output_path,
    ])

    result = subprocess.run(
        cmd, capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {result.stderr}")

    return output_path

"""
MusicViz — Configuration
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "MusicViz"
    app_version: str = "1.0.0"

    # Paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    output_dir: Path = base_dir / "output"
    assets_dir: Path = base_dir / "assets"
    fonts_dir: Path = base_dir / "assets" / "fonts"
    branding_dir: Path = base_dir / "assets" / "branding"

    # Video defaults
    video_width: int = 1080
    video_height: int = 1920
    default_fps: int = 30
    default_duration: float = 30.0
    max_duration: float = 300.0

    # Audio
    sample_rate: int = 22050
    num_bars: int = 48
    fft_size: int = 2048

    # Equalizer colors
    default_accent_color: str = "#8B5CF6"

    # Limits
    max_file_size_mb: int = 50
    max_concurrent_tasks: int = 3

    # FFmpeg
    ffmpeg_path: str = "ffmpeg"

    class Config:
        env_prefix = "MUSICVIZ_"


settings = Settings()

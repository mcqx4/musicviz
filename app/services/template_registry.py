"""
MusicViz — Template Registry
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.services.base_renderer import BaseFrameRenderer


def _lazy_load():
    """Import all template classes (called once on first access)."""
    from app.services.templates.ball_pit import BallPitRenderer
    from app.services.templates.starry_sky import StarrySkyRenderer
    from app.services.templates.shader_blob import ShaderBlobRenderer
    from app.services.templates.shader_fractal import ShaderFractalRenderer
    from app.services.templates.shader_synth import ShaderSynthRenderer
    from app.services.templates.shader_inversion import ShaderInversionRenderer

    return {
        "ball_pit": BallPitRenderer,
        "starry_sky": StarrySkyRenderer,
        "shader_blob": ShaderBlobRenderer,
        "shader_fractal": ShaderFractalRenderer,
        "shader_synth": ShaderSynthRenderer,
        "shader_inversion": ShaderInversionRenderer,
    }


_registry: dict[str, type[BaseFrameRenderer]] | None = None


def _ensure_loaded():
    global _registry
    if _registry is None:
        _registry = _lazy_load()


def get_renderer_class(name: str) -> type[BaseFrameRenderer]:
    """Return the renderer class for the given template name."""
    _ensure_loaded()
    if name not in _registry:
        available = ", ".join(sorted(_registry.keys()))
        raise ValueError(f"Unknown template '{name}'. Available: {available}")
    return _registry[name]


def available_templates() -> list[str]:
    """Return list of all registered template names."""
    _ensure_loaded()
    return sorted(_registry.keys())

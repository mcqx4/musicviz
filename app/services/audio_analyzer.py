"""
MusicViz — Audio Spectrum Analyzer
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import hann

from app.config import settings


def analyze_audio(
    audio_path: str,
    sr: int = settings.sample_rate,
    fps: int = settings.default_fps,
    num_bars: int = settings.num_bars,
    fft_size: int = settings.fft_size,
    offset: float = 0.0,
    duration: float | None = None,
) -> tuple[list[list[float]], list[float], list[float]]:
    """
    Analyze audio file and return per-frame equalizer data.

    Returns (bar_heights, bass_energy, beats):
    - bar_heights: per-frame list of `num_bars` float values in [0, 1]
    - bass_energy: per-frame bass energy [0, 1]
    - beats: per-frame beat strength [0, 1] (0 = no beat)
    """
    import librosa

    y, actual_sr = librosa.load(
        audio_path, sr=sr, offset=offset, duration=duration, mono=True
    )

    if len(y) == 0:
        return []

    hop_length = sr // fps
    window = hann(fft_size)
    num_frames = len(y) // hop_length

    # Logarithmic frequency bin edges (20 Hz to 16 kHz)
    freq_bin_edges = np.logspace(np.log10(20), np.log10(16000), num_bars + 1)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sr)

    # Precompute bin masks for each bar
    bin_masks = []
    for b in range(num_bars):
        mask = (freqs >= freq_bin_edges[b]) & (freqs < freq_bin_edges[b + 1])
        bin_masks.append(mask)

    all_magnitudes = np.zeros((num_frames, num_bars), dtype=np.float64)

    for i in range(num_frames):
        start = i * hop_length
        end = start + fft_size

        if end > len(y):
            chunk = np.zeros(fft_size)
            available = len(y) - start
            if available > 0:
                chunk[:available] = y[start : start + available]
        else:
            chunk = y[start:end]

        spectrum = np.abs(rfft(chunk * window))

        for b in range(num_bars):
            if np.any(bin_masks[b]):
                all_magnitudes[i, b] = np.mean(spectrum[bin_masks[b]])

    # Convert to dB scale for perceptual accuracy
    all_magnitudes = np.maximum(all_magnitudes, 1e-10)
    all_magnitudes = 20.0 * np.log10(all_magnitudes)

    # Normalize to [0, 1]
    global_min = all_magnitudes.min()
    global_max = all_magnitudes.max()
    if global_max > global_min:
        all_magnitudes = (all_magnitudes - global_min) / (global_max - global_min)
    else:
        all_magnitudes = np.zeros_like(all_magnitudes)

    # Temporal smoothing with exponential decay
    decay = 0.82
    smoothed = np.zeros_like(all_magnitudes)
    smoothed[0] = all_magnitudes[0]
    for i in range(1, len(smoothed)):
        smoothed[i] = np.maximum(all_magnitudes[i], smoothed[i - 1] * decay)

    # Compute bass energy per frame (average of first 6 bars = sub-bass + bass)
    bass_bars = 6
    bass_energy = smoothed[:, :bass_bars].mean(axis=1)

    # Beat detection — combine beat_track (rhythm) + onset peaks (transients)
    import librosa
    from scipy.signal import find_peaks

    onset_env = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=hop_length
    )

    # Method 1: librosa beat tracker — finds rhythmic beats
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length,
        tightness=100,
    )

    # Method 2: onset peaks — finds strong transients
    min_beat_distance = max(10, int(fps * 0.35))
    peak_indices, _ = find_peaks(
        onset_env,
        height=np.percentile(onset_env, 75),
        distance=min_beat_distance,
        prominence=np.std(onset_env) * 0.6,
    )

    # Merge both: union of beat_track beats and onset peaks
    all_beat_indices = set()
    for idx in beat_frames:
        if idx < num_frames:
            all_beat_indices.add(int(idx))
    for idx in peak_indices:
        if idx < num_frames:
            # Only add onset peak if not too close to an existing beat
            too_close = any(abs(idx - b) < 4 for b in all_beat_indices)
            if not too_close:
                all_beat_indices.add(int(idx))

    # Build sparse beat array with onset_env intensity
    beats = np.zeros(num_frames, dtype=np.float64)
    onset_max = onset_env.max() if len(onset_env) > 0 else 1.0
    if onset_max > 0:
        for idx in all_beat_indices:
            env_idx = min(idx, len(onset_env) - 1)
            beats[idx] = onset_env[env_idx] / onset_max

    # Scale: remap so weakest beat starts at 0.3
    nonzero = beats[beats > 0]
    if len(nonzero) > 0:
        bmin = nonzero.min()
        bmax = nonzero.max()
        if bmax > bmin:
            beats = np.where(
                beats > 0,
                0.3 + 0.7 * (beats - bmin) / (bmax - bmin),
                0.0,
            )
        else:
            beats = np.where(beats > 0, 0.8, 0.0)

    return smoothed.tolist(), bass_energy.tolist(), beats.tolist()


def get_audio_duration(audio_path: str) -> float:
    """Get total duration of an audio file in seconds."""
    import librosa

    return librosa.get_duration(path=audio_path)

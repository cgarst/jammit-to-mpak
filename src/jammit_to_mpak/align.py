"""Finds where one performance sits on another recording's timeline.

The model is a straight line: a moment at `t` seconds in the source is at `offset + t * (1 + drift)` in the reference.
`offset` is how much later the song starts in the reference. `drift` is a speed difference: two transfers of one tape
rarely run at exactly the same speed, and a few hundred parts per million is a tenth of a second by the end of a song.

The two need not be the same mix, so the search compares onsets (where energy rises in each frequency band), which
survive remixing and mastering, and not the waveforms.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import AudioError, _need

ANALYSIS_RATE = 8000          # sample rate of the analysis
_HOP = 8             # 1 ms at ANALYSIS_RATE
_FRAMES_PER_S = ANALYSIS_RATE // _HOP
_WINDOW_S, _STEP_S, _SEARCH_S = 20, 5, 1.0


class AlignError(RuntimeError):
    pass


@dataclass
class Alignment:
    offset: float          # seconds
    drift: float           # fraction: 500e-6 is 500 ppm
    error_ms: float        # RMS distance of the windows from the line
    worst_ms: float
    windows: int           # windows that agree with the line
    total: int             # windows measured
    match: float           # median normalised correlation of the onsets, 0 to 1

    def to_source(self, t: float) -> float:
        """A time on the reference's timeline, on the source's."""
        return (t - self.offset) / (1 + self.drift)


def decode(path: Path) -> np.ndarray:
    """The audio of a file as mono float32 at the analysis rate."""
    run = subprocess.run([_need("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
                          "-ar", str(ANALYSIS_RATE), "-f", "f32le", "-"], capture_output=True)
    if run.returncode != 0:
        raise AudioError(f"ffmpeg could not decode {path.name}: {run.stderr.decode(errors='replace').strip()[-300:]}")
    return np.frombuffer(run.stdout, np.float32)


def onsets(mono: np.ndarray) -> np.ndarray:
    """Onset strength each millisecond of a mono signal at ANALYSIS_RATE: the rise of the log spectrum, less its local mean."""
    size = 256
    padded = np.pad(mono.astype(np.float64), (size // 2, size // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::_HOP]
    window = np.hanning(size)
    out = np.zeros(len(frames))
    previous = None
    for i in range(0, len(frames), 20000):
        spectrum = np.log1p(10 * np.abs(np.fft.rfft(frames[i:i + 20000] * window)))
        rise = np.diff(spectrum, axis=0, prepend=spectrum[:1] if previous is None else previous)
        previous = spectrum[-1:]
        out[i:i + len(spectrum)] = np.maximum(rise, 0).sum(axis=1)
    return out - np.convolve(out, np.ones(200) / 200, "same")


def _correlate(long: np.ndarray, short: np.ndarray) -> np.ndarray:
    """`c[k] = sum(long[k:k + len(short)] * short)` for every k at which `short` lies inside `long`."""
    n = 1 << int(np.ceil(np.log2(len(long) + len(short))))
    c = np.fft.irfft(np.fft.rfft(long, n) * np.conj(np.fft.rfft(short, n)), n)
    return c[:len(long) - len(short) + 1]


def _coarse_lag(ref: np.ndarray, src: np.ndarray) -> int:
    """The lag (in frames) at which `ref[t + lag]` best matches `src[t]`, over the whole of both."""
    n = 1 << int(np.ceil(np.log2(len(ref) + len(src))))
    c = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(src, n)), n)
    i = int(np.argmax(c))
    return i if i < len(ref) else i - n


def _window_lags(ref: np.ndarray, src: np.ndarray, lag: int) -> np.ndarray:
    """Rows of (time in the source, lag there, correlation), in seconds, for windows along the song."""
    size, step, search = _WINDOW_S * _FRAMES_PER_S, _STEP_S * _FRAMES_PER_S, int(_SEARCH_S * _FRAMES_PER_S)
    rows = []
    for t in range(0, len(src) - size + 1, step):
        low = t + lag - search
        if low < 0 or low + size + 2 * search > len(ref):
            continue
        near, piece = ref[low:low + size + 2 * search], src[t:t + size]
        energy = np.concatenate([[0.0], np.cumsum(near ** 2)])
        norm = np.sqrt((energy[size:] - energy[:-size]) * (piece @ piece))
        if not piece.any():
            continue
        r = _correlate(near, piece) / np.maximum(norm, 1e-12)
        i = int(np.argmax(r))
        fine = 0.0
        if 0 < i < len(r) - 1:
            a, b, c = r[i - 1:i + 2]
            if a - 2 * b + c < 0:
                fine = 0.5 * (a - c) / (a - 2 * b + c)
        rows.append(((t + size / 2) / _FRAMES_PER_S, (lag - search + i + fine) / _FRAMES_PER_S, r[i]))
    return np.array(rows)


def _fit_line(rows: np.ndarray) -> tuple[float, float, np.ndarray]:
    """(offset, drift, inliers) of `lag = offset + drift * t`, ignoring the windows that matched somewhere else."""
    t, lag, weight = rows[:, 0], rows[:, 1], np.maximum(rows[:, 2], 1e-3)
    rng = np.random.default_rng(0)
    best_score, inliers = -1.0, None
    for _ in range(2000):
        i, j = rng.choice(len(rows), 2, replace=False)
        if abs(t[i] - t[j]) < 20:
            continue
        slope = (lag[j] - lag[i]) / (t[j] - t[i])
        if abs(slope) > 0.01:
            continue
        near = np.abs(lag - lag[i] - slope * (t - t[i])) < 0.015
        score = weight[near].sum()
        if score > best_score:
            best_score, inliers = score, near
    if inliers is None or inliers.sum() < 3:
        raise AlignError("the audio could not be matched: no consistent position along the song")
    drift, offset = np.polyfit(t[inliers], lag[inliers], 1, w=weight[inliers])
    return float(offset), float(drift), inliers


def find_alignment(reference: np.ndarray, source: np.ndarray) -> Alignment:
    """Where `source` sits on the timeline of `reference`. Both are as `decode` returns them."""
    if min(len(reference), len(source)) < 45 * ANALYSIS_RATE:
        raise AlignError("both recordings must be at least 45 seconds long to be aligned")
    ref, src = onsets(reference), onsets(source)
    rows = _window_lags(ref, src, _coarse_lag(ref, src))
    if len(rows) < 4:
        raise AlignError("the recordings overlap too little to be aligned")
    offset, drift, inliers = _fit_line(rows)
    error = (rows[:, 1] - offset - drift * rows[:, 0])[inliers] * 1000
    match = float(np.median(rows[inliers, 2]))
    # Unrelated audio still has a best position in each window; it is weak, and the windows disagree.
    if inliers.sum() < 0.5 * len(rows) or match < 0.15:
        raise AlignError(f"the audio does not match: only {inliers.sum()} of {len(rows)} windows agree "
                         f"(correlation {match:.2f}). Is it the same performance? A different edit or a live "
                         "version cannot be aligned")
    return Alignment(offset, drift, float(np.sqrt(np.mean(error ** 2))), float(np.abs(error).max()),
                     int(inliers.sum()), len(rows), match)

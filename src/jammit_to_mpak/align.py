"""Finds where one performance sits on another recording's timeline.

A moment at `t` seconds in the source is at `offset + t * (1 + drift)` in the reference. `offset` is how much later the
song starts in the reference. `drift` is a speed difference: two transfers of one tape rarely run at exactly the same
speed. It is often a few tenths of a percent and can be a few percent, so the search first tries a range of speeds:
at the wrong one the two do not seem to be the same audio at all. Where no single speed fits the whole song, the delay
between the two is followed along it instead, and `Alignment.knots` holds that curve. A curve changes slowly, so where
one recording has a little more or less in it than the other (an edit), it is wrong for a stretch around that place;
there it is replaced by the straight lines on both sides, with a sudden jump between them. An edit near an end of the
song leaves too little beyond it for that: where one speed holds on both sides, two straight lines with a jump between
them are fitted instead.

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

_SPEEDS = np.arange(0.92, 1.0801, 0.0002)  # reference seconds per source second that are tried
_PARTS = 4              # the speeds are also tried on each quarter of the source: a speed that varies blurs the whole
_STARTS = 4             # the most positions that are looked at closely
_FIT_S = 0.025          # a window this close to the alignment agrees with it
_LINE_ENOUGH = 0.95     # of the windows: a straight line that this many agree with needs no curve
_ENOUGH = 0.85          # of the windows, below which the audio does not match
_MIN_MATCH = 0.15       # median correlation, likewise
_COVER = 0.75           # of the windows that the shorter recording holds: a few that agree in a sliver say nothing
# following a delay that varies
_TRACK_RATE = 250       # onset frames per second
_TRACK_WINDOW_S, _TRACK_STEP_S = 15, 5
_TRACK_SEARCH_S = 6.0   # either side of the straight line that the search starts from
_TRACK_SPEEDS = np.arange(-0.008, 0.00801, 0.002)  # local speeds around the starting one
_TRACK_SLOPE = 0.01     # the most the delay changes, per second of the source
_SMOOTH_S = 20          # half the width of the stretch that each point of the curve is fitted over
# a jump in the delay
_SIDE_S = 30            # of the curve on each side of the stretch that does not fit, which a line is fitted to
_MARGINS_S = (10, 25)   # between that stretch and the sides, tried in turn: the curve is wrong for some way beyond it
_SHORT_S = 6            # the windows that the sides and the place of the jump are measured with
_SIDE_RMS_S = 0.01      # a side that is further than this from a straight line is not one
_LEAST_JUMP_S = 0.05
_LEAST_SIDE = 4         # windows on each side of a jump between two straight lines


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
    knots: tuple[np.ndarray, np.ndarray] | None = None  # (source times, reference times) when the speed varies
    speeds: tuple[float, float] = (0.0, 0.0)            # with knots: the least and the greatest drift along the song
    unfit: tuple[tuple[float, float], ...] = ()         # stretches of the source that do not fit, in seconds
    jumps: tuple[tuple[float, float], ...] = ()         # (source time, change of the delay) where the delay jumps

    def to_source(self, t: float) -> float:
        """A time on the reference's timeline, on the source's."""
        if self.knots is None:
            return (t - self.offset) / (1 + self.drift)
        source, reference = self.knots
        return float(np.interp(t, reference, source))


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


def _smoothed(onset: np.ndarray, sigma_ms: float, rate: int) -> np.ndarray:
    """Onsets blurred by `sigma_ms` and thinned to `rate` frames per second."""
    reach = int(3 * sigma_ms)
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma_ms) ** 2)
    return np.convolve(onset, kernel / kernel.sum(), "same")[::_FRAMES_PER_S // rate]


def _stretch(x: np.ndarray, speed: float) -> np.ndarray:
    """`x` made `speed` times as long."""
    return np.interp(np.arange(int(len(x) * speed)) / speed, np.arange(len(x)), x).astype(x.dtype)


def _starts(ref: np.ndarray, src: np.ndarray) -> list[tuple[float, float]]:
    """Likely (speed, lag in seconds): `ref[lag + t * speed]` is `src[t]`. Takes onsets. Best first."""
    rate = 100
    long, short = _smoothed(ref, 12, rate), _smoothed(src, 12, rate)
    long = long - long.mean()
    n = 1 << int(np.ceil(np.log2(len(long) + len(short) * _SPEEDS[-1] + 1)))
    spectrum = np.fft.rfft(long, n)
    energy = np.concatenate([[0.0], np.cumsum(long ** 2)])
    size = len(short) // _PARTS
    pieces = [(0, short)] + [(i * size, short[i * size:(i + 1) * size]) for i in range(_PARTS)]
    found = []  # (score, speed, lag)
    for first, piece in pieces:
        best = (0.0, 1.0, 0.0)
        for speed in _SPEEDS:
            s = _stretch(piece, speed)
            s = s - s.mean()
            c = np.fft.irfft(spectrum * np.conj(np.fft.rfft(s, n)), n)
            i = int(np.argmax(c))
            at = i if i < len(long) else i - n  # where the piece starts in the reference, in frames
            low, high = max(at, 0), min(len(long), at + len(s))
            overlap = s[low - at:high - at]
            norm = np.sqrt((overlap @ overlap) * (energy[high] - energy[low])) if high > low else 0.0
            # a sliver of overlap can correlate well by chance
            if norm > 0 and high - low >= 0.5 * len(s) and c[i] / norm > best[0]:
                best = (float(c[i] / norm), float(speed), (at - first * speed) / rate)
        found.append(best)
    out: list[tuple[float, float]] = []
    for score, speed, lag in sorted(found, reverse=True):
        if score > 0 and not any(abs(speed - a) < 0.001 and abs(lag - b) < 0.5 for a, b in out):
            out.append((speed, lag))
    return out[:_STARTS]


def _result(rows: np.ndarray, residual: np.ndarray, **line) -> Alignment:
    """An alignment from windows and how far each is from it, in seconds."""
    fits = np.abs(residual) <= _FIT_S
    error = residual[fits] * 1000
    return Alignment(error_ms=float(np.sqrt(np.mean(error ** 2))) if fits.any() else 0.0,
                     worst_ms=float(np.abs(error).max()) if fits.any() else 0.0,
                     windows=int(fits.sum()), total=len(rows),
                     match=float(np.median(rows[fits, 2])) if fits.any() else 0.0, **line)


def _straight(ref: np.ndarray, source: np.ndarray, speed: float, lag: float) -> tuple[Alignment, np.ndarray] | None:
    """The best straight line near a start, and its windows on the source's timeline. `ref` is onsets, `source` audio."""
    rows = _window_lags(ref, onsets(_stretch(source, speed)), round(lag * _FRAMES_PER_S))
    if len(rows) < 4:
        return None
    try:
        offset, drift, _ = _fit_line(rows)
    except AlignError:
        return None
    line = _result(rows, rows[:, 1] - offset - drift * rows[:, 0], offset=offset, drift=speed * (1 + drift) - 1)
    rows[:, 1] -= offset + drift * rows[:, 0]  # from here on, how far each window is from the line
    rows[:, 0] /= speed
    return line, rows


def _smooth_curve(at: np.ndarray, t: np.ndarray, value: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """`value` over `t`, read at `at`, each point from a straight line fitted to the stretch around it."""
    out = np.zeros(len(at))
    for i, x in enumerate(at):
        near = np.abs(t - x) <= _SMOOTH_S
        if near.sum() < 3:
            near = np.argsort(np.abs(t - x))[:3]
        out[i] = np.polyval(np.polyfit(t[near], value[near], 1, w=weight[near]), x)
    return out


def _delay_path(ref: np.ndarray, source: np.ndarray, speed: float, lag: float) -> tuple[np.ndarray, ...] | None:
    """(source times, delay there, correlation): the likeliest delay `reference time - source time` along the song, near
    a start and changing slowly. `ref` and `source` are audio."""
    rate = _TRACK_RATE
    long = _smoothed(onsets(ref), 5, rate)
    energy = np.concatenate([[0.0], np.cumsum(long ** 2)])
    speeds = speed + _TRACK_SPEEDS
    stretched = [_smoothed(onsets(_stretch(source, v)), 5, rate) for v in speeds]
    size = _TRACK_WINDOW_S * rate
    times = np.arange(_TRACK_WINDOW_S / 2, len(source) / ANALYSIS_RATE - _TRACK_WINDOW_S / 2, _TRACK_STEP_S)
    if len(times) < 4:
        return None
    reach = int(_TRACK_SEARCH_S * rate)
    grid = np.arange(-reach, reach + 1)  # delay from the straight line, in frames
    score = np.zeros((len(times), len(grid)))
    for k, t in enumerate(times):
        for v, env in zip(speeds, stretched):
            first = max(round(t * v * rate - size / 2), 0)
            piece = env[first:first + size]
            if len(piece) < size or not piece.any():
                continue
            at = round((lag + t * speed) * rate - size / 2) + grid  # where the window would start in the reference
            inside = (at >= 0) & (at + size <= len(long))
            if not inside.any():
                continue
            low, high = at[inside][0], at[inside][-1]
            norm = np.sqrt(np.maximum(energy[low + size:high + size + 1] - energy[low:high + 1], 0) * (piece @ piece))
            r = _correlate(long[low:high + size], piece) / np.maximum(norm, 1e-12)
            score[k, inside] = np.maximum(score[k, inside], r)
    # the path with the greatest total correlation whose delay moves little from one window to the next
    jump = int(_TRACK_SLOPE * _TRACK_STEP_S * rate)
    moves = np.arange(-jump, jump + 1)
    total, back = score[0].copy(), np.zeros(score.shape, int)
    for k in range(1, len(times)):
        options = np.full((len(moves), len(grid)), -np.inf)
        for i, m in enumerate(moves):
            options[i, max(m, 0):len(grid) + min(m, 0)] = total[max(-m, 0):len(grid) - max(m, 0)] - 0.002 * abs(m)
        pick = options.argmax(0)
        total, back[k] = options[pick, np.arange(len(grid))] + score[k], moves[pick]
    path = np.zeros(len(times), int)
    j = int(total.argmax())
    for k in range(len(times) - 1, -1, -1):
        path[k] = j
        j -= back[k, j]
    return times, lag + times * (speed - 1) + grid[path] / rate, score[np.arange(len(times)), path]


def _extended(times: np.ndarray, reference: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray]:
    """The knots with a point well before the source and well after it, at the speed that each end runs at."""
    ends = []
    for edge, beyond in ((times[0], -600.0), (times[-1], length + 600.0)):
        near = np.abs(times - edge) <= 30
        slope = np.polyfit(times[near], reference[near], 1)[0]
        ends.append((beyond, reference[times == edge][0] + slope * (beyond - edge)))
    return (np.concatenate([[ends[0][0]], times, [ends[1][0]]]),
            np.concatenate([[ends[0][1]], reference, [ends[1][1]]]))


def _stretches(times: np.ndarray, bad: np.ndarray) -> tuple[tuple[float, float], ...]:
    """The runs of two or more bad windows, as (first, last) window centre."""
    out, first = [], None
    for i, b in enumerate([*bad, False]):
        if b and first is None:
            first = i
        elif not b and first is not None:
            if i - first > 1:
                out.append((float(times[first]), float(times[i - 1])))
            first = None
    return tuple(out)


def _warped(source: np.ndarray, knots: tuple[np.ndarray, np.ndarray], first: float, length: float) -> np.ndarray:
    """`length` seconds of `source` as it is heard on the reference's timeline, from `first` seconds on that timeline."""
    at = first + np.arange(int(length * ANALYSIS_RATE)) / ANALYSIS_RATE
    return np.interp(np.interp(at, knots[1], knots[0]), np.arange(len(source)) / ANALYSIS_RATE, source,
                     left=0, right=0).astype(np.float32)


def _short_window(ref: np.ndarray, source: np.ndarray, knots: tuple[np.ndarray, np.ndarray], t: float,
                  search: float) -> tuple[float, float] | None:
    """(delay, correlation) of a short window around `t` in the source, near where `knots` put it. `ref` is onsets."""
    first = float(np.interp(t, *knots)) - _SHORT_S / 2
    low, size, reach = round(first * _FRAMES_PER_S), _SHORT_S * _FRAMES_PER_S, round(search * _FRAMES_PER_S)
    if low < reach or low + size + reach > len(ref):
        return None
    lead = _FRAMES_PER_S // 2  # onsets near the edge of a signal are not like those within it
    piece = onsets(_warped(source, knots, (low - lead) / _FRAMES_PER_S, _SHORT_S + 1))[lead:lead + size]
    if not piece.any():
        return None
    near = ref[low - reach:low + size + reach]
    energy = np.concatenate([[0.0], np.cumsum(near ** 2)])
    r = _correlate(near, piece) / np.maximum(np.sqrt((energy[size:] - energy[:-size]) * (piece @ piece)), 1e-12)
    i = int(np.argmax(r))
    return float(np.interp(t, *knots)) - t + (i - reach) / _FRAMES_PER_S, float(r[i])


def _side(ref: np.ndarray, source: np.ndarray, knots: tuple[np.ndarray, np.ndarray], first: float,
          last: float) -> np.ndarray | None:
    """The straight line `delay = p[0] * t + p[1]` that the source follows from `first` to `last`, if it follows one."""
    rows = []
    for t in np.arange(first, last + 0.1, 2.0):
        found = _short_window(ref, source, knots, t, 2 * _FIT_S)
        if found and found[1] >= _MIN_MATCH:
            rows.append((t, *found))
    if len(rows) < 0.7 * ((last - first) // 2 + 1):
        return None
    t, delay, weight = np.array(rows).T
    line = np.polyfit(t, delay, 1, w=weight)
    return line if np.sqrt(np.mean((delay - np.polyval(line, t)) ** 2)) <= _SIDE_RMS_S else None


def _through(line: np.ndarray, first: float, last: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.array([first, last])
    return t, t + np.polyval(line, t)


def _jump(ref: np.ndarray, source: np.ndarray, knots: tuple[np.ndarray, np.ndarray], low: float,
          high: float) -> tuple[tuple[np.ndarray, np.ndarray], tuple[float, float]] | None:
    """`knots` with the curve from `low` to `high` replaced by the lines on both sides and a jump between them, and
    (source time, size) of the jump."""
    length = len(source) / ANALYSIS_RATE
    if low - _SIDE_S < 0 or high + _SIDE_S > length:
        return None
    before = _side(ref, source, knots, low - _SIDE_S, low)
    after = _side(ref, source, knots, high, high + _SIDE_S)
    if before is None or after is None:
        return None
    size = float(np.polyval(after, (low + high) / 2) - np.polyval(before, (low + high) / 2))
    if abs(size) < _LEAST_JUMP_S:
        return None
    at = _place(ref, source, before, after, low, high)
    half = max(abs(size), 0.05)  # a jump back takes this long at least, so that the times stay in order
    if not low < at - half < at + half < high:
        return None
    t = np.array([low, at - half, at + half, high])
    value = t + np.concatenate([np.polyval(before, t[:2]), np.polyval(after, t[2:])])
    source_knots, reference_knots = knots
    head, tail = source_knots < low, source_knots > high
    new = (np.concatenate([source_knots[head], t, source_knots[tail]]),
           np.concatenate([reference_knots[head], value, reference_knots[tail]]))
    return (new, (float(at), size)) if np.all(np.diff(new[1]) > 0) else None


def _place(ref: np.ndarray, source: np.ndarray, before: np.ndarray, after: np.ndarray, low: float,
           high: float) -> float:
    """The source time between `low` and `high` where following `before` up to it and `after` from there gains most.
    Both are lines as `_side` returns them."""
    times = np.arange(low, high, 1.0)
    match = np.zeros((2, len(times)))  # how well each line fits at each time
    for i, line in enumerate((before, after)):
        along = _through(line, low - _SIDE_S, high + _SIDE_S)
        for k, t in enumerate(times):
            found = _short_window(ref, source, along, t, _FIT_S)
            match[i, k] = found[1] if found else 0.0
    gain = np.concatenate([[0.0], np.cumsum(match[0] - match[1])])
    return low - 0.5 + float(gain.argmax())


def _two_lines(ref: np.ndarray, source: np.ndarray, a: Alignment, rows: np.ndarray) -> Alignment | None:
    """The straight line `a` with one sudden jump, where its windows (`rows`: time, distance from the line, correlation)
    fall into two runs that each keep their own distance from it. `ref` is onsets, `source` audio."""
    best = None  # (windows that fit, index of the first window after the jump, distance before, distance after)
    for k in range(_LEAST_SIDE, len(rows) - _LEAST_SIDE + 1):
        sides = rows[:k], rows[k:]
        if any(np.median(side[:, 2]) < _MIN_MATCH for side in sides):
            continue
        first, then = (float(np.median(side[:, 1])) for side in sides)
        fits = sum(int((np.abs(side[:, 1] - d) <= _FIT_S).sum()) for side, d in zip(sides, (first, then)))
        if abs(then - first) >= _LEAST_JUMP_S and (best is None or fits > best[0]):
            best = fits, k, first, then
    if not best or best[0] < _LINE_ENOUGH * len(rows):
        return None
    _, k, first, then = best
    length = len(source) / ANALYSIS_RATE
    before, after = (np.array([a.drift, a.offset + d]) for d in (first, then))
    # the windows that tell the two apart are as long as `_WINDOW_S`, so the jump can be that far from their centres
    low, high = max(rows[k - 1, 0] - _WINDOW_S / 2, _SHORT_S), min(rows[k, 0] + _WINDOW_S / 2, length - _SHORT_S)
    if low >= high:
        return None
    size = then - first
    at = _place(ref, source, before, after, low, high)
    half = max(abs(size), 0.05)  # as in `_jump`
    if not 0 < at - half < at + half < length:
        return None
    t = np.array([-600.0, at - half, at + half, length + 600.0])
    knots = t, t + np.concatenate([np.polyval(before, t[:2]), np.polyval(after, t[2:])])
    if np.any(np.diff(knots[1]) <= 0):
        return None
    new, new_at = _measured(ref, source, knots)
    if len(new) < 4:
        return None
    return _result(new, new[:, 1], offset=float(np.interp(0.0, *knots)), drift=a.drift, knots=knots,
                   speeds=(a.drift, a.drift), unfit=_stretches(new_at, np.abs(new[:, 1]) > _FIT_S),
                   jumps=((float(at), size),))


def _measured(ref: np.ndarray, source: np.ndarray, knots: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, ...]:
    """(windows on the reference's timeline, once the source is warped by `knots`; their times in the source)."""
    rows = _window_lags(ref, onsets(_warped(source, knots, 0.0, float(np.interp(len(source) / ANALYSIS_RATE, *knots)))), 0)
    return rows, np.interp(rows[:, 0], knots[1], knots[0]) if len(rows) else rows


def _with_jumps(ref: np.ndarray, source: np.ndarray, a: Alignment) -> Alignment:
    """`a` with a jump in place of the curve in each stretch that does not fit where that makes it fit better. `ref` is
    onsets, `source` audio."""
    for first, last in a.unfit:
        rows, at = _measured(ref, source, a.knots)
        fit = np.abs(rows[:, 1]) <= _FIT_S
        for margin in _MARGINS_S:
            found = _jump(ref, source, a.knots, first - margin, last + margin)
            if not found:
                continue
            knots, jump = found
            new_rows, new_at = _measured(ref, source, knots)
            new_fit = np.abs(new_rows[:, 1]) <= _FIT_S
            # more windows must fit than before, and none that fitted may be lost
            lost = any(not new_fit[np.abs(new_at - t) < _STEP_S / 2].any() for t in at[fit])
            if new_fit.sum() <= fit.sum() or lost:
                continue
            a = _result(new_rows, new_rows[:, 1], offset=float(np.interp(0.0, *knots)), drift=a.drift, knots=knots,
                        speeds=a.speeds, unfit=_stretches(new_at, ~new_fit), jumps=(*a.jumps, jump))
            break
    return a


def _curve(reference: np.ndarray, source: np.ndarray, ref: np.ndarray, speed: float, lag: float) -> Alignment | None:
    """The alignment with a delay that varies, near a start. `ref` is the onsets of `reference`."""
    found = _delay_path(reference, source, speed, lag)
    if not found:
        return None
    times, delay, weight = found
    length = len(source) / ANALYSIS_RATE
    mapped = times + _smooth_curve(times, times, delay, weight + 1e-3)
    for refine in (True, False):  # measure what is left over, correct the curve by it once, and measure again
        if np.any(np.diff(mapped) <= 0):
            return None
        knots = _extended(times, mapped, length)
        n = int(np.interp(length, *knots) * ANALYSIS_RATE)
        warped = np.interp(np.interp(np.arange(n) / ANALYSIS_RATE, knots[1], knots[0]),
                           np.arange(len(source)) / ANALYSIS_RATE, source, left=0, right=0).astype(np.float32)
        rows = _window_lags(ref, onsets(warped), 0)
        if len(rows) < 4:
            return None
        good = (np.abs(rows[:, 1]) <= 2 * _FIT_S) & (rows[:, 2] > 0)
        if not refine or good.sum() < 4:
            break
        mapped = mapped + _smooth_curve(mapped, rows[good, 0], rows[good, 1], rows[good, 2])
    slopes = np.gradient(mapped, times) - 1
    at = np.interp(rows[:, 0], knots[1], knots[0])  # the windows, on the source's timeline
    zero = float(np.interp(0.0, *knots))
    return _result(rows, rows[:, 1], offset=zero, drift=float((mapped[-1] - mapped[0]) / (times[-1] - times[0]) - 1),
                   knots=knots, speeds=(float(np.percentile(slopes, 3)), float(np.percentile(slopes, 97))),
                   unfit=_stretches(at, np.abs(rows[:, 1]) > _FIT_S))


def find_alignment(reference: np.ndarray, source: np.ndarray) -> Alignment:
    """Where `source` sits on the timeline of `reference`. Both are as `decode` returns them."""
    if min(len(reference), len(source)) < 45 * ANALYSIS_RATE:
        raise AlignError("both recordings must be at least 45 seconds long to be aligned")
    ref = onsets(reference)
    starts = _starts(ref, onsets(source))
    shorter = min(len(reference), len(source)) / ANALYSIS_RATE
    needed = _COVER * ((shorter - _WINDOW_S) // _STEP_S + 1)  # windows that a real overlap gives at least

    def counted(a: Alignment) -> float:
        return max(a.total, needed)

    def good(a: Alignment, share: float) -> bool:
        # Unrelated audio still has a best position in each window; it is weak, and the windows disagree.
        return a.windows >= share * counted(a) and a.match >= _MIN_MATCH

    found: list[Alignment] = []
    lines = []
    for start in starts:
        straight = _straight(ref, source, *start)
        if straight:
            found.append(straight[0])
            lines.append(straight)
            if good(straight[0], _LINE_ENOUGH):
                return straight[0]
    for straight in lines:
        jumped = _two_lines(ref, source, *straight)
        if jumped and good(jumped, _LINE_ENOUGH):
            return jumped
    for start in starts:
        curve = _curve(reference, source, ref, *start)
        if curve:
            found.append(curve)
            if good(curve, _LINE_ENOUGH):
                break
    if not found:
        raise AlignError("the audio could not be matched: no consistent position along the song")
    best = max(found, key=lambda a: (good(a, _ENOUGH), a.match >= _MIN_MATCH, a.windows / counted(a)))
    if not good(best, _ENOUGH):
        raise AlignError(f"the audio does not match: only {best.windows} of {round(counted(best))} windows agree "
                         f"(correlation {best.match:.2f}). Is it the same performance? A different edit or a live "
                         "version cannot be aligned")
    return best if best.knots is None else _with_jumps(ref, source, best)

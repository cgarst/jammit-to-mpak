"""Places a performance on a reference bar by bar, for where `align.py` cannot: the delay between the two changes too
fast, or jumps by more than it follows.

The reference's score has a time for every bar, and the source has its own downbeats. For each bar of the reference the
delay `reference time - source time` is chosen so that, along the song, as much as possible of the following holds: a
downbeat of the source with as many beats as the bar lies there; the audio around the bar matches; and the delay changes
little from one bar to the next, or else jumps once. A bar that gets such a downbeat is given its time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .align import ANALYSIS_RATE, Alignment, AlignError, _correlate, _smoothed, _stretches, onsets

_RATE = 50                 # onset frames and delays per second
_BEFORE_S, _AFTER_S = 1.5, 2.5   # of a bar's start: the audio that is compared
_NEAR_S = 0.06             # how near a downbeat has to be to count for much
_SNAP_S = 0.12             # and to give the bar its time
_AUDIO, _DOWNBEAT = 2.0, 1.0
_OTHER_COUNT = 0.2         # the worth of a downbeat whose bar has another number of beats
_PER_S = 2.0               # what a change of the delay costs, per second of it
_SMOOTH_STEP_S = 0.5       # the most the delay changes from one bar to the next without being a jump
_JUMP = 3.0                # what a jump costs, whatever its size
_MOST_JUMP_S = 10          # a greater one is not within the song: the bars beyond it belong to a neighbouring part
_ENOUGH = 0.7              # of the bars, which must land on a downbeat
_LEAST_BARS = 16


@dataclass
class Bars:
    times: np.ndarray      # of each bar of the reference, in seconds on its timeline
    beats: np.ndarray      # how many beats each has


def _path(score: np.ndarray, step: float) -> np.ndarray:
    """The column of each row of `score` that gets the most in total, a change of column costing as above."""
    reach = int(_SMOOTH_STEP_S / step)
    moves = np.arange(-reach, reach + 1)
    n, width = score.shape
    total, back = score[0].copy(), np.zeros((n, width), int)
    columns = np.arange(width)
    for i in range(1, n):
        options = np.full((len(moves) + 1, width), -np.inf)
        source = np.zeros((len(moves) + 1, width), int)
        for k, m in enumerate(moves):
            to = slice(max(m, 0), width + min(m, 0))
            options[k, to] = total[max(-m, 0):width - max(m, 0)] - _PER_S * abs(m) * step
            source[k, to] = columns[max(-m, 0):width - max(m, 0)]
        best = int(total.argmax())
        options[-1], source[-1] = total[best] - _JUMP, best
        pick = options.argmax(0)
        total, back[i] = options[pick, columns] + score[i], source[pick, columns]
    path = np.zeros(n, int)
    j = int(total.argmax())
    for i in range(n - 1, -1, -1):
        path[i] = j
        j = back[i, j]
    return path


def align_bars(reference: np.ndarray, source: np.ndarray, bars: Bars, downbeats: np.ndarray, counts: np.ndarray,
               first: float, last: float) -> Alignment:
    """Where `source` sits on the timeline of `reference`, somewhere from `first` to `last` seconds of it. Both are audio
    as `decode` returns it; `downbeats` are the source's, in seconds, and `counts` the beats of the bar at each."""
    length = len(source) / ANALYSIS_RATE
    step = 1 / _RATE
    low = first - max(length - (last - first), 0) - 15  # the delays that are tried
    high = max(last - length, first) + 15
    delays = np.arange(round(low * _RATE), round(high * _RATE) + 1) / _RATE
    chosen = np.flatnonzero((bars.times >= first) & (bars.times <= last))
    if len(chosen) < _LEAST_BARS:
        raise AlignError("the reference's score has too few timed bars here to align by bars")
    ref, src = (_smoothed(onsets(x), 20, _RATE) for x in (reference, source))
    pad = len(delays) + int((_BEFORE_S + _AFTER_S) * _RATE) + int((abs(low) + abs(high) + length) * _RATE)
    padded = np.concatenate([np.zeros(pad), src, np.zeros(pad)])
    energy = np.concatenate([[0.0], np.cumsum(padded ** 2)])
    size = int((_BEFORE_S + _AFTER_S) * _RATE)
    score = np.zeros((len(chosen), len(delays)))
    for row, i in enumerate(chosen):
        t = bars.times[i]
        start = round((t - _BEFORE_S) * _RATE)
        piece = ref[max(start, 0):start + size]
        if len(piece) == size and piece.any():
            # where the piece would start in the source, for the greatest delay up to the least
            from_ = pad + start - round(delays[-1] * _RATE)
            near = padded[from_:from_ + size + len(delays) - 1]
            norm = np.sqrt(np.maximum(energy[from_ + size:from_ + size + len(delays)]
                                      - energy[from_:from_ + len(delays)], 0) * (piece @ piece))
            r = np.where(norm > 1e-9, _correlate(near, piece) / np.maximum(norm, 1e-9), 0.0)
            score[row] += _AUDIO * np.maximum(r[::-1], 0)
        at = t - delays  # the bar's start in the source, for each delay
        k = np.clip(np.searchsorted(downbeats, at), 1, len(downbeats) - 1)
        k = np.where(at - downbeats[k - 1] < downbeats[k] - at, k - 1, k)
        worth = np.where(counts[k] == bars.beats[i], 1.0, _OTHER_COUNT)
        score[row] += _DOWNBEAT * worth * np.exp(-0.5 * ((at - downbeats[k]) / _NEAR_S) ** 2)

    delay = delays[_path(score, step)]
    at = bars.times[chosen] - delay
    inside = (at > -_SNAP_S) & (at < length - 0.5)
    times, beats, at = bars.times[chosen][inside], bars.beats[chosen][inside], at[inside]
    if len(at) < _LEAST_BARS:
        raise AlignError("the audio could not be matched bar by bar")
    k = np.abs(downbeats[None, :] - at[:, None]).argmin(1)
    snapped = (np.abs(downbeats[k] - at) <= _SNAP_S) & (counts[k] == beats)
    runs = np.split(np.arange(len(at)), np.flatnonzero(np.abs(np.diff(times - at)) > _MOST_JUMP_S) + 1)
    run = max(runs, key=lambda x: snapped[x].sum())
    times, at, k, snapped = times[run], at[run], k[run], snapped[run]
    if len(at) < _LEAST_BARS:
        raise AlignError("the audio could not be matched bar by bar")
    source_times = np.where(snapped, downbeats[k], np.maximum(at, 0))
    if snapped.mean() < _ENOUGH:
        raise AlignError(f"the audio could not be matched bar by bar: only {snapped.sum()} of {len(snapped)} bars of "
                         "the score fall on a downbeat of it")
    kept = []  # in order on both timelines
    for i in range(len(times)):
        if not kept or (source_times[i] > source_times[kept[-1]] and times[i] > times[kept[-1]]):
            kept.append(i)
    s, r = source_times[kept], times[kept]
    knots = (np.concatenate([[s[0] - 600], s, [s[-1] + 600]]), np.concatenate([[r[0] - 600], r, [r[-1] + 600]]))
    moved = np.diff(r - s)
    jumps = tuple((float(s[i + 1]), float(moved[i])) for i in np.flatnonzero(np.abs(moved) > _SMOOTH_STEP_S))
    error = (at - source_times)[snapped] * 1000
    return Alignment(offset=float(np.interp(0.0, *knots)), drift=float((r[-1] - r[0]) / (s[-1] - s[0]) - 1),
                     error_ms=float(np.sqrt(np.mean(error ** 2))), worst_ms=float(np.abs(error).max()),
                     windows=int(snapped.sum()), total=len(snapped), match=0.0, knots=knots,
                     unfit=_stretches(source_times, ~snapped), jumps=jumps)

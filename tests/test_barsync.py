"""Alignment bar by bar: a delay that changes fast and jumps."""
import zipfile

import numpy as np
import pytest

from jammit_to_mpak.align import ANALYSIS_RATE as RATE, AlignError
from jammit_to_mpak.barsync import Bars, align_bars
from jammit_to_mpak.gp import played_beats


def performance():
    """(audio, downbeats, beats of each bar): noise bursts on every beat, with a bar of three now and then."""
    rng = np.random.default_rng(3)
    counts = np.array([3 if i % 11 == 7 else 4 for i in range(80)])
    beat = 0.47
    downbeats = np.concatenate([[0.5], 0.5 + np.cumsum(counts * beat)])
    audio = np.zeros(int((downbeats[-1] + 1) * RATE), np.float32)
    for t in np.arange(0.5, downbeats[-1], beat / 2):
        if rng.random() < 0.7:
            at, size = int((t + rng.uniform(0, 0.03)) * RATE), int(rng.uniform(0.03, 0.2) * RATE)
            audio[at:at + size] += rng.normal(0, rng.uniform(0.05, 0.4), size) * np.linspace(1, 0, size)
    return audio, downbeats[:-1], counts


def heard_at(source):
    """Where a moment of the performance is on the reference: 20 s later, 4% slower for a while, and 3 s that the
    reference lacks."""
    t = np.array([0, 40, 80, 100, 103, 400.0])
    return np.interp(source, t, [20, 60, 101.6, 121.6, 121.65, 418.65])


def reference_of(audio):
    n = int((heard_at(len(audio) / RATE) + 20) * RATE)
    at = np.arange(n) / RATE
    grid = np.arange(0, len(audio) / RATE, 0.001)
    source = np.interp(at, heard_at(grid), grid, left=-1, right=-1)
    return np.interp(source * RATE, np.arange(len(audio)), audio, left=0, right=0).astype(np.float32)


def test_the_bars_land_on_the_downbeats():
    audio, downbeats, counts = performance()
    reference = reference_of(audio)
    shown = (downbeats < 100) | (downbeats > 103)
    jitter = np.random.default_rng(1).normal(0, 0.025, shown.sum())  # the reference's bar times are not exact
    bars = Bars(heard_at(downbeats[shown]) + jitter, counts[shown])
    a = align_bars(reference, audio, bars, downbeats, counts, 0, len(reference) / RATE)
    errors = np.abs([a.to_source(t) for t in heard_at(downbeats[shown])] - downbeats[shown])
    assert np.median(errors) < 0.04 and np.percentile(errors, 95) < 0.1
    assert a.windows > 0.9 * a.total
    assert len(a.jumps) == 1 and a.jumps[0][1] == pytest.approx(-3, abs=0.3)


def test_other_audio_is_refused():
    audio, downbeats, counts = performance()
    other = np.random.default_rng(9).normal(0, 0.1, len(audio)).astype(np.float32)
    bars = Bars(np.arange(5, 150, 1.31), np.full(len(np.arange(5, 150, 1.31)), 7))
    with pytest.raises(AlignError):
        align_bars(other, audio, bars, downbeats, counts, 0, len(other) / RATE)


def test_beats_of_a_compound_bar(tmp_path):
    path = tmp_path / "s.gp"
    bars = "".join(f"<MasterBar><Time>{t}</Time></MasterBar>" for t in ("4/4", "6/8", "12/8", "3/4", "3/8", "7/8"))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Content/score.gpif", f"<GPIF><MasterBars>{bars}</MasterBars></GPIF>")
    assert played_beats(path) == [4, 2, 4, 3, 3, 7]

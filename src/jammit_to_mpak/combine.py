"""Puts a song that Jammit sells in parts ("(Pt. I)", "(Pt. II, III)", ...) into one pack with a file of the whole song
(`--combine`).

The reference is an .mpak with a `gp` score, or a `.gp` file with embedded audio, that holds the whole song. Each part's
full mix is aligned to its audio (`align.py`), or where that fails, bar by bar to the score (`barsync.py`). That places the parts on one timeline of Jammit's own: each of Jammit's
tracks becomes one stem, the parts' audio one after another as it is, neither resampled nor changed in level, and silence
where a part lacks the track. Jammit's parts fade out and in where they meet, so they are added together there. As with
`--align-to`, only sync points move: the reference's onto the stems, and the reference's own recordings are removed
unless they are to be kept. The notation of the parts is joined into one PDF for each track, and their beats, sections,
tone changes and cursor data change over from one part to the next at one time.
"""
from __future__ import annotations

import copy
import io
import json
import plistlib
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from . import __version__
from .align import ANALYSIS_RATE, Alignment, AlignError, decode, find_alignment
from .audio import AUDIO_FORMATS, AudioError, _need, duration_ms
from .barsync import Bars, align_bars
from .catalog import titles_by
from .convert import Report, _check_companions, beat_times_ms, build_scores, instrument_of, slug
from .fetch import name_key
from .gp import GpError, played_bars, played_beats
from .gpmpak import (PackError, _audio_tracks, _clock, _from_gp, _from_mpak, _is_band, _Reference, _remove_existing,
                     _resolve_sync, _stem_sync, _strip_scores)
from .jcf import Jcf
from .join import _join_tones, _Part, base_title
from .mpak_writer import MpakWriter, derived_pack_id, sha256_file
from .sections import convert_sections
from .tones import convert_tones

RATE = 44100                 # of the stems
_MOST_OVERLAP_S = 30         # of two neighbouring parts: more than this, and one of them is in the wrong place
_GAP_WARNING_S = 1.0         # of the reference that no part covers
_CHUNK = 1 << 18
_ROMAN = {"i": 1, "v": 5, "x": 10}


@dataclass
class SongPart:
    """One of the parts that Jammit sells the song in: the folders of its instruments, the primary one first."""
    folders: list[Jcf]
    alignment: Alignment | None = None
    mix: np.ndarray | None = None       # Jammit's full mix at the analysis rate
    start: float = 0.0                  # on the reference's timeline, in seconds
    end: float = 0.0
    offset: float = 0.0                 # where the part's audio starts on the stems' timeline
    since: float = 0.0                  # on the stems' timeline: the part's beats, cursor and tones are used from here
    until: float = np.inf               # and up to here
    tracks: dict[str, tuple[str, list[tuple[Path, float]]]] = field(default_factory=dict)  # stem -> (instrument, files)
    names: dict[str, str] = field(default_factory=dict)  # a track's title -> the stem it goes into

    @property
    def title(self) -> str:
        return str(self.folders[0].info.get("title") or "")

    @property
    def label(self) -> str:
        found = re.search(r"\(((?:Pt|Part)\b[^)]*)\)\s*$", self.title, re.I)
        return found.group(1) if found else self.title

    def times(self, folder: Jcf) -> list[int]:
        """The folder's beats on the stems' timeline, in milliseconds."""
        return [t + round(self.offset * 1000) for t in beat_times_ms(folder.beats)]

    def holds(self, ms: float) -> bool:
        return self.since * 1000 <= ms < self.until * 1000

    def on_stems(self, t: float) -> float:
        """A time on the reference's timeline, on the stems', as this part has it."""
        return self.offset + self.alignment.to_source(t)


@dataclass
class _Timeline:
    """The reference's timeline on the stems': each part's alignment from where it takes over. Used as an `Alignment` is
    to move sync points."""
    parts: list[SongPart]
    changes: list[float]  # where, on the reference's timeline, each part but the first takes over

    def to_source(self, t: float) -> float:
        return float(self.parts[int(np.searchsorted(self.changes, t, side="right"))].on_stems(t))


def missing_titles(artist: str, title: str, titles: Sequence[str]) -> list[str]:
    """The parts of the long song `title` that the catalog lists and `titles` lacks."""
    have = {name_key(t) for t in titles}
    return [t for t in titles_by(artist)
            if base_title(t) != t and name_key(base_title(t)) == name_key(title) and name_key(t) not in have]


def _number(title: str) -> int | None:
    """The number of the first part that a title names: 2 for "X (Pt. II, III)"."""
    found = re.search(r"\((?:Pt|Part)s?\b\.?\s*([ivx]+|\d+)\b[^)]*\)\s*$", title, re.I)
    if not found:
        return None
    text = found.group(1).lower()
    if text.isdigit():
        return int(text)
    values = [_ROMAN[c] for c in text]
    return sum(-v if v < after else v for v, after in zip(values, values[1:] + [0]))


# --- where the parts go -------------------------------------------------------------------------------------------

def _mix(folder: Jcf) -> np.ndarray:
    """Jammit's full mix of a folder at the analysis rate: its Band track and its stems."""
    tracks = _audio_tracks(folder)
    if not any(_is_band(t) for t in tracks):
        raise PackError(f"{folder.info.get('title')}: the first folder has no Band track, so Jammit's full mix cannot "
                        "be made")
    decoded = [decode(folder.audio(t.identifier)) for t in tracks]
    out = np.zeros(max(map(len, decoded)), np.float32)
    for d in decoded:
        out[:len(d)] += d
    return out


def _score_bars(ref: _Reference) -> Bars | None:
    """The time and the number of beats of every bar of the reference's Guitar Pro score, if its sync says them."""
    for score in ref.manifest["scores"]:
        found = _resolve_sync(ref, score["id"]) if score.get("format") == "gp" else None
        file = next((path for name, path, _ in ref.files if name == score.get("path")), None)
        if not found or file is None:
            continue
        doc, offset = found
        beats, points = played_beats(file), doc.get("points") or []
        if points and not isinstance(points[0], dict):
            timed = list(zip(points, beats))
        else:
            at = {bar: n for n, bar in enumerate(played_bars(file))}
            timed = [(p["timeMs"] / 1000, beats[at[key]]) for p in points if not p.get("pos")
                     and (key := (p.get("bar"), p.get("occurrence", 0))) in at]
        if timed:
            times, counts = np.array(timed, float).T
            return Bars(times + offset / 1000, counts.astype(int))
    return None


def _found(part: SongPart, a: Alignment) -> None:
    """Records where a part sits on the reference."""
    part.alignment = a
    length = len(part.mix) / ANALYSIS_RATE
    if a.knots is None:
        part.start, part.end = a.offset, a.offset + length * (1 + a.drift)
    else:
        part.start, part.end = (float(np.interp(t, *a.knots)) for t in (0.0, length))


def _place_all(parts: list[SongPart], reference: np.ndarray, bars: Bars | None, report: Report) -> None:
    """Aligns every part to the reference: by its audio, and where that fails, bar by bar between its neighbours."""
    failed = []
    for part in parts:
        part.mix = _mix(part.folders[0])
        try:
            _found(part, find_alignment(reference, part.mix))
        except AlignError as e:
            failed.append((part, e))
    numbers = [_number(p.title) for p in parts]
    order = sorted(parts, key=lambda p: _number(p.title)) if None not in numbers else []
    for part, error in sorted(failed, key=lambda f: _number(f[0].title) or 0):
        if bars is None or part not in order or len(failed) == len(parts):
            raise AlignError(f"{part.label}: {error}") from error
        i = order.index(part)
        before = next((p for p in order[:i][::-1] if p.alignment), None)
        after = next((p for p in order[i + 1:] if p.alignment), None)
        first = max(before.end - _MOST_OVERLAP_S, 0.0) if before else 0.0
        last = min(after.start + _MOST_OVERLAP_S, len(reference) / ANALYSIS_RATE) if after \
            else len(reference) / ANALYSIS_RATE
        times = beat_times_ms(part.folders[0].beats)
        starts = [i for i, b in enumerate(part.folders[0].beats) if b.get("isDownbeat")]
        downbeats = np.array([times[i] / 1000 for i in starts])
        counts = np.diff([*starts, len(times)])
        try:
            _found(part, align_bars(reference, part.mix, bars, downbeats, counts, first, last))
        except AlignError as e:
            raise AlignError(f"{part.label}: {error}; {e}") from e
    for part in parts:
        _report_place(part, part in [p for p, _ in failed], report)


def _report_place(part: SongPart, by_bars: bool, report: Report) -> None:
    a = part.alignment
    where = f"{part.label}: {part.start:.3f} s to {part.end:.3f} s of the reference"
    if by_bars:
        report.carried.append(f"{where}, aligned bar by bar: {a.windows} of {a.total} bars of the score are on a "
                              f"downbeat of Jammit's, {a.error_ms:.0f} ms RMS from where their neighbours put them")
        report.warnings.append(f"{part.label}: its audio could not be aligned as a whole, and the score is matched to "
                               "it bar by bar: check the cursor by ear")
    else:
        report.carried.append(f"{where}, speed {a.drift * 100:+.4f}%, {a.windows} of {a.total} windows, "
                              f"{a.error_ms:.1f} ms RMS, {a.worst_ms:.1f} ms at worst")
    for at, size in a.jumps:
        report.carried.append(f"{part.label}: the delay jumps by {size:+.3f} s at {_clock(at)} of the part, and is "
                              "followed")
    if a.unfit:
        where = ", ".join(f"{_clock(first)} to {_clock(last)}" for first, last in a.unfit)
        report.warnings.append(f"{part.label}: the cursor may be off in places: the audio does not fit around {where} "
                               "of the part")


def _placed_mix(part: SongPart, first: float, last: float) -> np.ndarray:
    """The part's full mix, at the analysis rate, as heard from `first` to `last` on the reference's timeline."""
    at = first + np.arange(max(round((last - first) * ANALYSIS_RATE), 0)) / ANALYSIS_RATE
    a = part.alignment
    source = (at - a.offset) / (1 + a.drift) if a.knots is None else np.interp(at, a.knots[1], a.knots[0])
    return np.interp(source, np.arange(len(part.mix)) / ANALYSIS_RATE, part.mix, left=0, right=0)


def _check_order(parts: list[SongPart], length: float, report: Report) -> None:
    """Sorts the parts by place, refuses places that cannot be right, and notes what no part covers."""
    parts.sort(key=lambda p: p.start)
    numbers = [_number(p.title) for p in parts]
    if None not in numbers and numbers != sorted(numbers):
        raise AlignError("the parts were placed out of order on the reference: " + ", ".join(p.label for p in parts))
    reached = 0.0
    for i, p in enumerate(parts):
        if i and parts[i - 1].end - p.start > _MOST_OVERLAP_S:
            raise AlignError(f"{parts[i - 1].label} and {p.label} were placed {parts[i - 1].end - p.start:.0f} s over "
                             "each other on the reference")
        if p.start - reached > _GAP_WARNING_S:
            report.warnings.append(f"no part covers the reference from {_clock(reached)} to {_clock(p.start)}: the stems "
                                   "are silent there")
        reached = max(reached, p.end)
    if length - reached > _GAP_WARNING_S:
        report.warnings.append(f"no part covers the reference from {_clock(reached)} to {_clock(length)}: the stems are "
                               "silent there")


def _change_over(parts: list[SongPart]) -> list[float]:
    """Where, on the reference's timeline, each part gives way to the next: where they overlap, at the time that leaves
    the least of the earlier part's sound after it and of the later one's before it."""
    step = 0.05
    size = int(step * ANALYSIS_RATE)
    changes = []
    for before, after in zip(parts, parts[1:]):
        at = after.start
        n = int(max(before.end - after.start, 0) * ANALYSIS_RATE) // size
        if n:
            a, b = (np.sum(np.square(_placed_mix(p, at, at + n * step)[:n * size]).reshape(n, size), axis=1)
                    for p in (before, after))
            lost = np.concatenate([[0.0], np.cumsum(b)]) + np.concatenate([np.cumsum(a[::-1])[::-1], [0.0]])
            best = np.flatnonzero(lost <= lost.min() * 1.001 + 1e-12)
            at += step * float(best[len(best) // 2])
        changes.append(max(at, changes[-1] if changes else at))
    return changes


def _lay_out(parts: list[SongPart], report: Report) -> _Timeline:
    """Sets where each part starts on the stems' timeline: the first at 0, and each next one so that it and the part
    before it agree on the moment of the reference where they change over."""
    changes = _change_over(parts)
    for before, after, at in zip(parts, parts[1:], changes):
        after.offset = round((before.on_stems(at) - after.alignment.to_source(at)) * RATE) / RATE
        if after.offset < 0:
            raise AlignError(f"{after.label} would start before {before.label} on the stems' timeline")
        before.until = after.since = before.on_stems(at)
        report.carried.append(f"{after.label} starts at {after.offset:.3f} s of the stems, and takes over from "
                              f"{before.label} at {_clock(after.since)} ({after.since:.2f} s)")
    return _Timeline(parts, changes)


# --- the stems ----------------------------------------------------------------------------------------------------

def _gather_tracks(parts: list[SongPart], report: Report) -> list[str]:
    """Fills in each part's tracks, and returns the names of the stems, in order."""
    for part in parts:
        for folder in part.folders:
            notated = {t.identifier for t in folder.tracks if folder.strips(t.identifier, "n")}
            for t in _audio_tracks(folder):
                if not _is_band(t):
                    instrument = (instrument_of(folder) if t.identifier in notated else None) or "other"
                    part.tracks[t.title] = (instrument, [(folder.audio(t.identifier), 1.0)])
                    part.names[t.title] = t.title
    every = {name for p in parts for name in p.tracks}
    for part in parts:  # "Guitar" in one part is "Guitar 1" where other parts have two
        for name in list(part.tracks):
            numbered = f"{name} 1"
            if numbered in every and numbered not in part.tracks:
                part.tracks[numbered] = part.tracks.pop(name)
                part.names[name] = numbered
                report.carried.append(f"{part.label}: track '{name}' goes into the stem '{numbered}'")
    names = list(dict.fromkeys(name for p in parts for name in p.tracks))
    for part in parts:
        checked = Report()
        residual = _check_companions(part.folders[0], part.folders[1:], checked)
        report.carried += [f"{part.label}: {line}" for line in checked.carried]
        report.warnings += [f"{part.label}: {line}" for line in checked.warnings]
        if residual:
            part.tracks["Other"] = ("other", residual[0])
    if any("Other" in p.tracks for p in parts) and "Other" not in names:
        names.append("Other")
    if not names:
        raise PackError("the folders hold no stems")
    return names


def _channels(path: Path) -> int:
    run = subprocess.run([_need("ffprobe"), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    return 1 if run.stdout.strip() == "1" else 2


def _decode_stereo(files: list[tuple[Path, float]]) -> np.ndarray:
    """The sum of `files` (`(path, gain)`) as float32 stereo at `RATE`, shaped (frames, 2)."""
    out = np.zeros((0, 2), np.float32)
    for path, gain in files:
        channels = _channels(path)  # a mono track is copied to both sides: ffmpeg's own upmix would lower it
        run = subprocess.run([_need("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", str(channels),
                              "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True)
        if run.returncode != 0:
            raise AudioError(f"ffmpeg could not decode {path.name}: {run.stderr.decode(errors='replace').strip()[-300:]}")
        x = np.frombuffer(run.stdout, np.float32).reshape(-1, channels)
        if len(x) > len(out):
            out = np.concatenate([out, np.zeros((len(x) - len(out), 2), np.float32)])
        out[:len(x)] += gain * x
    return out


def _encode(canvas: np.ndarray, dst: Path, fmt: str) -> None:
    _, codec_args = AUDIO_FORMATS[fmt]
    raw = dst.with_suffix(".f32")
    try:
        with open(raw, "wb") as f:
            for low in range(0, len(canvas), _CHUNK):
                f.write(np.clip(canvas[low:low + _CHUNK], -1, 1).astype("<f4").tobytes())
        run = subprocess.run([_need("ffmpeg"), "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2",
                              "-i", str(raw), *codec_args, str(dst)], capture_output=True, text=True)
    finally:
        raw.unlink(missing_ok=True)
    if run.returncode != 0:
        raise AudioError(f"ffmpeg could not write {dst.name}: {run.stderr.strip()[-300:]}")


def _render_stems(parts: list[SongPart], names: list[str], used: set[str], taken: set[str], audio_format: str,
                  work: Path, report: Report) -> tuple[list[dict], list, dict[str, str]]:
    """One recording for each stem -> (recordings, archive files, stem name -> id)."""
    mime, _ = AUDIO_FORMATS[audio_format]
    # a part's length is that of its longest track, whichever stem is being made
    frames = max(round(p.offset * RATE) + round(len(p.mix) / ANALYSIS_RATE * RATE) for p in parts)
    stems, files, ids = [], [], {}
    for name in names:
        sid = slug(name, used)
        while f"audio/stem-{sid}.{audio_format}" in taken:
            sid = slug(name, used)
        canvas = np.zeros((frames, 2), np.float32)
        instrument, silent = "other", []
        for part in parts:
            if name not in part.tracks:
                silent.append(part.label)
                continue
            kind, sources = part.tracks[name]
            instrument = kind if instrument == "other" else instrument
            audio = _decode_stereo(sources)
            at = round(part.offset * RATE)
            audio = audio[:frames - at]
            canvas[at:at + len(audio)] += audio
        path = work / f"stem-{sid}.{audio_format}"
        _encode(canvas, path, audio_format)
        archive = f"audio/stem-{sid}.{audio_format}"
        files.append((archive, path, True))
        source = {"type": "file", "path": archive, "mime": mime, "durationMs": duration_ms(path),
                  "sha256": sha256_file(path), "size": path.stat().st_size}
        stems.append({"id": sid, "role": "stem", "label": name, "stem": {"instrument": instrument}, "sources": [source]})
        ids[name] = sid
        report.carried.append(f"recording '{name}' (stem), {source['durationMs'] / 1000:.1f} s"
                              + (f", silent in {', '.join(silent)}" if silent else ""))
    for stem in stems[1:]:
        stem["syncFrom"] = stems[0]["id"]
    return stems, files, ids


# --- beats, notation and tones ------------------------------------------------------------------------------------

def _beats(parts: list[SongPart], report: Report) -> dict | None:
    """The beats and sections of the primary folders, as one beat file without its `recording`."""
    beats: list[dict] = []
    sections: list[dict] = []
    for part in parts:
        folder = part.folders[0]
        times = part.times(folder)
        kept = []
        for t, b in zip(times, folder.beats):
            last = kept[-1]["timeMs"] if kept else beats[-1]["timeMs"] if beats else None
            # two beats this close are one beat, heard in both parts where they change over
            if part.holds(t) and (last is None or t > last + (0 if kept else 100)):
                kept.append({"timeMs": t, **({"downbeat": True} if b.get("isDownbeat") else {})})
        if not kept:
            continue
        beats += kept
        found, warnings = convert_sections(folder.sections, times)
        report.warnings += [f"{part.label}: {w}" for w in warnings]
        first = kept[0]["timeMs"]
        running = [{**s, "timeMs": first} for s in found if s["timeMs"] <= first][-1:]  # on when the part takes over
        for s in [*running, *(s for s in found if s["timeMs"] > first)]:
            if part.holds(s["timeMs"]) and (not sections or s["timeMs"] > sections[-1]["timeMs"]):
                sections.append(s)
    if not beats:
        return None
    report.carried.append(f"beats: {len(beats)} beats, {len(sections)} sections")
    return {"version": 1, "beats": beats, **({"sections": sections} if sections else {})}


def _scores(parts: list[SongPart], title: str, per_page: int, quality: int, used: set[str], work: Path,
            report: Report) -> tuple[list[dict], list, dict[str, dict]]:
    """The notation of the parts as one PDF for each track and kind -> (manifest entries, archive files, score id ->
    sync file without its `recording`, on the stems' timeline)."""
    from pypdf import PdfReader, PdfWriter

    found: dict[tuple[str, str], list[tuple[SongPart, dict, Path, dict | None]]] = {}
    for i, part in enumerate(parts):
        local: set[str] = set()
        for j, folder in enumerate(part.folders):
            own = work / f"scores-{i}-{j}"
            own.mkdir()
            made = Report()
            beats = beat_times_ms(folder.beats)
            entries, pdfs, points = build_scores(folder, beats, per_page, quality, own, made, local)
            report.warnings += [f"{part.label}: {w}" for w in made.warnings]
            moved = dict(zip(beats, part.times(folder)))
            song = str(folder.info.get("title") or "").strip()
            for entry, pdf in zip(entries, pdfs):
                shown = entry["label"][len(song) + 3 if song else 0:]  # "<track> (Score)" or "<track> (Tablature)"
                name, kind = re.fullmatch(r"(.*) \((Score|Tablature)\)", shown).groups()
                doc = points.get(entry["id"])
                if doc:
                    doc = {**doc, "points": [{**p, "timeMs": moved[p["timeMs"]]} for p in doc["points"]
                                             if part.holds(moved[p["timeMs"]])]}
                found.setdefault((part.names.get(name, name), kind), []).append((part, entry, pdf, doc))

    manifest, files, sync = [], [], {}
    for n, ((name, kind), pieces) in enumerate(found.items()):
        sid = slug(f"{name} {kind}", used)
        writer = PdfWriter()
        pages, points = 0, []
        for _, _, pdf, doc in pieces:
            writer.append(str(pdf))
            for p in (doc or {}).get("points", []):
                if not points or p["timeMs"] > points[-1]["timeMs"]:
                    points.append({**p, "page": p["page"] + pages})
            pages += len(PdfReader(str(pdf)).pages)
        out = work / f"score-{n}.pdf"
        with open(out, "wb") as f:
            writer.write(f)
        entry = {**pieces[0][1], "id": sid, "label": f"{title} - {name} ({kind})", "path": f"score/{sid}.pdf",
                 "name": f"{sid}.pdf", "sha256": sha256_file(out), "size": out.stat().st_size, "pages": pages}
        # a score has one tuning: the one with the most strings, as in mpak-join
        tunings = [e["instruments"] for _, e, _, _ in pieces if e.get("instruments")]
        if tunings:
            widest = max(tunings, key=lambda ins: sum(len(i.get("tuning", [])) for i in ins))
            entry["instruments"] = [{**i, "name": name} for i in widest]
            if any(t[0].get("tuning") != tunings[0][0].get("tuning") for t in tunings):
                report.warnings.append(f"'{entry['label']}' has different tunings in the parts; the one with the most "
                                       "strings is written")
        manifest.append(entry)
        files.append((entry["path"], out, False))
        if points:
            sync[sid] = {"version": 1, "score": sid, "anchorType": "pdf", "points": points}
        has = [piece[0] for piece in pieces]
        lacking = [p.label for p in parts if p not in has]
        report.carried.append(f"score '{entry['label']}': {pages} pages, {len(points)} sync points"
                              + (f", without {', '.join(lacking)}" if lacking else ""))
    return manifest, files, sync


def _tones(parts: list[SongPart], ids: dict[str, str], report: Report) -> tuple[dict | None, dict[str, bytes]]:
    """The tone changes of every part on the stems' timeline, as one tone file and the patch files it names."""
    wrapped: list[_Part] = []
    try:
        for part in parts:
            patch_files: dict[str, Path] = {}
            tone_parts: list[dict] = []
            for folder in part.folders:
                if "patches.plist" not in folder.files:
                    continue
                try:
                    plist = plistlib.loads((folder.root / "patches.plist").read_bytes())
                except Exception as e:  # plistlib raises several types
                    report.warnings.append(f"{part.label}: patches.plist is not readable, so there are no tone changes: {e}")
                    continue
                tracks = {t.identifier: (ids[part.names[t.title]], "stem") for t in folder.tracks if t.title in part.names}
                made = convert_tones(folder, tracks, part.times(folder), instrument_of(folder), patch_files, plist)
                report.warnings += [f"{part.label}: {w}" for w in made.warnings]
                tone_parts += made.parts
            since = max(round(part.since * 1000), 0)
            for tone in tone_parts:
                earlier = [c for c in tone["changes"] if c["timeMs"] < since]
                kept = [c for c in tone["changes"] if since <= c["timeMs"] < part.until * 1000]
                if earlier and not (kept and kept[0]["timeMs"] == since):  # the tone that is on when the part takes over
                    kept.insert(0, {**copy.deepcopy(earlier[-1]), "timeMs": since})
                tone["changes"] = kept
            tone_parts = [t for t in tone_parts if t["changes"]]
            if not tone_parts:
                continue
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as z:
                z.writestr("tones.json", json.dumps({"version": 1, "parts": tone_parts}))
                for name, path in patch_files.items():
                    z.writestr(name, path.read_bytes())
            wrapped.append(_Part(Path(part.label), {"recordings": [{"id": "r", "tones": "tones.json"}]},
                                 zipfile.ZipFile(buffer)))
        return _join_tones(wrapped, "r", report)  # one performer and one patch across the parts, as in mpak-join
    finally:
        for w in wrapped:
            w.zf.close()


# --- the pack -----------------------------------------------------------------------------------------------------

def _add(ref: _Reference, parts: list[SongPart], timeline: _Timeline, title: str, audio_format: str, work: Path,
         report: Report, per_page: int, quality: int) -> set[str]:
    """Adds the stems at the front of the pack, with the reference's sync moved onto them and Jammit's scores, beats and
    tones. Returns the stems' ids."""
    manifest = ref.manifest
    used = {r["id"] for r in manifest["recordings"]}
    used |= {s["id"] for r in manifest["recordings"] for s in r.get("stems", [])}
    used |= {s["id"] for s in manifest["scores"]}
    taken = {name.lower() for name, _, _ in ref.files}
    names = _gather_tracks(parts, report)
    stems, audio, ids = _render_stems(parts, names, used, taken, audio_format, work, report)
    root = stems[0]
    entries = manifest.setdefault("entries", {})

    def add_entry(name: str, path: Path) -> None:
        ref.files.append((name, path, False))
        entries[name] = {"size": path.stat().st_size, "sha256": sha256_file(path)}

    def add_json(name: str, doc: dict, file: str) -> None:
        path = work / file
        path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
        add_entry(name, path)

    sync = _stem_sync(ref, timeline, root["id"], work, report)
    scores, pdfs, points = _scores(parts, title, per_page, quality, used, work, report)
    if any(path.lower() in taken for path, _, _ in pdfs):
        raise PackError("the pack already has a file with the name of one of Jammit's scores")
    manifest["scores"] += scores
    ref.files += pdfs + audio
    for name, path in sync.values():
        add_entry(name, path)
    root["sync"] = {score: name for score, (name, _) in sync.items()}
    for n, (sid, doc) in enumerate(points.items()):
        root["sync"][sid] = f"sync/{root['id']}-{sid}.json"
        add_json(root["sync"][sid], {**doc, "recording": root["id"]}, f"sync-pdf-{n}.json")

    beats = _beats(parts, report)
    if beats:
        root["beats"] = f"beats/{root['id']}.json"
        add_json(root["beats"], {**beats, "recording": root["id"]}, "beats-combined.json")
    tones, patches = _tones(parts, ids, report)
    if tones:
        root["tones"] = f"tones/{root['id']}.json"
        add_json(root["tones"], tones, "tones-combined.json")
        for n, (name, data) in enumerate(patches.items()):
            path = work / f"patch-{n}"
            path.write_bytes(data)
            ref.files.append((name, path, False))

    manifest["recordings"] = stems + manifest["recordings"]
    return {stem["id"] for stem in stems}


def combine(songs: Sequence[Sequence[Jcf]], title: str, reference: Path, out: Path, audio_format: str = "m4a",
            recording: str | None = None, keep_reference: bool = False, systems_per_page: int = 7,
            quality: int = 90) -> Report:
    """Writes `out`: the score of the reference (.mpak or .gp) of the whole song `title`, with the stems of its parts as
    recordings. `songs` holds the folders of each part, the primary one first. With `keep_reference`, the reference's own
    recordings and the audio in its score stay too."""
    if audio_format not in AUDIO_FORMATS:
        raise ValueError(f"unsupported audio format {audio_format!r}; expected one of {', '.join(AUDIO_FORMATS)}")
    if out.resolve() == reference.resolve():
        raise PackError("the output would overwrite the reference file; choose another name")
    parts = [SongPart(list(folders)) for folders in songs]
    report = Report(warnings=[w for p in parts for w in p.folders[0].warnings])
    with tempfile.TemporaryDirectory(prefix="jcf2mpak-") as tmp:
        work = Path(tmp)
        try:
            if reference.suffix.lower() == ".gp":
                if recording:
                    raise PackError("--recording applies only to an .mpak reference")
                ref = _from_gp(reference, parts[0].folders[0], work, report)
                ref.manifest["song"]["title"] = title
            else:
                ref = _from_mpak(reference, recording, work)
        except GpError as e:
            raise PackError(str(e)) from e
        audio = decode(ref.audio)
        lead = round(ref.offset_ms * ANALYSIS_RATE / 1000)
        audio = np.concatenate([np.zeros(max(lead, 0), np.float32), audio[max(-lead, 0):]])
        _place_all(parts, audio, _score_bars(ref), report)
        _check_order(parts, len(audio) / ANALYSIS_RATE, report)
        timeline = _lay_out(parts, report)
        stems = _add(ref, parts, timeline, title, audio_format, work, report, systems_per_page, quality)
        manifest = ref.manifest
        if not keep_reference:
            _remove_existing(ref, stems, report)
            try:
                _strip_scores(ref, work, report)
            except GpError as e:
                raise PackError(str(e)) from e
            if reference.suffix.lower() == ".gp":  # a new pack: its id comes from the score that is in it
                manifest["id"] = derived_pack_id(manifest["scores"][0]["sha256"])
        manifest["generator"] = {"name": "jammit-to-mpak", "version": __version__}
        partial = out.with_name(out.name + ".part")
        try:
            with MpakWriter(partial) as z:
                z.add_json("manifest.json", manifest, indent=2)
                for name, path, store in ref.files:
                    z.add_file(name, path, store)
            partial.replace(out)
        finally:
            partial.unlink(missing_ok=True)
    return report

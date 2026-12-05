"""Adds the Jammit stems of a song to a Music Pack that holds a Guitar Pro score and its synced audio.

The reference is either an .mpak with a `gp` score, or a `.gp` file with embedded audio. Jammit's audio is written as it
is, as stem recordings, first in the pack. For the Guitar Pro score their sync points are the reference's, moved onto
Jammit's timeline (see `align.py`). Jammit's notation follows as PDF scores with its own cursor data. The score, the
reference's recordings are then removed, and so is the audio that a `.gp` score carries, unless they are to be kept:
then the score, the audio and the sync files of the reference are not changed.
"""
from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Sequence

import numpy as np

from . import __version__
from .align import ANALYSIS_RATE, Alignment, decode, find_alignment
from .audio import AUDIO_FORMATS, convert_audio, duration_ms, render_mix
from .convert import Report, _check_companions, beat_times_ms, build_scores, instrument_of, slug
from .gp import MIME, GpError, played_bars, read_gp, strip_audio
from .jcf import Jcf, Track
from .mpak_writer import MpakWriter, derived_pack_id, sha256_file
from .sections import convert_sections

_GP_FORMATS = {"gp", "gp3", "gp4", "gp5", "gpx"}
_FULL_MIX_ROLES = ("original", "alternate")


class PackError(Exception):
    pass


def _is_band(track: Track) -> bool:
    return track.title.strip().lower() == "band"


def _audio_tracks(jcf: Jcf) -> list[Track]:
    return [t for t in jcf.tracks if t.cls == "JMFileTrack" and jcf.audio(t.identifier)]


# --- the reference ------------------------------------------------------------------------------------------------

class _Reference:
    """The pack being added to: its manifest, the other entries to keep, and the audio of the full mix."""

    def __init__(self, manifest: dict, recording: dict):
        self.manifest = manifest
        self.recording = recording
        self.files: list[tuple[str, Path, bool]] = []  # (archive name, file, store)
        self.audio: Path | None = None
        self.offset_ms = 0  # where the audio starts on the recording's timeline
        self.embedded_sync: tuple[str, Path] | None = None  # points read from the .gp, for the stems only
        self.embedded_score = ""


def _safe_name(name: str) -> str:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise PackError(f"unsafe path in the pack: {name}")
    return name


def _pick_recording(manifest: dict, wanted: str | None) -> dict:
    recordings = manifest.get("recordings") or []
    if wanted:
        hit = next((r for r in recordings if r.get("id") == wanted), None)
        if not hit:
            raise PackError(f"no recording '{wanted}'; the pack has {', '.join(r['id'] for r in recordings) or 'none'}")
        if hit.get("role") not in _FULL_MIX_ROLES:
            raise PackError(f"recording '{wanted}' is a {hit.get('role')} recording; the stems add up to the full mix, "
                            "so align to an original or alternate recording")
        return hit
    for role in _FULL_MIX_ROLES:
        for r in recordings:
            if r.get("role") == role and any(s.get("type") in ("file", "embedded") for s in r.get("sources", [])):
                return r
    raise PackError("the pack has no original (full mix) recording with audio in it")


def _from_mpak(path: Path, wanted: str | None, work: Path) -> _Reference:
    try:
        zf = zipfile.ZipFile(path)
        manifest = json.loads(zf.read("manifest.json"))
    except (OSError, zipfile.BadZipFile, KeyError, ValueError) as e:
        raise PackError(f"{path.name}: not a readable .mpak ({e})") from e
    with zf:
        if manifest.get("format") != "mpak":
            raise PackError(f"{path.name}: not an mpak manifest")
        if not any(s.get("format") in _GP_FORMATS for s in manifest.get("scores", [])):
            raise PackError(f"{path.name}: has no Guitar Pro score")
        recording = _pick_recording(manifest, wanted)
        if recording.get("stems") or any(r.get("role") == "stem" for r in manifest["recordings"]):
            raise PackError(f"{path.name}: the pack already has stems")
        ref = _Reference(manifest, recording)
        extracted: dict[str, Path] = {}
        for i, info in enumerate(zf.infolist()):
            if info.is_dir() or info.filename == "manifest.json":
                continue
            name = _safe_name(info.filename)
            dst = work / f"keep-{i}{PurePosixPath(name).suffix}"
            with zf.open(info) as src, open(dst, "wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
            extracted[name] = dst
            ref.files.append((name, dst, info.compress_type == zipfile.ZIP_STORED))

    for source in recording.get("sources", []):
        if source.get("type") == "file" and source.get("path") in extracted:
            ref.audio = extracted[source["path"]]
        elif source.get("type") == "embedded":
            score_id = source.get("score") or manifest["scores"][0]["id"]
            score = next((s for s in manifest["scores"] if s["id"] == score_id), None)
            if not score or score.get("path") not in extracted:
                continue
            gp = read_gp(extracted[score["path"]])
            if not gp.audio:
                continue
            ref.audio = gp.extract_audio(extracted[score["path"]], work / f"embedded{gp.audio.suffix}")
            ref.offset_ms = int(source.get("offsetMs", 0))
            if not _resolve_sync(ref, score_id) and gp.points:
                path = work / "sync-embedded.json"
                path.write_text(json.dumps({"version": 1, "recording": recording["id"], "score": score_id,
                                            "anchorType": "bar", "points": gp.points}), encoding="utf-8")
                ref.embedded_sync = ("x-embedded-sync", path)
                ref.embedded_score = score_id
            return ref
        else:
            continue
        ref.offset_ms = int(source.get("offsetMs", 0))
        return ref
    raise PackError(f"{path.name}: recording '{recording['id']}' holds no audio (a video or web address cannot be "
                    "aligned against); use a pack or .gp file with the audio in it")


def _from_gp(path: Path, jcf: Jcf, work: Path, report: Report) -> _Reference:
    """A new pack around a .gp file: the score as it is, its embedded audio as the mix, and its sync points."""
    gp = read_gp(path)
    if not gp.audio:
        raise PackError(f"{path.name}: has no embedded audio")
    mime = MIME.get(gp.audio.suffix)
    if not mime:
        raise PackError(f"{path.name}: unsupported embedded audio type '{gp.audio.suffix}'")
    audio = gp.extract_audio(path, work / f"embedded{gp.audio.suffix}")
    name = f"{path.stem}.gp"
    score = {"id": "main", "path": f"score/{name}", "format": "gp", "sha256": sha256_file(path),
             "size": path.stat().st_size, "name": path.name}
    sources = [{"type": "file", "path": f"audio/mix{gp.audio.suffix}", "mime": mime, "sha256": sha256_file(audio),
                "size": audio.stat().st_size, "derivedFrom": "gp"},
               {"type": "embedded", "id": "gp", "score": "main"}]
    recording = {"id": "mix", "role": "original", "label": "Full mix", "sources": sources}
    song = {"title": str(jcf.info.get("title") or gp.title or path.stem)}
    if jcf.info.get("artist") or gp.artist:
        song["artist"] = str(jcf.info.get("artist") or gp.artist)
    for src, dst in (("album", "album"), ("genre", "genre"), ("writtenBy", "composer")):
        if jcf.info.get(src):
            song[dst] = str(jcf.info[src])
    manifest = {"format": "mpak", "version": 1, "id": derived_pack_id(score["sha256"]), "song": song,
                "scores": [score], "recordings": [recording]}
    ref = _Reference(manifest, recording)
    ref.audio = audio
    ref.files = [(score["path"], path, False), (sources[0]["path"], audio, True)]
    if gp.points:
        doc = {"version": 1, "recording": "mix", "score": "main", "anchorType": "bar", "points": gp.points}
        sync = work / "sync-mix.json"
        sync.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
        recording["sync"] = {"main": "sync/mix.json"}
        ref.files.append(("sync/mix.json", sync, False))
        manifest["entries"] = {"sync/mix.json": {"size": sync.stat().st_size, "sha256": sha256_file(sync)}}
        report.carried.append(f"sync from the .gp file: {len(gp.points)} points")
    else:
        report.warnings.append("the .gp file has no sync points: the cursor will not follow the audio")
    return ref


# --- the sync points ----------------------------------------------------------------------------------------------

def _resolve_sync(ref: _Reference, score_id: str) -> tuple[dict, int] | None:
    """The sync file that the reference recording uses for a score, and the offset to add (SPEC section 9)."""
    by_id = {r["id"]: r for r in ref.manifest["recordings"]}
    paths = {name: path for name, path, _ in ref.files}
    if ref.embedded_sync:
        paths[ref.embedded_sync[0]] = ref.embedded_sync[1]
    recording, offset, seen = ref.recording, 0, set()
    while recording and recording["id"] not in seen:
        seen.add(recording["id"])
        name = (recording.get("sync") or {}).get(score_id)
        if not name and recording is ref.recording and ref.embedded_sync and score_id == ref.embedded_score:
            name = ref.embedded_sync[0]
        if name:
            try:
                return json.loads(paths[name].read_text(encoding="utf-8")), offset
            except (KeyError, ValueError) as e:
                raise PackError(f"the sync file {name} is missing or unreadable") from e
        offset += int(recording.get("syncOffsetMs", 0))
        recording = by_id.get(recording.get("syncFrom"))
    return None


def _clock(seconds: float) -> str:
    s = max(round(seconds), 0)
    return f"{s // 60}:{s % 60:02d}"


def _as_bar_points(times: list[int], played: list[tuple[int, int]], label: str, report: Report) -> list[dict]:
    """Bar times that start before the audio, as points that name their bar, so that the early ones can be left out.
    `played` names the bar of each time. The
    bar that is playing when the audio starts keeps a point there, part of the way through it."""
    first = next((i for i, t in enumerate(times) if t >= 0), len(times))

    def point(i: int, ms: int, **more) -> dict:
        bar, occurrence = played[i]
        return {"timeMs": ms, "bar": bar, **({"occurrence": occurrence} if occurrence else {}), **more}

    points = [point(i, t) for i, t in enumerate(times) if t >= 0]
    inside = first < len(times) and times[first] > 0
    if inside:
        before, after = times[first - 1], times[first]
        points.insert(0, point(first - 1, 0, pos=round(-before / (after - before), 4)))
    left_out = first - 1 if inside else first
    report.warnings.append(f"{label}: the song starts {-times[0] / 1000:.2f} s before Jammit's audio does; "
                           + (f"{left_out} bars before it are left out" if left_out else "its first bar is cut short"))
    return points


def _move_points(doc: dict, offset_ms: int, a: Alignment, label: str, report: Report,
                 played: list[tuple[int, int]] | None = None) -> list:
    """The points of a sync file on the stems' timeline, in the form they came in. `played` is the score's bars in the order
    they are played (`played_bars`), so that bar times can be turned into points that name their bar."""
    def move(ms: float) -> int:
        return round(a.to_source((ms + offset_ms) / 1000) * 1000)

    points = doc.get("points") or []
    if points and not isinstance(points[0], dict):  # bar times: the n-th number is the n-th played bar
        # A reader ignores the whole of a list that is longer than the score (SPEC section 9.1). One time too many is
        # where the last bar ends; more than that is another bar layout, which cutting the end off would not mend.
        if played and len(points) == len(played) + 1:
            points = points[:-1]
            report.warnings.append(f"{label}: the reference lists one bar time more than the score plays bars; the "
                                   "last is left out")
        elif played and len(points) > len(played):
            report.warnings.append(f"{label}: the reference lists {len(points)} bar times and the score plays "
                                   f"{len(played)} bars: a reader will ignore them all")
        times = [move(t * 1000) for t in points]
        # A number cannot be left out without moving every later one to the bar before it.
        early = times[0] < -100
        # A list with more times than the score has bars is for another layout, and a reader ignores the whole of it
        # (SPEC section 9.1): its times must not be given bar numbers.
        if early and len(times) > len(played or []):
            raise PackError(f"{label}: the song starts {-times[0] / 1000:.2f} s before Jammit's audio does, so its "
                            "first bar times have no place on the stems")
        if not early:
            times[0] = max(times[0], 0)
        same = 0
        for i in range(1, len(times)):
            if times[i] <= times[i - 1]:
                if points[i] < points[i - 1]:
                    raise PackError(f"{label}: the bar times do not stay in order on the stems' timeline")
                times[i] = times[i - 1] + 1  # the reference gives several bars one time: keep them in order
                same += 1
        if same:
            report.warnings.append(f"{label}: {same} bars have the same time as the bar before in the reference; "
                                   "they are set 1 ms apart")
        return _as_bar_points(times, played, label, report) if early else [t / 1000 for t in times]
    moved = [{**p, "timeMs": move(p["timeMs"])} for p in points]
    kept = [p for p in moved if p["timeMs"] >= 0]
    if len(kept) < len(moved):
        report.warnings.append(f"{label}: {len(moved) - len(kept)} sync points before Jammit's audio starts are left out")
    return kept


def _stem_sync(ref: _Reference, a: Alignment, root: str, work: Path, report: Report) -> dict[str, tuple[str, Path]]:
    """The sync files of the stems: the reference recording's, moved. Maps a score id to (archive name, file)."""
    out = {}
    for i, score in enumerate(ref.manifest["scores"]):
        found = _resolve_sync(ref, score["id"])
        if not found:
            continue
        doc, offset = found
        file = next((path for name, path, _ in ref.files if name == score.get("path")), None)
        points = _move_points(doc, offset, a, f"sync for '{score['id']}'", report,
                              played=played_bars(file) if file is not None else None)
        if not points:
            continue
        # videoId names the video that the times were made against, which is not what they are for now.
        new = {**{k: v for k, v in doc.items() if k != "videoId"}, "recording": root, "score": score["id"],
               "points": points}
        path = work / f"sync-stems-{i}.json"
        path.write_text(json.dumps(new, separators=(",", ":")), encoding="utf-8")
        out[score["id"]] = (f"sync/{root}-{score['id']}.json", path)
        report.carried.append(f"sync for '{score['id']}': {len(points)} points moved onto the stems")
    if not out:
        raise PackError(f"recording '{ref.recording['id']}' has no sync points to carry over to the stems")
    return out


# --- the stems ----------------------------------------------------------------------------------------------------

def _stem_parts(jcf: Jcf, companions: list[Jcf], report: Report) -> list[tuple[str, str, list[tuple[Path, float]]]]:
    """(label, instrument, [(file, gain)]) for each stem: every part of every folder, and `Other` when needed."""
    parts = []
    for folder in [jcf, *companions]:
        notated = {t.identifier for t in folder.tracks if folder.strips(t.identifier, "n")}
        for t in _audio_tracks(folder):
            if not _is_band(t):
                instrument = (instrument_of(folder) if t.identifier in notated else None) or "other"
                parts.append((t.title, instrument, [(folder.audio(t.identifier), 1.0)]))
    checked = Report()
    residual = _check_companions(jcf, companions, checked)
    report.carried += checked.carried
    report.warnings += checked.warnings
    report.dropped += [f"{instrument_of(c) or 'other'} folder: its Band track (its stems stand in for it)" for c in companions]
    if residual:
        parts.append(("Other", "other", residual[0]))
    if not parts:
        raise PackError("the folders hold no stems")
    return parts


def _align(jcf: Jcf, ref: _Reference, work: Path, report: Report) -> Alignment:
    """Where Jammit's full mix sits on the reference recording's timeline."""
    reference = decode(ref.audio)
    lead = round(ref.offset_ms * ANALYSIS_RATE / 1000)
    reference = np.concatenate([np.zeros(max(lead, 0), np.float32), reference[max(-lead, 0):]])
    tracks = _audio_tracks(jcf)
    if not any(_is_band(t) for t in tracks):
        raise PackError("the first folder has no Band track, so Jammit's full mix cannot be made")
    parts = [decode(jcf.audio(t.identifier)) for t in tracks]
    source = np.zeros(max(map(len, parts)), np.float32)
    for part in parts:
        source[:len(part)] += part
    a = find_alignment(reference, source)
    report.carried.append(f"alignment: the reference is {a.offset:+.3f} s from Jammit's audio at its start and runs "
                          f"{a.drift * 100:+.4f}% longer")
    if a.speeds[0] != a.speeds[1]:  # not for two straight lines of one speed with a jump between them
        report.carried.append(f"alignment: the speed varies, from {a.speeds[0] * 100:+.2f}% to "
                              f"{a.speeds[1] * 100:+.2f}%, and is followed along the song")
    for at, size in a.jumps:
        report.carried.append(f"alignment: the delay jumps by {size:+.3f} s at {_clock(at)} of Jammit's audio, as at an "
                              "edit in one of the two, and is followed")
    report.carried.append(f"alignment fit: {a.windows} of {a.total} windows, {a.error_ms:.1f} ms RMS, "
                          f"{a.worst_ms:.1f} ms at worst")
    if a.error_ms > 10:
        report.warnings.append(f"the speed of the two recordings wanders: expect errors of up to {a.worst_ms:.0f} ms")
    if a.unfit:
        where = ", ".join(f"{_clock(first)} to {_clock(last)}" for first, last in a.unfit)
        report.warnings.append(f"the cursor may be off in places: the audio does not fit around {where}")
    return a


def _add_stems(jcf: Jcf, companions: list[Jcf], ref: _Reference, a: Alignment, audio_format: str, work: Path,
               report: Report, systems_per_page: int, quality: int) -> set[str]:
    """Adds Jammit's audio, as it is, as stem recordings at the front of the pack, with the beats and the moved sync."""
    manifest = ref.manifest
    used = {r["id"] for r in manifest["recordings"]}
    used |= {s["id"] for r in manifest["recordings"] for s in r.get("stems", [])}
    used |= {s["id"] for s in manifest["scores"]}
    taken = {name.lower() for name, _, _ in ref.files}
    mime, _ = AUDIO_FORMATS[audio_format]
    stems = []
    for label, instrument, files in _stem_parts(jcf, companions, report):
        sid = slug(label, used)
        while f"audio/stem-{sid}.{audio_format}" in taken:
            sid = slug(label, used)
        path = work / f"stem-{sid}.{audio_format}"
        if len(files) == 1:
            convert_audio(files[0][0], path, audio_format)
        else:
            render_mix(files, path, audio_format)
        name = f"audio/stem-{sid}.{audio_format}"
        ref.files.append((name, path, True))
        source = {"type": "file", "path": name, "mime": mime, "durationMs": duration_ms(path),
                  "sha256": sha256_file(path), "size": path.stat().st_size}
        stems.append({"id": sid, "role": "stem", "label": label, "stem": {"instrument": instrument},
                      "sources": [source]})
        report.carried.append(f"recording '{label}' (stem), {source['durationMs'] / 1000:.1f} s")

    root = stems[0]
    for stem in stems[1:]:
        stem["syncFrom"] = root["id"]
    entries = manifest.setdefault("entries", {})

    def add_entry(name: str, path: Path) -> None:
        ref.files.append((name, path, False))
        entries[name] = {"size": path.stat().st_size, "sha256": sha256_file(path)}

    sync = _stem_sync(ref, a, root["id"], work, report)

    # Jammit's own notation, after the Guitar Pro score. Its cursor data is on the stems' timeline already.
    for i, folder in enumerate([jcf, *companions]):
        folder_work = work / f"scores-{i}"
        folder_work.mkdir()
        scores, pdfs, points = build_scores(folder, beat_times_ms(folder.beats), systems_per_page, quality,
                                            folder_work, report, used)
        for entry, pdf in zip(scores, pdfs):
            if entry["path"].lower() in taken:
                raise PackError(f"the pack already has a file {entry['path']}")
            manifest["scores"].append(entry)
            ref.files.append((entry["path"], pdf, False))
        for sid, doc in points.items():
            path = folder_work / f"sync-{sid}.json"
            path.write_text(json.dumps({**doc, "recording": root["id"]}, separators=(",", ":")), encoding="utf-8")
            sync[sid] = (f"sync/{root['id']}-{sid}.json", path)

    for name, path in sync.values():
        add_entry(name, path)
    root["sync"] = {score: name for score, (name, _) in sync.items()}

    # Jammit's own beat grid: it is on the stems' timeline already.
    times = beat_times_ms(jcf.beats)
    if times:
        doc = {"version": 1, "recording": root["id"], "beats": [
            {"timeMs": t, **({"downbeat": True} if b.get("isDownbeat") else {})} for t, b in zip(times, jcf.beats)]}
        sections, warnings = convert_sections(jcf.sections, times)
        if sections:
            doc["sections"] = sections
        report.warnings += warnings
        path = work / "beats-stems.json"
        path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
        root["beats"] = f"beats/{root['id']}.json"
        add_entry(root["beats"], path)
        report.carried.append(f"beats: {len(times)} beats, {len(sections)} sections")

    # The first recording is the default (SPEC section 7); stems that are first are played together (section 8).
    manifest["recordings"] = stems + manifest["recordings"]
    return {stem["id"] for stem in stems}


def _remove_existing(ref: _Reference, stems: set[str], report: Report) -> None:
    """Takes every recording that the reference had out of the pack, with the files that only they used."""
    manifest = ref.manifest

    def used_by(recording: dict) -> set[str]:
        return {s["path"] for s in recording.get("sources", []) if s.get("path")} \
            | set((recording.get("sync") or {}).values()) | ({recording["beats"]} if recording.get("beats") else set())

    old = [r for r in manifest["recordings"] if r["id"] not in stems]
    manifest["recordings"] = [r for r in manifest["recordings"] if r["id"] in stems]
    gone = set().union(*map(used_by, old)) - set().union(*map(used_by, manifest["recordings"]))
    ref.files = [f for f in ref.files if f[0] not in gone]
    for name in gone:
        manifest.get("entries", {}).pop(name, None)
    for recording in old:
        report.carried.append(f"removed recording '{recording.get('label') or recording['id']}'")


def _strip_scores(ref: _Reference, work: Path, report: Report) -> None:
    """Takes the embedded audio, and the sync points that belong to it, out of the .gp scores and their alternates.
    The bars are untouched, so sync points against the score still apply (SPEC section 11, "Changing a score")."""
    scores = [s for score in ref.manifest["scores"] for s in (score, *score.get("alternates", []))]
    for i, score in enumerate(scores):
        index = next((n for n, f in enumerate(ref.files) if f[0] == score.get("path")), None)
        if index is None or not score["path"].lower().endswith(".gp"):
            continue
        name, path, store = ref.files[index]
        stripped = work / f"stripped-{i}.gp"
        removed = strip_audio(path, stripped)
        if not removed:
            continue
        ref.files[index] = (name, stripped, store)
        score["sha256"], score["size"] = sha256_file(stripped), stripped.stat().st_size
        report.carried.append(f"score '{score.get('label') or score.get('id', name)}': removed its embedded audio "
                              f"and {removed.points} sync points")


def build(jcf: Jcf, companions: Sequence[Jcf], reference: Path, out: Path, audio_format: str = "m4a",
          recording: str | None = None, keep_reference: bool = False, systems_per_page: int = 7,
          quality: int = 90) -> Report:
    """Writes `out`: the score of the reference (.mpak or .gp) with the stems of `jcf` and `companions` as recordings.
    With `keep_reference`, the reference's own recordings and the audio in its score stay too."""
    if audio_format not in AUDIO_FORMATS:
        raise ValueError(f"unsupported audio format {audio_format!r}; expected one of {', '.join(AUDIO_FORMATS)}")
    if out.resolve() == reference.resolve():
        raise PackError("the output would overwrite the reference file; choose another name")
    report = Report(warnings=list(jcf.warnings))
    with tempfile.TemporaryDirectory(prefix="jcf2mpak-") as tmp:
        work = Path(tmp)
        try:
            if reference.suffix.lower() == ".gp":
                if recording:
                    raise PackError("--recording applies only to an .mpak reference")
                ref = _from_gp(reference, jcf, work, report)
            else:
                ref = _from_mpak(reference, recording, work)
        except GpError as e:
            raise PackError(str(e)) from e
        a = _align(jcf, ref, work, report)
        stems = _add_stems(jcf, list(companions), ref, a, audio_format, work, report, systems_per_page, quality)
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
        part = out.with_name(out.name + ".part")
        try:
            with MpakWriter(part) as z:
                z.add_json("manifest.json", manifest, indent=2)
                for name, path, store in ref.files:
                    z.add_file(name, path, store)
            part.replace(out)
        finally:
            part.unlink(missing_ok=True)
    return report

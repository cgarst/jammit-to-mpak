"""Reads what is needed from a Guitar Pro 7 or later file (`.gp`): the embedded audio and its sync points.

A `.gp` file is a zip. `Content/score.gpif` is XML; its `BackingTrack` names an asset, and the asset a file in the zip.
Sync points are master track automations. A point's place in the audio is `FrameOffset - FramePadding`, in frames of
44.1 kHz whatever the rate of the audio file (as alphaTab reads it).

`strip_audio` takes the embedded audio and its sync points out again. It cuts those elements out of the XML text and
leaves every other byte, because writing the XML again would lose the CDATA sections that Guitar Pro writes.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

_FRAME_RATE = 44100
MIME = {".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".flac": "audio/flac", ".wav": "audio/wav",
        ".m4a": "audio/mp4", ".aac": "audio/aac"}


class GpError(Exception):
    pass


@dataclass
class GpAudio:
    entry: str    # the audio's name inside the .gp zip
    suffix: str


@dataclass
class GpFile:
    title: str
    artist: str
    audio: GpAudio | None
    points: list[dict]  # Music Pack `bar` sync points on the embedded audio's timeline

    def extract_audio(self, gp_path: Path, dst: Path) -> Path:
        with zipfile.ZipFile(gp_path) as zf, zf.open(self.audio.entry) as src, open(dst, "wb") as out:
            while chunk := src.read(1 << 20):
                out.write(chunk)
        return dst


def read_gp(path: Path) -> GpFile:
    try:
        with zipfile.ZipFile(path) as zf:
            root = ElementTree.fromstring(zf.read("Content/score.gpif"))
            names = set(zf.namelist())
    except (OSError, KeyError, zipfile.BadZipFile, ElementTree.ParseError) as e:
        raise GpError(f"{path.name}: not a readable Guitar Pro 7 (.gp) file ({e})") from e

    def text(node, tag: str) -> str:
        return (node.findtext(tag) or "").strip() if node is not None else ""

    def number(node, tag: str) -> float:
        try:
            return float(text(node, tag) or 0)
        except ValueError as e:
            raise GpError(f"{path.name}: {tag} is not a number") from e

    backing = root.find("BackingTrack")
    audio = None
    if text(backing, "Source") == "Local" and text(backing, "Enabled").lower() == "true":
        wanted = text(backing, "AssetId")
        for asset in root.iterfind("Assets/Asset"):
            entry = text(asset, "EmbeddedFilePath")
            if asset.get("id") == wanted and entry in names:
                audio = GpAudio(entry, PurePosixPath(entry).suffix.lower())
    padding = number(backing, "FramePadding") if backing is not None else 0

    points = []
    for automation in root.iterfind("MasterTrack/Automations/Automation"):
        if text(automation, "Type") != "SyncPoint":
            continue
        value = automation.find("Value")
        if value is None or value.find("FrameOffset") is None:
            continue
        time_ms = round((number(value, "FrameOffset") - padding) / _FRAME_RATE * 1000)
        if time_ms < 0:
            continue
        point = {"timeMs": time_ms, "bar": int(number(value, "BarIndex")),
                 "occurrence": int(number(value, "BarOccurrence"))}
        position = number(automation, "Position")
        if position:
            point["pos"] = min(max(position, 0.0), 1.0)
        points.append(point)
    points.sort(key=lambda p: p["timeMs"])
    score = root.find("Score")
    return GpFile(text(score, "Title"), text(score, "Artist"), audio, points)


def played_bars(path: Path) -> list[tuple[int, int]]:
    """The bars of a `.gp` score in the order they are played, with its repeats and alternate endings expanded (SPEC
    section 9.1): (index in the file, pass through that bar from 0). Empty for a score that has jumps, such as a D.S.,
    or a repeat that cannot be placed, or that cannot be read."""
    try:
        with zipfile.ZipFile(path) as zf:
            root = ElementTree.fromstring(zf.read("Content/score.gpif"))
        marks = []  # of each bar: opens a repeat, the passes its closing asks for (None: it closes none), its endings
        for bar in root.findall("MasterBars/MasterBar"):
            if bar.find("Directions") is not None:
                return []
            repeat = bar.find("Repeat")
            opens = repeat is not None and repeat.get("start") == "true"
            count = int(repeat.get("count") or 0) if repeat is not None and repeat.get("end") == "true" else None
            marks.append((opens, count, {int(n) for n in (bar.findtext("AlternateEndings") or "").split()}))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, ElementTree.ParseError):
        return []
    played: list[tuple[int, int]] = []
    passes = [0] * len(marks)
    start, turn, closed, i = 0, 1, False, 0  # `turn` is the pass through the repeat that starts at bar `start`
    # `closed`: that repeat has had its last pass
    held: set[int] = set()  # the endings of a bracket that runs on over unmarked bars, up to the bar that closes the repeat
    while i < len(marks):
        opens, count, marked = marks[i]
        if opens and i != start:
            start, turn, closed, held = i, 1, False, set()
        endings = marked or held
        if marked:
            held = set() if closed else marked  # after the last pass, only the marked bar is known to be in the ending
        if closed and count is not None and not endings:
            return []  # a second closing with no opening of its own
        if closed and not endings:
            turn = 1  # past the last of the endings that follow the repeat
        if not endings or turn in endings:
            played.append((i, passes[i]))
            passes[i] += 1
        if count is not None:
            held = set()
            if turn < count:  # also from an ending that this pass leaves out, as in "1 3" followed by a closing "2"
                turn, closed, i = turn + 1, False, start
                continue
            closed = True
        i += 1
    return played


def played_beats(path: Path) -> list[int]:
    """The number of beats of each bar of a `.gp` score, in the order of `played_bars`. A compound time counts its
    dotted beats: 2 for 6/8."""
    try:
        with zipfile.ZipFile(path) as zf:
            root = ElementTree.fromstring(zf.read("Content/score.gpif"))
        signatures = [tuple(int(x) for x in (bar.findtext("Time") or "4/4").split("/"))
                      for bar in root.findall("MasterBars/MasterBar")]
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, ElementTree.ParseError):
        return []
    counts = [n // 3 if d >= 8 and n > 3 and n % 3 == 0 else n for n, d in signatures]
    return [counts[bar] for bar, _ in played_bars(path)]


@dataclass
class Stripped:
    audio: str      # the name of the audio file taken out of the .gp zip
    points: int     # sync points taken out


def strip_audio(src: Path, dst: Path) -> Stripped | None:
    """Writes `dst`: the .gp file `src` without its embedded audio, backing track and sync points. Nothing else in it
    changes. Returns None, and writes nothing, when it carries no audio."""
    try:
        with zipfile.ZipFile(src) as zf:
            gpif = zf.read("Content/score.gpif").decode("utf-8")
            root = ElementTree.fromstring(gpif.encode("utf-8"))
            names = set(zf.namelist())
            wanted = (root.findtext("BackingTrack/AssetId") or "").strip()
            asset = next((a for a in root.iterfind("Assets/Asset") if a.get("id") == wanted), None)
            entry = (asset.findtext("EmbeddedFilePath") or "").strip() if asset is not None else ""
            if entry not in names:
                return None

            gpif = _cut(gpif, "BackingTrack")
            gpif = _cut(gpif, "Asset", lambda block: re.match(rf'<Asset\s+id="{re.escape(wanted)}"', block) is not None)
            gpif = re.sub(r"[ \t]*<Assets>\s*</Assets>\r?\n?", "", gpif)
            before = gpif.count("<Type>SyncPoint</Type>")
            gpif = _cut(gpif, "Automation", lambda block: "<Type>SyncPoint</Type>" in block)

            left = ElementTree.fromstring(gpif.encode("utf-8"))
            others = {(a.findtext("EmbeddedFilePath") or "").strip() for a in left.iterfind("Assets/Asset")}
            if left.find("BackingTrack") is not None or "<Type>SyncPoint</Type>" in gpif or entry in others:
                raise GpError(f"{src.name}: could not take the audio out of the score; its XML is laid out unexpectedly")

            with zipfile.ZipFile(dst, "w") as out:
                for info in zf.infolist():
                    if info.filename == entry:
                        continue
                    data = zf.read(info)
                    if info.filename == "Content/score.gpif":
                        data = gpif.encode("utf-8")
                    elif info.filename == "meta.json":
                        data = re.sub(rb'("hasAudio"\s*:\s*)true', rb"\1false", data)
                    out.writestr(info, data)
    except (OSError, KeyError, zipfile.BadZipFile, ElementTree.ParseError, UnicodeDecodeError) as e:
        raise GpError(f"{src.name}: not a readable Guitar Pro 7 (.gp) file ({e})") from e
    return Stripped(entry, before)


def _cut(xml: str, tag: str, when=lambda block: True) -> str:
    """`xml` without the `tag` elements (with their line) that `when` accepts. For elements that do not nest."""
    pattern = rf"[ \t]*(<{tag}(?:\s[^>]*)?>(?:(?!</{tag}>).)*</{tag}>)\r?\n?"
    return re.sub(pattern, lambda m: "" if when(m.group(1)) else m.group(0), xml, flags=re.S)

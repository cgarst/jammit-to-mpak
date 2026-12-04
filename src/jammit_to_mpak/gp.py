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


def straight_bars(path: Path) -> int:
    """The number of bars of a `.gp` score that plays each of them once, in order: it has no repeats, alternate endings
    or jumps. 0 for a score that does, or that cannot be read."""
    try:
        with zipfile.ZipFile(path) as zf:
            root = ElementTree.fromstring(zf.read("Content/score.gpif"))
    except (OSError, KeyError, zipfile.BadZipFile, ElementTree.ParseError):
        return 0
    bars = root.findall("MasterBars/MasterBar")
    if any(bar.find(tag) is not None for bar in bars for tag in ("Repeat", "AlternateEndings", "Directions")):
        return 0
    return len(bars)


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

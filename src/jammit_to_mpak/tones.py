"""Jammit's amp and effects patches as a Music Pack tone file (SPEC section 7, "Tone file").

`patches.plist` has two keys, `Track_1` and `Track_2`: the first and second audio track of the folder (the tracks that are
not "Band"). Only the guitar folders fill them. Each holds `patchChange_N` entries:

    marker         the name of a section of the song ("Chorus 2"; the names of `sections.py`)
    beat_offset    beats after the start of that section, counted on the beat grid; may be negative (a change just before
                   the section) and may be a string
    ms_offset      always 0 in the files seen; added in milliseconds if it is not
    patchName      the `.L6T` file in the folder that holds the Line 6 patch
    pickupType, pickupPosition   a pickup choice for the guitar; the meaning is not known, so the values are kept as they are

The numbering of the `patchChange_N` keys is not the order in time, so the changes are placed first and then sorted.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .jcf import Jcf
from .sections import _int, section_starts

L6T_FORMAT = "line6-l6t"


def slug_id(text: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()[:56] or "patch"
    name, n = base, 2
    while name in used:
        name, n = f"{base}-{n}", n + 1
    used.add(name)
    return name


def l6t_preset_name(data: bytes) -> str | None:
    """The preset name stored in a Line 6 `.L6T` file (an IFF-style file: its `PINF` chunk holds a UTF-16 name after eight
    bytes of numbers). None when the file does not look like that."""
    try:
        i = data.find(b"PINF")
        if i < 0 or data[:4] != b"FORM":
            return None
        size = int.from_bytes(data[i + 4:i + 8], "big")
        body = data[i + 8:i + 8 + size]
        name = body[8:].decode("utf-16-be", errors="strict").split("\x00", 1)[0].strip()
        return name if name and name.isprintable() else None
    except (ValueError, IndexError):
        return None


def display_names(filenames: list[str]) -> dict[str, str]:
    """A name for each patch file, from the file name: the part that the song's files do not share
    (`All_theheavy_lifting_2chorus.L6T` and `..._main.L6T` become `2chorus` and `main`)."""
    stems = {f: re.sub(r"\.l6t$", "", f, flags=re.I) for f in filenames}
    distinct = sorted(set(stems.values()))
    if len(distinct) > 1:
        cut = len(os.path.commonprefix(distinct))
        cut = max((m.end() for m in re.finditer(r"_", distinct[0][:cut])), default=0)
    else:
        cut = max((m.end() for m in re.finditer(r"_", distinct[0])), default=0) if distinct else 0
    out = {}
    for f, st in stems.items():
        rest = st[cut:].replace("_", " ").strip()
        out[f] = rest or st.replace("_", " ")
    return out


@dataclass
class Tones:
    parts: list[dict] = field(default_factory=list)
    used: set[str] = field(default_factory=set)  # names of the folder's patch files that went into the pack
    carried: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def convert_tones(folder: Jcf, track_recordings: dict[str, tuple[str, str]], times: list[int], instrument: str | None,
                  archive_files: dict[str, Path], plist: dict | None) -> Tones:
    """The tone parts of one folder.

    `track_recordings` maps a track identifier of the folder to the (id, role) of the recording made from it, `times` is the
    folder's beat grid in milliseconds, and `archive_files` holds the patch files already taken into the pack (archive name
    -> source), so that a file two folders share is stored once. `plist` is the folder's `patches.plist`.
    """
    out = Tones()
    if not isinstance(plist, dict):
        return out
    audio = [t for t in folder.tracks if t.cls == "JMFileTrack" and t.title.strip().lower() != "band"]
    index = section_starts(folder.sections)
    by_lower = {n.lower(): n for n in folder.files}
    names = sorted({str(e.get("patchName")) for tr in plist.values() if isinstance(tr, dict)
                    for e in tr.values() if isinstance(e, dict) and e.get("patchName")})
    shown = display_names(names)

    for key in sorted(plist, key=lambda k: _int(str(k).rsplit("_", 1)[-1], 0)):
        changes = plist[key]
        n = _int(str(key).rsplit("_", 1)[-1])
        if not isinstance(changes, dict) or not changes:
            continue
        if n is None or not 1 <= n <= len(audio):
            out.warnings.append(f"patches.plist {key}: the folder has {len(audio)} audio track(s), so these tone changes "
                                "are not carried")
            continue
        track = audio[n - 1]
        if track.identifier not in track_recordings:
            out.warnings.append(f"patches.plist {key}: no recording was made from '{track.title}', so its tone changes "
                                "are not carried")
            continue
        rid, role = track_recordings[track.identifier]
        if not times:
            out.warnings.append(f"patches.plist {key}: there is no beat grid to place the tone changes on")
            continue

        placed: list[tuple[int, int, dict, str]] = []  # (timeMs, order, entry, patch file)
        for cname in sorted(changes, key=lambda c: _int(str(c).rsplit("_", 1)[-1], 0)):
            e = changes[cname]
            if not isinstance(e, dict) or not e.get("patchName"):
                out.warnings.append(f"{track.title}: {cname} names no patch, left out")
                continue
            marker = str(e.get("marker", "")).strip()
            starts = index.get(re.sub(r"\s+", " ", marker).lower())
            if not starts:
                out.warnings.append(f"{track.title}: {cname} counts from '{marker}', which is not a section of the song, left out")
                continue
            if len(starts) > 1:
                out.warnings.append(f"{track.title}: {cname} counts from '{marker}', which names {len(starts)} sections, left out")
                continue
            beat = starts[0] + (_int(e.get("beat_offset"), 0) or 0)
            beat = max(beat, 0)  # a change counted back from the first beat, such as a count-in tone, applies from the start
            if beat >= len(times):
                out.warnings.append(f"{track.title}: {cname} lands on beat {beat}, outside the song, left out")
                continue
            placed.append((times[beat] + (_int(e.get("ms_offset"), 0) or 0), _int(str(cname).rsplit("_", 1)[-1], 0), e, marker))
        if not placed:
            continue
        placed.sort(key=lambda p: (p[0], p[1]))
        # Times strictly increase in a tone file. Of two changes at the same time the later one takes effect.
        kept = []
        for p in placed:
            if kept and kept[-1][0] == p[0]:
                out.warnings.append(f"{track.title}: two tone changes at {p[0]} ms ('{kept[-1][2]['patchName']}' and "
                                    f"'{p[2]['patchName']}'), kept the second")
                kept.pop()
            kept.append(p)

        ids: dict[str, str] = {}
        used_ids: set[str] = set()
        patches = []
        for _, _, e, _ in kept:
            fname = str(e["patchName"])
            if fname in ids:
                continue
            ids[fname] = slug_id(shown.get(fname, fname), used_ids)
            patch: dict = {"id": ids[fname], "name": shown.get(fname, fname)}
            real = by_lower.get(fname.lower())
            if real and (folder.root / real).is_file():
                src = folder.root / real
                data = src.read_bytes()
                notes = l6t_preset_name(data)
                if notes:
                    patch["notes"] = f"Line 6 preset: {notes}"
                arch = f"tones/{real}"
                if arch in archive_files and archive_files[arch] != src and archive_files[arch].read_bytes() != data:
                    stem, dot, ext = real.rpartition(".")
                    arch = f"tones/{stem}-{hashlib.sha256(data).hexdigest()[:8]}{dot}{ext}"
                archive_files.setdefault(arch, src)
                ext = real.rsplit(".", 1)[-1].lower()
                patch["files"] = [{"path": arch, "format": L6T_FORMAT if ext == "l6t" else f"x-jammit-{ext}",
                                   "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}]
                out.used.add(real)
            else:
                out.warnings.append(f"{track.title}: patch file {fname} is not in the folder, the patch has a name only")
            patches.append(patch)

        part: dict = {"instrument": instrument or "guitar", "trackName": track.title}
        if role == "stem":
            part["stem"] = rid
        part["patches"] = patches
        part["changes"] = []
        for t, _, e, marker in kept:
            change: dict = {"timeMs": t, "patch": ids[str(e["patchName"])]}
            if marker:
                change["section"] = marker
            if e.get("pickupType") or e.get("pickupPosition"):
                change["x-jammit-pickup"] = {"type": e.get("pickupType", 0), "position": e.get("pickupPosition", 0)}
            part["changes"].append(change)
        out.parts.append(part)
        out.carried.append(f"tones for '{track.title}': {len(part['changes'])} changes, {len(patches)} patches")
    return out

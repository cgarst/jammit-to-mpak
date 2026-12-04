"""Names for Jammit's section codes (`sections.plist`).

The codes were read off the section titles printed in the notation of real songs, and (5, 6, 10, 12, 14, 15, 16, 42 and 48)
from the section names that the tone changes of `patches.plist` use: in 436 songs, each of those names finds a section of
that code and number in every song that uses it, and no other code does. Codes 0 and 9 are not parts of the
music: they mark the start and the end of the beat grid, so they are left out.
"""
from __future__ import annotations

# code -> (name, Music Pack section type)
SECTION_TYPES: dict[int, tuple[str, str | None]] = {
    1: ("Intro", "intro"),
    2: ("Verse", "verse"),
    3: ("Pre-chorus", "pre-chorus"),
    4: ("Chorus", "chorus"),
    5: ("Solo", "solo"),
    6: ("Bridge", "bridge"),
    7: ("Outro", "outro"),
    8: ("Break", "breakdown"),
    10: ("Post-chorus", "post-chorus"),
    11: ("Instrumental", "instrumental"),
    12: ("Re-intro", "intro"),
    13: ("B-section", "bridge"),
    14: ("Riff", "riff"),
    15: ("Breakdown", "breakdown"),
    16: ("Pre-intro", "intro"),
    17: ("Interlude", "interlude"),
    19: ("Pre-verse", "pre-verse"),
    23: ("C-section", "bridge"),
    24: ("Ending", "outro"),
    25: ("Guitar solo", "solo"),
    26: ("Keyboard solo", "solo"),
    28: ("Drum solo", "solo"),
    30: ("Fade out", "outro"),
    35: ("Count off", None),
    36: ("Transition", "transition"),
    41: ("Vamp", None),
    42: ("Theme", "theme"),
    48: ("Section", None),
}
BOUNDARY_CODES = {0, 9}


def _int(value, default=None):
    """`value` as an int when it is one or a numeric string (plists may store either), else `default`."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def convert_sections(sections: list[dict], beat_times_ms: list[int]) -> tuple[list[dict], list[str]]:
    """The Music Pack `sections` of a beat file, and warnings for what could not be placed."""
    out: list[dict] = []
    warnings: list[str] = []
    # Beats and codes may arrive as strings; unreadable beats sort first and are reported below.
    for s in sorted(sections, key=lambda s: _int(s.get("beat"), -1)):
        code, beat, number = _int(s.get("type"), s.get("type")), _int(s.get("beat")), _int(s.get("number"), 0)
        if code in BOUNDARY_CODES:
            continue
        if beat is None or not 0 <= beat < len(beat_times_ms):
            warnings.append(f"section type {code} names beat {beat}, which does not exist")
            continue
        name, kind = SECTION_TYPES.get(code, (f"Section {code}", None))
        if code not in SECTION_TYPES:
            warnings.append(f"unknown section code {code}, written as '{name}'")
        entry = {"name": f"{name} {number}" if number else name, "timeMs": beat_times_ms[beat]}
        if kind:
            entry["type"] = kind
        if out and entry["timeMs"] <= out[-1]["timeMs"]:
            warnings.append(f"section '{entry['name']}' starts at the same time as the one before, left out")
            continue
        out.append(entry)
    return out, warnings


def section_starts(sections: list[dict]) -> dict[str, list[int]]:
    """Where each named section starts, as beat indexes, by lower-case name (`"chorus 2"`): how a tone change names the
    section that it is counted from. Unlike `convert_sections`, this keeps the start of the beat grid (code 0), which a
    few songs name "Click" for the count-in."""
    out: dict[str, list[int]] = {}
    for s in sections:
        code, beat, number = _int(s.get("type")), _int(s.get("beat")), _int(s.get("number"), 0)
        if beat is None or code == 9:
            continue
        name = "Click" if code == 0 else SECTION_TYPES.get(code, (None,))[0]
        if name is None:
            continue
        out.setdefault(f"{name} {number}".lower() if number else name.lower(), []).append(beat)
    return out

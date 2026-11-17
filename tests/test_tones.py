"""Tone changes from patches.plist (SPEC section 7, "Tone file")."""
import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from jammit_to_mpak.convert import convert
from jammit_to_mpak.jcf import load
from jammit_to_mpak.sections import section_starts
from jammit_to_mpak.tones import convert_tones, display_names, l6t_preset_name
from fixtures import IDS, make_jcf

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def l6t(name: str) -> bytes:
    """The start of a Line 6 patch file: FORM/L6PA, then a PINF chunk (8 bytes of numbers, then a UTF-16 name)."""
    body = b"\x00\x00\x00\x03\x00\x13\x00\x11" + name.encode("utf-16-be").ljust(64, b"\0")
    return b"FORM" + (len(body) + 12).to_bytes(4, "big") + b"L6PAPINF" + len(body).to_bytes(4, "big") + body + b"LIST" + b"\0" * 16


def change(marker, patch, offset=0, **extra):
    return {"marker": marker, "beat_offset": offset, "ms_offset": 0, "patchName": patch,
            "pickupPosition": 0, "pickupType": 0, **extra}


def song(tmp_path, plist, files=("song_a.L6T", "song_b.L6T")):
    root = make_jcf(tmp_path / "song")  # beats every 500 ms; Intro 1 at beat 2, Verse 1 at beat 10
    (root / "patches.plist").write_bytes(plistlib.dumps(plist))
    for f in files:
        (root / f).write_bytes(l6t("Base " + f[5]))
    return load(root)


RECS = {IDS["g1"]: ("guitar-1", "stem")}
TIMES = [500 * i for i in range(34)]


def run(jcf, plist, recs=RECS, archive=None):
    return convert_tones(jcf, recs, TIMES, "guitar", {} if archive is None else archive, plist)


def test_changes_are_placed_from_their_section_and_sorted(tmp_path):
    plist = {"Track_1": {
        "patchChange_0": change("Verse 1", "song_b.L6T", "4"),          # beat 10 + 4 = 14, a string offset
        "patchChange_1": change("Intro 1", "song_a.L6T", -4, pickupType=1, pickupPosition=1),  # beat -2, held at the start
        "patchChange_2": change("intro 1", "song_a.L6T", 0),            # beat 2; the name is matched without case
    }, "Track_2": {}}
    out = run(song(tmp_path, plist), plist)
    assert out.warnings == []
    (part,) = out.parts
    assert part["instrument"] == "guitar" and part["trackName"] == "Guitar 1" and part["stem"] == "guitar-1"
    assert [(c["timeMs"], c["patch"], c["section"]) for c in part["changes"]] == [
        (0, "a", "Intro 1"), (1000, "a", "intro 1"), (7000, "b", "Verse 1")]
    assert part["changes"][0]["x-jammit-pickup"] == {"type": 1, "position": 1}
    assert "x-jammit-pickup" not in part["changes"][1]


def test_patches_are_named_from_the_file_and_carry_the_file(tmp_path):
    plist = {"Track_1": {"patchChange_0": change("Intro 1", "song_a.L6T"), "patchChange_1": change("Verse 1", "song_b.L6T")}}
    archive = {}
    jcf = song(tmp_path, plist)
    out = run(jcf, plist, archive=archive)
    a, b = out.parts[0]["patches"]
    assert (a["id"], a["name"], a["notes"]) == ("a", "a", "Line 6 preset: Base a")
    data = (jcf.root / "song_a.L6T").read_bytes()
    assert a["files"] == [{"path": "tones/song_a.L6T", "format": "line6-l6t", "size": len(data),
                           "sha256": hashlib.sha256(data).hexdigest()}]
    assert set(archive) == {"tones/song_a.L6T", "tones/song_b.L6T"} and out.used == {"song_a.L6T", "song_b.L6T"}


def test_what_cannot_be_placed_is_left_out_with_a_warning(tmp_path):
    plist = {"Track_1": {
        "patchChange_0": change("Intro 1", "song_a.L6T"),
        "patchChange_1": change("Breakdown", "song_a.L6T"),            # not a section of this song
        "patchChange_2": change("Verse 1", "song_a.L6T", 500),         # past the last beat
        "patchChange_3": change("Verse 1", "song_gone.L6T"),           # no such patch file: kept by name only
        "patchChange_4": {"marker": "Verse 1", "beat_offset": 0},      # names no patch
    }, "Track_3": {"patchChange_0": change("Intro 1", "song_a.L6T")}}  # the folder has one audio track
    out = run(song(tmp_path, plist), plist)
    text = "\n".join(out.warnings)
    assert "Breakdown" in text and "beat 510" in text and "no patch" in text and "Track_3" in text
    assert "song_gone.L6T is not in the folder" in text
    (part,) = out.parts
    assert [c["timeMs"] for c in part["changes"]] == [1000, 5000]
    assert "files" not in next(p for p in part["patches"] if p["name"] == "gone")


def test_a_marker_that_names_two_sections_is_not_guessed(tmp_path):
    plist = {"Track_1": {"patchChange_0": change("Intro 1", "song_a.L6T"), "patchChange_1": change("Verse", "song_b.L6T")}}
    jcf = song(tmp_path, plist)
    jcf.sections += [{"beat": 12, "number": 0, "type": 2}, {"beat": 20, "number": 0, "type": 2}]  # two sections called "Verse"
    out = run(jcf, plist)
    assert [c["patch"] for c in out.parts[0]["changes"]] == ["a"]
    assert any("'Verse', which names 2 sections" in w for w in out.warnings)


def test_two_changes_at_one_time_keep_the_later(tmp_path):
    plist = {"Track_1": {"patchChange_0": change("Intro 1", "song_a.L6T"), "patchChange_1": change("Intro 1", "song_b.L6T")}}
    out = run(song(tmp_path, plist), plist)
    assert [c["patch"] for c in out.parts[0]["changes"]] == ["b"]
    assert any("two tone changes" in w for w in out.warnings)


def test_a_track_without_a_recording_is_skipped(tmp_path):
    plist = {"Track_1": {"patchChange_0": change("Intro 1", "song_a.L6T")}}
    out = run(song(tmp_path, plist), plist, recs={})
    assert out.parts == [] and any("no recording" in w for w in out.warnings)


def test_a_band_track_is_not_counted_as_a_numbered_track(tmp_path):
    """Track_N is the Nth audio track that is not Band, wherever Band stands in tracks.plist."""
    jcf = song(tmp_path, {})
    jcf.tracks.reverse()  # Band first
    plist = {"Track_1": {"patchChange_0": change("Intro 1", "song_a.L6T")}}
    assert run(jcf, plist).parts[0]["trackName"] == "Guitar 1"


def test_section_starts_names_what_patches_use():
    starts = section_starts([{"beat": 0, "number": 0, "type": 0}, {"beat": 8, "number": 0, "type": 6},
                             {"beat": 20, "number": 2, "type": 14}, {"beat": 30, "number": 1, "type": 99},
                             {"beat": 40, "number": 0, "type": 9}])
    assert starts == {"click": [0], "bridge": [8], "riff 2": [20]}  # an unknown code has no name; the end of the grid is no section


def test_preset_name_and_display_names():
    assert l6t_preset_name(l6t("Hot For Teacher II")) == "Hot For Teacher II"
    assert l6t_preset_name(b"not a patch") is None and l6t_preset_name(b"FORM" + b"\0" * 8) is None
    assert display_names(["Song_x_main.L6T", "Song_x_2riff.L6T"]) == {"Song_x_main.L6T": "main", "Song_x_2riff.L6T": "2riff"}
    assert display_names(["Dawn_Patrol_main.L6T"]) == {"Dawn_Patrol_main.L6T": "main"}


@needs_ffmpeg
def test_conversion_carries_tones(tmp_path):
    plist = {"Track_1": {"patchChange_0": change("Intro 1", "song_a.L6T"), "patchChange_1": change("Verse 1", "song_b.L6T")}}
    jcf = song(tmp_path, plist)
    out = tmp_path / "o.mpak"
    report = convert(jcf, out, systems_per_page=4, work=tmp_path / "w")
    z = zipfile.ZipFile(out)
    m = json.loads(z.read("manifest.json"))
    band, g1 = m["recordings"]
    assert band["tones"] == "tones/band.json" and "tones" not in g1 and g1["syncFrom"] == "band"  # the stems inherit it
    tones = json.loads(z.read("tones/band.json"))
    assert tones["parts"][0]["stem"] == "guitar-1" and len(tones["parts"][0]["changes"]) == 2
    assert z.read("tones/song_a.L6T") == (jcf.root / "song_a.L6T").read_bytes()
    info = m["entries"]["tones/band.json"]
    assert info == {"size": len(z.read("tones/band.json")), "sha256": hashlib.sha256(z.read("tones/band.json")).hexdigest()}
    assert any("tones for 'Guitar 1'" in c for c in report.carried)
    assert not any("patches.plist" in d or "L6T" in d for d in report.dropped)
    spec, node = os.environ.get("MPAK_SPEC_DIR"), shutil.which("node")
    if spec and node:
        run_ = subprocess.run([node, str(Path(spec) / "reference/js/bin/mpak.js"), "validate", str(out)], capture_output=True, text=True)
        assert run_.returncode == 0 and "0 warnings" in run_.stdout, run_.stdout + run_.stderr


@needs_ffmpeg
def test_an_unused_patch_file_and_an_unreadable_plist_are_reported(tmp_path):
    jcf = song(tmp_path, {"Track_1": {"patchChange_0": change("Intro 1", "song_a.L6T")}})
    out = tmp_path / "o.mpak"
    report = convert(jcf, out, systems_per_page=4, work=tmp_path / "w")
    assert any("song_b.L6T" in d and "no tone change uses" in d for d in report.dropped)
    (jcf.root / "patches.plist").write_bytes(b"not a plist")
    report = convert(jcf, tmp_path / "o2.mpak", systems_per_page=4, work=tmp_path / "w2")
    assert any("patches.plist is not readable" in w for w in report.warnings)
    assert "tones" not in json.loads(zipfile.ZipFile(tmp_path / "o2.mpak").read("manifest.json"))["recordings"][0]

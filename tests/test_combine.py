"""--combine: the parts of a long song put together, with the sync of one file of the whole song."""
import json
import plistlib
import shutil
import subprocess
import zipfile

import numpy as np
import pytest

from jammit_to_mpak import cli
from jammit_to_mpak.cli import main
from jammit_to_mpak.combine import _number, missing_titles
from jammit_to_mpak.jcf import load
from jammit_to_mpak.sections import convert_sections
from test_align_to import RATE, bursts, make_pack, write_wav
from test_stems import PARTS, make_part, zip_dir

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

TITLES = ("Test Song (Pt. I)", "Test Song (Pt. II, III)")
AT = (1.0, 62.0)             # where each part starts on the reference
SOUND = ((0, 64), (3, 70))   # the seconds of each part that are not silent: one gives way to the other at 65 s
LEVEL = 0.5                  # of the reference against Jammit: the stems keep their own
STARTS = AT[0]               # the stems start with the first part, this long into the reference


def part_stems(number: int) -> list[np.ndarray]:
    out = []
    for i in range(len(PARTS)):
        x = 0.2 * bursts(10 + 10 * number + i)[:70 * RATE]
        first, last = SOUND[number]
        x[:first * RATE] = 0
        x[last * RATE:] = 0
        out.append(x)
    return out


@pytest.fixture(scope="module")
def long_song(tmp_path_factory):
    """Zips of every part of a song in two parts, and the audio of the whole song."""
    root = tmp_path_factory.mktemp("long")
    songs = root / "songs"
    songs.mkdir()
    whole = np.zeros(133 * RATE, np.float32)
    for number, title in enumerate(TITLES):
        stems = part_stems(number)
        for i, part in enumerate(PARTS):
            folder = make_part(root / f"{number}-{part}", part)
            n = PARTS[part][0]
            write_wav(folder / f"{n}AAAAAAA-0000-0000-0000-000000000001_jcfx", stems[i])
            write_wav(folder / f"{n}BBBBBBB-0000-0000-0000-000000000002_jcfx",
                      sum(s for j, s in enumerate(stems) if j != i))
            info = plistlib.loads((folder / "info.plist").read_bytes())
            (folder / "info.plist").write_bytes(plistlib.dumps({**info, "title": title}))
            if part == "guitar":
                section = convert_sections(load(folder).sections, list(range(0, 100000, 500)))[0][0]["name"]
                (folder / "tone.L6T").write_bytes(b"tone")
                (folder / "patches.plist").write_bytes(plistlib.dumps({"Track_1": {"patchChange_0": {
                    "marker": section, "beat_offset": 0, "patchName": "tone.L6T"}}}))
            zip_dir(folder, songs / f"{number}_{part}.jcf.zip")
        at = round(AT[number] * RATE)
        whole[at:at + 70 * RATE] += LEVEL * sum(stems)
    write_wav(root / "whole.wav", whole)
    make_pack(root / "whole.mpak", root / "whole.wav", [2, 20, 70, 90])
    return root


def decoded(data: bytes, path) -> np.ndarray:
    path.write_bytes(data)
    run = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-af", "pan=mono|c0=c0", "-ar", str(RATE), "-f", "f32le", "-"],
                         capture_output=True, check=True)
    return np.frombuffer(run.stdout, np.float32)


@pytest.mark.parametrize("keep", [False, True])
def test_parts_are_put_together(long_song, tmp_path, keep):
    out = tmp_path / "out.mpak"
    # one zip is enough: the rest are looked up beside it
    flags = ["--keep-reference"] if keep else []
    assert main([str(long_song / "songs" / "1_bass.jcf.zip"), "--combine", "--align-to", str(long_song / "whole.mpak"),
                 "--format", "flac", *flags, "-o", str(out)]) == 0
    z = zipfile.ZipFile(out)
    m = json.loads(z.read("manifest.json"))
    stems = m["recordings"][:5]
    root = stems[0]
    assert [r["role"] for r in m["recordings"]] == ["stem"] * 5 + (["original", "backing"] if keep else [])
    assert all(r["syncFrom"] == root["id"] for r in stems[1:])
    original = zipfile.ZipFile(long_song / "whole.mpak")
    if keep:
        assert all(z.read(n) == original.read(n) for n in original.namelist() if n != "manifest.json")
    else:
        assert "audio/mix.wav" not in z.namelist() and "sync/mix.json" not in z.namelist()

    # Jammit's audio is as it was: the first part from 0, and the second where it is on the whole song, 61 s later
    second = AT[1] - AT[0]
    for i, stem in enumerate(stems):
        audio = decoded(z.read(stem["sources"][0]["path"]), tmp_path / "a.flac")
        first, then = part_stems(0)[i], part_stems(1)[i]
        assert len(audio) == pytest.approx((second + 70) * RATE, abs=RATE // 500)
        assert np.abs(audio[:60 * RATE] - first[:60 * RATE]).max() < 1e-3
        placed = [np.abs(audio[at:at + 55 * RATE] - then[10 * RATE:65 * RATE]).max()
                  for at in range(round((second + 10) * RATE) - 100, round((second + 10) * RATE) + 101)]
        assert min(placed) < 1e-3

    # the reference's points moved onto the stems
    points = json.loads(z.read(root["sync"]["main"]))["points"]
    assert points == pytest.approx([t - STARTS for t in (2, 20, 70, 90)], abs=0.003)

    # one PDF for each track and kind, with the pages of both parts
    pdfs = {s["id"]: s for s in m["scores"] if s["format"] == "pdf"}
    assert len(pdfs) == 10 and pdfs["guitar-1-score"]["label"] == "Test Song - Guitar 1 (Score)"
    points = json.loads(z.read(root["sync"]["guitar-1-score"]))["points"]
    times = [p["timeMs"] for p in points]
    assert times == sorted(set(times))
    later = [p for p in points if p["timeMs"] >= 64000]
    assert later and all(p["page"] > pdfs["guitar-1-score"]["pages"] // 2 for p in later)
    assert times[0] == 1000  # after two count-in beats of the first part

    beats = [b["timeMs"] for b in json.loads(z.read(root["beats"]))["beats"]]
    assert beats == sorted(set(beats)) and beats[0] == 0
    assert next(t for t in beats if t > 30000) == pytest.approx(64000, abs=600)  # the second part's count-in is not used

    tones = json.loads(z.read(root["tones"]))["parts"]
    assert len(tones) == 1 and len(tones[0]["patches"]) == 1 and tones[0]["stem"] == root["id"]
    assert len(tones[0]["changes"]) == 2
    for name, entry in m["entries"].items():
        assert len(z.read(name)) == entry["size"]


def test_combine_needs_every_part(long_song, tmp_path, capsys):
    songs = tmp_path / "songs"
    shutil.copytree(long_song / "songs", songs)
    (songs / "1_drums.jcf.zip").unlink()
    args = [str(songs), "--combine", "--align-to", str(long_song / "whole.mpak"), "-o", str(tmp_path / "o.mpak")]
    assert main(args) == 1
    assert "missing drums of Test Song (Pt. II, III)" in capsys.readouterr().err
    for f in songs.glob("1_*"):
        f.unlink()
    assert main(args) == 1
    assert "only one part of 'Test Song'" in capsys.readouterr().err


def test_combine_needs_a_reference(long_song):
    with pytest.raises(SystemExit):
        main([str(long_song / "songs"), "--combine"])


def test_part_numbers():
    assert [_number(f"X (Pt. {n})") for n in ("I", "II, III", "IV, V", "VI,VII", "IX")] == [1, 2, 4, 6, 9]
    assert _number("X (Part III, IV)") == 3 and _number("X") is None


def test_the_catalog_names_a_part_that_is_not_there():
    have = [f"A Change of Seasons (Pt. {n})" for n in ("II, III", "IV, V", "VI,VII")]
    assert missing_titles("Dream Theater", "A Change of Seasons", have) == ["a change of seasons (pt. i)"]


def test_a_missing_instrument_can_be_left_out(long_song, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "expected_parts", lambda artist, title: ["guitar", "bass", "drums", "keys", "vocals", "extra"])
    out = tmp_path / "out.mpak"
    args = [str(long_song / "songs"), "--combine", "--align-to", str(long_song / "whole.mpak"), "--format", "flac",
            "-o", str(out)]
    assert main(args) == 1
    assert "--allow-missing" in capsys.readouterr().err
    assert main([*args, "--allow-missing"]) == 0
    assert "no zip for the extra of" in capsys.readouterr().out
    assert out.exists()


def test_allow_missing_needs_combine(long_song):
    with pytest.raises(SystemExit):
        main([str(long_song / "songs"), "--allow-missing"])

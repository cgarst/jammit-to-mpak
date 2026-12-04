"""--align-to: Jammit stems added to a pack (or .gp file) whose audio starts elsewhere and runs at another speed."""
import hashlib
import io
import json
import shutil
import wave
import zipfile

import numpy as np
import pytest

from jammit_to_mpak.align import ANALYSIS_RATE, AlignError, find_alignment
from jammit_to_mpak import cli
from jammit_to_mpak.cli import main
from jammit_to_mpak.fetch import FetchError
from jammit_to_mpak.mpak_writer import sha256_file
from test_stems import PARTS, _set_artist_title, make_part, zip_dir

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

RATE, SECONDS = 44100, 70
OFFSET, DRIFT = 1.5, 600e-6  # the reference: t_ref = OFFSET + t * (1 + DRIFT)


def bursts(seed: int, offset: float = 0.0, drift: float = 0.0, rate: int = RATE) -> np.ndarray:
    """Short noise bursts at irregular times, as heard on a timeline shifted by `offset` and `drift`."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int((SECONDS + max(offset, 0) + 1) * rate), np.float32)
    t = 0.5
    while t < SECONDS - 0.5:
        burst = rng.standard_normal(int(0.05 * rate)) * np.linspace(0.3, 0, int(0.05 * rate))
        at = int(round((offset + t * (1 + drift)) * rate))
        if 0 <= at < len(out) - len(burst):
            out[at:at + len(burst)] += burst
        t += rng.uniform(0.2, 0.7)
    return out


def write_wav(path, mono: np.ndarray) -> None:
    data = np.repeat((np.clip(mono, -1, 1) * 32767).astype("<i2"), 2)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(data.tobytes())


def test_find_alignment_recovers_offset_and_speed():
    a = find_alignment(bursts(1, OFFSET, DRIFT, ANALYSIS_RATE), bursts(1, rate=ANALYSIS_RATE))
    assert a.offset == pytest.approx(OFFSET, abs=0.005)
    assert a.drift == pytest.approx(DRIFT, abs=60e-6)
    assert a.to_source(OFFSET + 30 * (1 + DRIFT)) == pytest.approx(30, abs=0.005)


def test_unrelated_audio_is_refused():
    with pytest.raises(AlignError):
        find_alignment(bursts(2, rate=ANALYSIS_RATE), bursts(3, rate=ANALYSIS_RATE))


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    """The five folders of one song, and the full mix as another transfer of it."""
    root = tmp_path_factory.mktemp("song")
    stems = [bursts(10 + i) for i in range(len(PARTS))]
    for i, part in enumerate(PARTS):
        folder = make_part(root / part, part)
        n = PARTS[part][0]
        write_wav(folder / f"{n}AAAAAAA-0000-0000-0000-000000000001_jcfx", stems[i])
        write_wav(folder / f"{n}BBBBBBB-0000-0000-0000-000000000002_jcfx", sum(s for j, s in enumerate(stems) if j != i))
    write_wav(root / "mix.wav", sum(bursts(10 + i, OFFSET, DRIFT) for i in range(len(PARTS))))
    return root


def make_pack(path, mix, points) -> None:
    score = path.with_suffix(".score")
    with zipfile.ZipFile(score, "w") as z:  # a .gp without audio of its own
        z.writestr("Content/score.gpif", "<GPIF/>")
    manifest = {"format": "mpak", "version": 1, "id": "2185ba8c-d0ba-52d3-ac3f-d38b91672397",
                "song": {"title": "Test Song"},
                "scores": [{"id": "main", "path": "score/s.gp", "format": "gp", "sha256": sha256_file(score)}],
                "recordings": [
                    {"id": "mix", "role": "original", "sync": {"main": "sync/mix.json"},
                     "sources": [{"type": "file", "path": "audio/mix.wav", "mime": "audio/wav"},
                                 {"type": "youtube", "videoId": "AAAAAAAAAAA"}]},
                    {"id": "backing", "role": "backing",
                     "sources": [{"type": "youtube", "videoId": "BBBBBBBBBBB"}]}]}
    sync = {"version": 1, "recording": "mix", "score": "main", "anchorType": "bar", "videoId": "AAAAAAAAAAA",
            "points": points}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("score/s.gp", score.read_bytes())
        z.writestr("sync/mix.json", json.dumps(sync))
        z.write(mix, "audio/mix.wav")


def on_reference(t: float) -> float:
    return OFFSET + t * (1 + DRIFT)


def read(pack):
    z = zipfile.ZipFile(pack)
    m = json.loads(z.read("manifest.json"))
    sync = json.loads(z.read(m["recordings"][0]["sync"]["main"]))
    return z, m, sync


def test_align_to_mpak_moves_the_sync_and_keeps_the_rest(song, tmp_path):
    pack, out = tmp_path / "ref.mpak", tmp_path / "out.mpak"
    make_pack(pack, song / "mix.wav", [round(on_reference(t), 3) for t in (2, 20, 40, 60)])
    assert main([*(str(song / p) for p in PARTS),
                 "--align-to", str(pack), "--keep-reference", "-o", str(out)]) == 0
    z, m, sync = read(out)
    recs = m["recordings"]
    assert [r["role"] for r in recs] == ["stem"] * 5 + ["original", "backing"]  # stems first: the default
    assert all(r["syncFrom"] == recs[0]["id"] for r in recs[1:5])
    assert sync["points"] == pytest.approx([2, 20, 40, 60], abs=0.01)
    assert sync["recording"] == recs[0]["id"] and "videoId" not in sync
    assert m["scores"][0]["id"] == "main"
    assert [s["format"] for s in m["scores"][1:]] == ["pdf"] * 10  # notation and tab of every part
    # only the guitar folder of the fixture has cursor data
    assert set(recs[0]["sync"]) == {"main", "guitar-1-score", "guitar-1-tablature"}
    original = zipfile.ZipFile(pack)
    assert all(z.read(n) == original.read(n) for n in original.namelist() if n != "manifest.json")
    for name, entry in m["entries"].items():
        assert len(z.read(name)) == entry["size"]


def test_every_existing_recording_is_removed_by_default(song, tmp_path):
    pack, out = tmp_path / "ref.mpak", tmp_path / "out.mpak"
    make_pack(pack, song / "mix.wav", [{"timeMs": 500, "bar": 0}, {"timeMs": round(on_reference(20) * 1000), "bar": 1}])
    assert main([*(str(song / p) for p in PARTS), "--align-to", str(pack), "-o", str(out)]) == 0
    z, m, sync = read(out)
    assert [r["role"] for r in m["recordings"]] == ["stem"] * 5  # the mix and the backing track are both gone
    assert "audio/mix.wav" not in z.namelist() and "sync/mix.json" not in z.namelist()
    assert "score/s.gp" in z.namelist() and set(m.get("entries", {})) <= set(z.namelist())
    assert z.read("score/s.gp") == zipfile.ZipFile(pack).read("score/s.gp")  # nothing to take out: not rewritten
    # The point before Jammit's audio starts has no place on the stems.
    assert [p["bar"] for p in sync["points"]] == [1]
    assert sync["points"][0]["timeMs"] == pytest.approx(20000, abs=10)


@pytest.mark.parametrize("keep", [False, True])
def test_align_to_gp_file(song, tmp_path, keep):
    mp3 = tmp_path / "mix.wav"
    shutil.copy(song / "mix.wav", mp3)
    gp, out = tmp_path / "song.gp", tmp_path / "out.mpak"
    frame = round(on_reference(20) * 44100)
    gpif = f"""<GPIF><Score><Title><![CDATA[T]]></Title></Score>
      <BackingTrack><Enabled>true</Enabled><Source>Local</Source><AssetId>0</AssetId></BackingTrack>
      <Assets><Asset id="0"><EmbeddedFilePath>Content/Assets/a.wav</EmbeddedFilePath></Asset></Assets>
      <MasterTrack><Automations>
      <Automation><Type>Tempo</Type><Bar>0</Bar><Position>0</Position><Value>70 2</Value></Automation>
      <Automation><Type>SyncPoint</Type><Bar>3</Bar><Position>0</Position>
      <Value><BarIndex>3</BarIndex><BarOccurrence>0</BarOccurrence><FrameOffset>{frame}</FrameOffset></Value>
      </Automation></Automations></MasterTrack></GPIF>"""
    with zipfile.ZipFile(gp, "w") as z:
        z.writestr("Content/score.gpif", gpif)
        z.write(mp3, "Content/Assets/a.wav")
        z.writestr("meta.json", '{"hasAudio": true}')
        z.writestr("VERSION", "7.0")
    flags = ["--keep-reference"] if keep else []
    assert main([*(str(song / p) for p in PARTS), "--align-to", str(gp), *flags, "-o", str(out)]) == 0
    z, m, sync = read(out)
    stored = z.read(m["scores"][0]["path"])
    assert sync["points"] == [{"timeMs": pytest.approx(20000, abs=10), "bar": 3, "occurrence": 0}]
    if keep:
        assert stored == gp.read_bytes()
        assert [s["type"] for s in m["recordings"][-1]["sources"]] == ["file", "embedded"]
        return
    assert all(r["role"] == "stem" for r in m["recordings"])
    assert hashlib.sha256(stored).hexdigest() == m["scores"][0]["sha256"] and len(stored) == m["scores"][0]["size"]
    inner = zipfile.ZipFile(io.BytesIO(stored))
    assert inner.namelist() == ["Content/score.gpif", "meta.json", "VERSION"]
    assert inner.read("meta.json") == b'{"hasAudio": false}'
    text = inner.read("Content/score.gpif").decode()
    assert "SyncPoint" not in text and "BackingTrack" not in text and "Asset" not in text
    assert "<![CDATA[T]]>" in text and "<Type>Tempo</Type>" in text  # everything else is as it was


def test_gtss_does_every_song_of_a_folder(song, tmp_path, monkeypatch, capsys):
    songs, out = tmp_path / "songs", tmp_path / "out"
    songs.mkdir()
    for part in PARTS:
        zip_dir(song / part, songs / f"a_{part}.jcf.zip")
        other = tmp_path / f"b_{part}"
        shutil.copytree(song / part, other)
        zip_dir(_set_artist_title(other, "Unknown Band", "No Match"), songs / f"b_{part}.jcf.zip")
    partial = tmp_path / "c"
    shutil.copytree(song / "guitar", partial)
    zip_dir(_set_artist_title(partial, "Lone Band", "Guitar Only"), songs / "c_guitar.jcf.zip")
    asked = []

    def fake_fetch(address, token, search, folder):
        asked.append(search)
        if "No Match" in search:
            raise FetchError("nothing matched")
        make_pack(folder / "ref.mpak", song / "mix.wav", [round(on_reference(t), 3) for t in (2, 20, 40, 60)])
        return folder / "ref.mpak"

    monkeypatch.setattr(cli, "fetch", fake_fetch)
    args = [str(songs), "--align-to-gtss", "127.0.0.1:1", "-o", str(out)]
    assert main(args) == 1  # one song fails, and the others are still done
    written = sorted(f.name for f in out.iterdir())
    assert written == ["Lone Band - Guitar Only.mpak", "Test Artist - Test Song (aligned stems).mpak"]
    assert "2 converted, 0 skipped, 1 failed\n  failed: b_guitar.jcf.zip" in capsys.readouterr().out
    asked.clear()
    assert main(args) == 1
    assert asked == ["Unknown Band No Match"]  # what exists is not asked for again
    assert "0 converted, 2 skipped, 1 failed" in capsys.readouterr().out

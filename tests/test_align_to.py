"""--align-to: Jammit stems added to a pack (or .gp file) whose audio starts elsewhere and runs at another speed."""
import hashlib
import io
import json
import shutil
import wave
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from jammit_to_mpak.align import ANALYSIS_RATE, AlignError, Alignment, find_alignment
from jammit_to_mpak.convert import Report
from jammit_to_mpak.gp import played_bars
from jammit_to_mpak.gpmpak import PackError, _move_points
from jammit_to_mpak import cli
from jammit_to_mpak.cli import main
from jammit_to_mpak.fetch import FetchError
from jammit_to_mpak.mpak_writer import sha256_file
from test_stems import PARTS, _set_artist_title, make_part, zip_dir

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

RATE, SECONDS = 44100, 70
OFFSET, DRIFT = 1.5, 600e-6  # the reference: t_ref = OFFSET + t * (1 + DRIFT)


def bursts(seed: int, offset: float = 0.0, drift: float = 0.0, rate: int = RATE,
           seconds: float = SECONDS) -> np.ndarray:
    """Short noise bursts at irregular times, as heard on a timeline shifted by `offset` and `drift`."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int((seconds + max(offset, 0) + 1) * rate), np.float32)
    t = 0.5
    while t < seconds - 0.5:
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


@pytest.mark.parametrize("size, at", [(-0.41, 160), (0.3, 40)])
def test_find_alignment_follows_a_jump_near_an_end(size, at):
    seconds = 200  # the jump leaves too little beyond it to follow the delay around it, and over 15% of the song
    source = bursts(1, rate=ANALYSIS_RATE, seconds=seconds)

    def when(t):
        return OFFSET + t * 0.998 + np.where(t < at, 0.0, size)

    times = np.arange(int(when(seconds) * ANALYSIS_RATE)) / ANALYSIS_RATE
    played = np.where(times < when(at - 1e-9), (times - OFFSET) / 0.998, (times - OFFSET - size) / 0.998)
    reference = np.interp(played, np.arange(len(source)) / ANALYSIS_RATE, source, left=0, right=0).astype(np.float32)
    a = find_alignment(reference, source)
    assert len(a.jumps) == 1 and a.windows >= 0.95 * a.total
    assert a.jumps[0][0] == pytest.approx(at, abs=2) and a.jumps[0][1] == pytest.approx(size, abs=0.01)
    for t in (10, at - 5, at + 5, 190):
        assert a.to_source(float(when(t))) == pytest.approx(t, abs=0.015)


@pytest.mark.parametrize("speed", [0.028, -0.004])
def test_find_alignment_finds_a_large_speed_difference(speed):
    a = find_alignment(bursts(1, OFFSET, speed, ANALYSIS_RATE), bursts(1, rate=ANALYSIS_RATE))
    assert a.knots is None
    assert a.offset == pytest.approx(OFFSET, abs=0.01)
    assert a.drift == pytest.approx(speed, abs=1e-4)


def test_find_alignment_follows_a_speed_that_varies():
    source = bursts(1, rate=ANALYSIS_RATE)

    def when(t):  # the speed goes from 1.2% off to even over the song
        return OFFSET + t - 0.012 * (t - t ** 2 / (2 * SECONDS))

    times = np.arange(int(when(SECONDS) * ANALYSIS_RATE)) / ANALYSIS_RATE
    played = np.linspace(-5, SECONDS + 5, 10000)
    reference = np.interp(np.interp(times, when(played), played), np.arange(len(source)) / ANALYSIS_RATE, source,
                          left=0, right=0).astype(np.float32)
    a = find_alignment(reference, source)
    assert a.knots is not None and a.speeds[0] < -0.008 and a.speeds[1] > -0.004
    for t in (2, 20, 40, 60, 68):
        assert a.to_source(when(t)) == pytest.approx(t, abs=0.03)
    assert not a.jumps


@pytest.mark.parametrize("size", [-0.24, 0.4])
def test_find_alignment_follows_a_jump_in_the_delay(size):
    seconds, at = 200, 120
    source = bursts(1, rate=ANALYSIS_RATE, seconds=seconds)

    def when(t):  # the speed is 0.35% off throughout, and the reference has `size` seconds more from `at` on
        return OFFSET + t * 1.0035 + np.where(t < at, 0.0, size)

    times = np.arange(int(when(seconds) * ANALYSIS_RATE)) / ANALYSIS_RATE
    played = np.where(times < when(at - 1e-9), (times - OFFSET) / 1.0035, (times - OFFSET - size) / 1.0035)
    reference = np.interp(played, np.arange(len(source)) / ANALYSIS_RATE, source, left=0, right=0).astype(np.float32)
    a = find_alignment(reference, source)
    assert len(a.jumps) == 1 and not a.unfit
    assert a.jumps[0][0] == pytest.approx(at, abs=2) and a.jumps[0][1] == pytest.approx(size, abs=0.01)
    for t in (20, 90, 105, 115, 117, 123, 125, 135, 180):
        assert a.to_source(float(when(t))) == pytest.approx(t, abs=0.015)


def rep(start=False, end=0, endings=""):
    mark = f'<Repeat start="{str(start).lower()}" end="{str(bool(end)).lower()}" count="{end}"/>' if start or end else ""
    return mark + (f"<AlternateEndings>{endings}</AlternateEndings>" if endings else "")


@pytest.mark.parametrize("bars, order", [
    (["", ""], [0, 1]),
    ([rep(end=3), ""], [0, 0, 0, 1]),
    (["", rep(start=True), rep(end=2), ""], [0, 1, 2, 1, 2, 3]),
    (["", rep(start=True), rep(end=2, endings="1"), rep(endings="2"), ""], [0, 1, 2, 1, 3, 4]),
    ([rep(start=True), rep(end=3, endings="1 2"), rep(endings="3"), rep(start=True, end=2)], [0, 1, 0, 1, 0, 2, 3, 3]),
    # the closing bar is an ending that the first pass leaves out
    ([rep(start=True), rep(endings="1 3"), rep(end=4, endings="2"), rep(endings="4"), ""],
     [0, 1, 0, 2, 0, 1, 0, 3, 4]),
    # an ending of two bars, of which only the first is marked
    ([rep(start=True), "", rep(endings="1"), rep(end=2), rep(endings="2"), ""], [0, 1, 2, 3, 0, 1, 4, 5]),
    (["<Directions/>"], []),
    ([rep(end=2), "", rep(end=2)], []),  # the second closing has no opening
])
def test_played_bars(tmp_path, bars, order):
    path = tmp_path / "s.gp"
    xml = "".join(f"<MasterBar>{inside}</MasterBar>" for inside in bars)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Content/score.gpif", f"<GPIF><MasterBars>{xml}</MasterBars></GPIF>")
    assert played_bars(path) == [(bar, order[:i].count(bar)) for i, bar in enumerate(order)]


def moved(points, offset, bars=5):
    """`_move_points` for a reference that starts `offset` seconds before the stems."""
    report = Report()
    played = bars if isinstance(bars, list) else [(i, 0) for i in range(bars)]
    out = _move_points({"points": points}, 0, Alignment(offset, 0.0, 0, 0, 1, 1, 1), "sync", report, played)
    return out, report.warnings


def test_bars_before_the_audio_become_points_that_name_their_bar():
    points, warnings = moved([0.5, 2.5, 4.5, 6.5, 8.5], 5.0)
    assert points == [{"timeMs": 0, "bar": 2, "pos": 0.25}, {"timeMs": 1500, "bar": 3}, {"timeMs": 3500, "bar": 4}]
    assert "2 bars before it are left out" in warnings[0]
    points, warnings = moved([0.5, 2.5, 4.5], 1.0)  # only the start of the first bar is missing
    assert points[0] == {"timeMs": 0, "bar": 0, "pos": 0.25} and points[1] == {"timeMs": 1500, "bar": 1}
    assert "its first bar is cut short" in warnings[0]
    points, _ = moved([0.5, 5.0, 7.0], 5.0)  # a bar that starts with the audio needs no point part of the way through
    assert points == [{"timeMs": 0, "bar": 1}, {"timeMs": 2000, "bar": 2}]
    points, _ = moved([0.5, 2.5, 4.5, 6.5], 3.0, bars=[(0, 0), (1, 0), (0, 1), (2, 0)])  # a repeated bar
    assert points == [{"timeMs": 0, "bar": 1, "pos": 0.25}, {"timeMs": 1500, "bar": 0, "occurrence": 1},
                      {"timeMs": 3500, "bar": 2}]
    with pytest.raises(PackError, match="no place on the stems"):  # no playback order, as for a score with a D.S.
        moved([0.5, 2.5, 4.5], 5.0, bars=0)
    with pytest.raises(PackError, match="no place on the stems"):  # two times too many: made for another layout
        moved([0.5, 2.5, 4.5, 6.5], 5.0, bars=2)
    points, warnings = moved([0.5, 2.5, 4.5, 6.5], 3.0, bars=3)  # one too many, the end of the last bar, is left out
    assert [p["bar"] for p in points] == [1, 2] and "one bar time more" in warnings[0]


def test_a_list_longer_than_the_score():
    points, warnings = moved([1.0, 3.0, 5.0], 0.0, bars=2)
    assert points == [1.0, 3.0] and "one bar time more" in warnings[0]
    points, warnings = moved([1.0, 3.0, 5.0, 7.0], 0.0, bars=2)  # left as it is, with a warning
    assert points == [1.0, 3.0, 5.0, 7.0] and "a reader will ignore them all" in warnings[0]


def test_bars_with_the_same_time_are_kept_in_order():
    points, warnings = moved([1.0, 3.0, 3.0, 3.0, 5.0], 0.0)
    assert points == [1.0, 3.0, 3.001, 3.002, 5.0] and "2 bars have the same time" in warnings[0]
    with pytest.raises(PackError, match="do not stay in order"):
        moved([1.0, 3.0, 2.0], 0.0)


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

    def fake_fetch(address, token, artist, title, folder, **more):
        search = f"{artist} {title}"
        asked.append(search)
        if "No Match" in search:
            raise FetchError("nothing matched")
        make_pack(folder / "ref.mpak", song / "mix.wav", [round(on_reference(t), 3) for t in (2, 20, 40, 60)])
        return folder / "ref.mpak"

    monkeypatch.setattr(cli, "fetch", fake_fetch)
    args = [str(songs), "--align-to-gtss", "127.0.0.1:1", "-o", str(out)]
    assert main(args) == 1  # one song fails, and the others are still done
    written = sorted(f.name for f in out.iterdir())
    assert written == ["Lone Band - Guitar Only.mpak", "Test Artist - Test Song (jammit stems).mpak"]
    assert "2 converted, 0 skipped, 1 failed\n  failed: b_guitar.jcf.zip" in capsys.readouterr().out
    asked.clear()
    assert main(args) == 1
    assert asked == ["Unknown Band No Match"]  # what exists is not asked for again
    assert "0 converted, 2 skipped, 1 failed" in capsys.readouterr().out


@pytest.mark.parametrize("matching", ["3", None])
def test_other_versions_are_tried_when_the_audio_does_not_match(monkeypatch, tmp_path, capsys, matching):
    others = [{"song": n, "artist": "A", "title": f"Song V{n}"} for n in ("2", "3", "4")]
    fetched, built = [], []

    def fake_fetch(address, token, artist, title, folder, match=None, used=None):
        song = match["song"] if match else "1"
        used.add(song)
        fetched.append(song)
        if song == "2":
            raise FetchError("the job failed")
        return folder / song

    def build_with(reference):
        built.append(reference.name)
        if reference.name != matching:
            raise AlignError("the audio does not match")
        return Report()

    monkeypatch.setattr(cli, "fetch", fake_fetch)
    monkeypatch.setattr(cli, "other_versions", lambda *a: others)
    args = SimpleNamespace(align_to_gtss="x", gtss_token=None)
    if matching:
        report = cli._build_from_gtss(args, "A", "Song", tmp_path, build_with)
        assert fetched == ["1", "2", "3"] and built == ["1", "3"]
        assert "aligned to another version, 'A - Song V3'" in report.warnings[0]
    else:
        with pytest.raises(AlignError, match="tried 3 other versions"):
            cli._build_from_gtss(args, "A", "Song", tmp_path, build_with)
        assert built == ["1", "3", "4"]
    assert "not this one: the job failed" in capsys.readouterr().out

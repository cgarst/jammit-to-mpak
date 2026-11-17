import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
from pypdf import PdfWriter

from jammit_to_mpak.join import base_title
from jammit_to_mpak.join_cli import main
from jammit_to_mpak.mpak_writer import MpakWriter
from fixtures import write_tone

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def make_part(tmp: Path, name: str, title: str, pages: int, seconds: float, tracks: list[str], tones: dict | None = None,
              patch_files: dict[str, bytes] | None = None) -> Path:
    pdf = tmp / f"{name}.pdf"
    w = PdfWriter()
    for _ in range(pages):
        w.add_blank_page(200, 200)
    w.write(pdf)
    recs, files = [], []
    for t in tracks:
        wav, m4a = tmp / f"{name}-{t}.wav", tmp / f"{name}-{t}.m4a"
        write_tone(wav, [440], seconds)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", str(m4a)], check=True)
        files.append((f"audio/{t}.m4a", m4a))
        rec = {"id": t, "role": "stem", "label": t, "stem": {"instrument": "guitar"},
               "sources": [{"type": "file", "path": f"audio/{t}.m4a", "mime": "audio/mp4", "durationMs": int(seconds * 1000)}]}
        if not recs:
            rec.update(beats="beats/g.json", sync={"s": "sync/g-s.json"})
            if tones:
                rec["tones"] = "tones/g.json"
        else:
            rec["syncFrom"] = tracks[0]
        recs.append(rec)
    manifest = {"format": "mpak", "version": 1, "id": "x", "song": {"title": title, "artist": "A", "length": int(seconds * 1000)},
                "scores": [{"id": "s", "label": f"{title} - Guitar", "path": "score/s.pdf", "format": "pdf", "pages": pages,
                            "instruments": [{"name": "Guitar", "tuning": ["E", "A", "D", "G", "B", "E"]}]}],
                "recordings": recs}
    out = tmp / f"{name}.mpak"
    with MpakWriter(out) as z:
        z.add_json("manifest.json", manifest)
        z.add_file("score/s.pdf", pdf, False)
        for n, f in files:
            z.add_file(n, f, True)
        z.add_json("beats/g.json", {"version": 1, "recording": tracks[0], "beats": [{"timeMs": 0, "downbeat": True}, {"timeMs": 500}],
                                    "sections": [{"name": "Verse", "timeMs": 0}]})
        if tones:
            z.add_json("tones/g.json", tones)
            for n, data in (patch_files or {}).items():
                z.add_bytes(n, data, False)
        z.add_json("sync/g-s.json", {"version": 1, "score": "s", "anchorType": "pdf", "recording": tracks[0],
                                     "points": [{"timeMs": 0, "page": 1, "x": 0.1, "y": 0.1}, {"timeMs": 500, "page": 2, "x": 0.5, "y": 0.1}]})
    return out


def test_base_title():
    assert base_title("A Change of Seasons (Pt. II, III)") == "A Change of Seasons"
    assert base_title("Song") == "Song"


def test_join_glues_parts(tmp_path):
    a = make_part(tmp_path, "one", "Song (Pt. I)", 2, 2.0, ["g1", "g2"])
    b = make_part(tmp_path, "two", "Song (Pt. II)", 3, 3.0, ["g1", "g2", "vox"])
    out = tmp_path / "Song.mpak"
    assert main([str(a), str(b), "-o", str(out)]) == 0
    z = zipfile.ZipFile(out)
    m = json.loads(z.read("manifest.json"))
    assert m["song"]["title"] == "Song" and m["scores"][0]["pages"] == 5
    assert [r["id"] for r in m["recordings"]] == ["g1", "g2", "vox"]
    assert abs(m["song"]["length"] - 5000) <= 2
    for r in m["recordings"]:
        assert abs(r["sources"][0]["durationMs"] - 5000) <= 60
    pts = json.loads(z.read("sync/g-s.json"))["points"]
    assert [p["page"] for p in pts] == [1, 2, 3, 4]
    assert abs(pts[2]["timeMs"] - 2000) <= 2 and abs(pts[3]["timeMs"] - 2500) <= 2
    beats = json.loads(z.read("beats/g.json"))
    assert len(beats["beats"]) == 4 and abs(beats["sections"][1]["timeMs"] - 2000) <= 2
    assert z.testzip() is None


def patch(pid, name, path, data):
    return {"id": pid, "name": name, "files": [{"path": path, "format": "line6-l6t", "size": len(data),
                                                 "sha256": hashlib.sha256(data).hexdigest()}]}


def tones_of(patches, changes):
    return {"version": 1, "parts": [{"instrument": "guitar", "stem": "g1", "trackName": "Guitar 1",
                                     "patches": patches, "changes": changes}]}


def test_join_merges_tone_files(tmp_path):
    main_f, lead_f, other_lead_f = b"main patch", b"lead patch", b"a different lead patch"
    a = make_part(tmp_path, "one", "Song (Pt. I)", 2, 2.0, ["g1", "g2"],
                  tones=tones_of([patch("main", "main", "tones/x_main.L6T", main_f), patch("lead", "lead", "tones/x_lead.L6T", lead_f)],
                                 [{"timeMs": 0, "patch": "main", "section": "Intro"}, {"timeMs": 1000, "patch": "lead"}]),
                  patch_files={"tones/x_main.L6T": main_f, "tones/x_lead.L6T": lead_f})
    # Part two: the same "main", and a "lead" that has the same id, name and file path as part one's but other bytes.
    b = make_part(tmp_path, "two", "Song (Pt. II)", 3, 3.0, ["g1", "g2"],
                  tones=tones_of([patch("main", "main", "tones/x_main.L6T", main_f), patch("lead", "lead", "tones/x_lead.L6T", other_lead_f)],
                                 [{"timeMs": 0, "patch": "main"}, {"timeMs": 500, "patch": "lead"}]),
                  patch_files={"tones/x_main.L6T": main_f, "tones/x_lead.L6T": other_lead_f})
    out = tmp_path / "Song.mpak"
    assert main([str(a), str(b), "-o", str(out)]) == 0
    z = zipfile.ZipFile(out)
    m = json.loads(z.read("manifest.json"))
    assert m["recordings"][0]["tones"] == "tones/g.json" and "tones" not in m["recordings"][1]
    (part,) = json.loads(z.read("tones/g.json"))["parts"]  # one performer across both parts
    assert [c["patch"] for c in part["changes"]] == ["main", "lead", "main", "lead-2"]
    times = [c["timeMs"] for c in part["changes"]]
    assert times[:2] == [0, 1000] and abs(times[2] - 2000) <= 2 and abs(times[3] - 2500) <= 2  # part two moves by part one's length
    assert sorted(p["id"] for p in part["patches"]) == ["lead", "lead-2", "main"]
    paths = [f["path"] for p in part["patches"] for f in p["files"]]
    assert len(paths) == len(set(paths)) == 3 and "tones/x_main.L6T" in paths  # the shared file is stored once, the clash renamed
    for p in part["patches"]:
        for f in p["files"]:
            assert hashlib.sha256(z.read(f["path"])).hexdigest() == f["sha256"] and len(z.read(f["path"])) == f["size"]
    info = m["entries"]["tones/g.json"]
    assert info == {"size": len(z.read("tones/g.json")), "sha256": hashlib.sha256(z.read("tones/g.json")).hexdigest()}
    assert z.testzip() is None


def test_join_without_tones_adds_none(tmp_path):
    a = make_part(tmp_path, "one", "Song (Pt. I)", 1, 1.0, ["g1"])
    b = make_part(tmp_path, "two", "Song (Pt. II)", 1, 1.0, ["g1"])
    out = tmp_path / "Song.mpak"
    assert main([str(a), str(b), "-o", str(out)]) == 0
    z = zipfile.ZipFile(out)
    assert not any(n.startswith("tones/") for n in z.namelist())
    assert "tones" not in json.loads(z.read("manifest.json"))["recordings"][0]

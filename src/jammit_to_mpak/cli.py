from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

from .align import AlignError
from .audio import AUDIO_FORMATS, AudioError
from .catalog import ALL_PARTS, expected_parts
from .combine import combine, missing_titles
from .convert import INSTRUMENTS, Report, convert
from .fetch import FetchError, fetch, name_key, other_versions, server_url
from .gpmpak import PackError, build
from .jcf import JcfError, load, peek_info
from .join import base_title
from .nowline import NowlineError
from .runlog import logged


def _find_inputs(folder: Path) -> list[Path]:
    """The song zips and .jcf folders inside a folder of songs, in name order."""
    found = {p for p in folder.rglob("*") if p.is_file() and p.name.lower().endswith(".zip")}
    found |= {p for p in folder.rglob("*.jcf") if p.is_dir()}
    return sorted(found)


def _named(path: Path, text: str | None) -> bool:
    """Whether the file name holds `text`, without regard to case, accents, spaces or punctuation."""
    return not text or name_key(text) in name_key(path.name)


SKIPPED = 2


def _song_key(info: dict) -> tuple[str, str]:
    return (" ".join(str(info.get("artist", "")).split()).lower(),
            " ".join(str(info.get("title", "")).split()).lower())


def _song_groups(inputs: list[Path]) -> dict[tuple[str, str], dict[str, Path]]:
    """The inputs of each song (by artist and title in info.plist), by instrument. The first of two of an instrument wins."""
    groups: dict[tuple[str, str], dict[str, Path]] = {}
    for item in inputs:
        info = peek_info(item)
        part = INSTRUMENTS.get(info.get("instrument")) if info and isinstance(info.get("instrument"), int) else None
        if not info or not part:
            continue
        groups.setdefault(_song_key(info), {}).setdefault(part, item)
    return groups


def _chosen(groups: dict[tuple[str, str], dict[str, Path]], text: str | None) -> dict[tuple[str, str], dict[str, Path]]:
    """The songs with a file whose name holds `text`, each with all of its parts."""
    return {key: parts for key, parts in groups.items() if any(_named(p, text) for p in parts.values())}


def _convert_stems(parts: dict[str, Path], output: Path | None, outdir: Path, args, skip_existing: bool = False) -> int:
    """One song from the zips of all its parts, as stems. Same return codes as `_convert_one`."""
    if not parts:
        print("error: not a Jammit song folder (no instrument in its info.plist)", file=sys.stderr)
        return 1
    try:
        primary_part = next((p for p in ALL_PARTS if p in parts), next(iter(parts)))
        primary = load(parts[primary_part])
        artist = str(primary.info.get("artist", ""))
        title = str(primary.info.get("title", ""))
        label = f"{artist or 'Unknown'} - {title or 'Untitled'}"
        expected = expected_parts(artist, title)
        missing = [p for p in expected if p not in parts]
        if missing:
            raise ValueError(f"{label}: --stem needs the zip of every part; missing {', '.join(missing)}")
        out = output or outdir / (re.sub(r'[\\/:*?"<>|]+', "_", label) + " (stems).mpak")
        if skip_existing and out.exists():
            print(f"skipped {out} (already exists)")
            return SKIPPED
        report = convert(primary, out, systems_per_page=args.systems_per_page, quality=args.quality,
                         companions=[load(parts[p]) for p in expected if p != primary_part],
                         audio_format=args.format)
    except (JcfError, NowlineError, AudioError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out}")
    _print_report(report)
    return 0


def _print_report(report: Report) -> None:
    for title, lines in (("carried", report.carried), ("not carried", report.dropped), ("warnings", report.warnings)):
        if lines:
            print(f"\n{title}:")
            for line in lines:
                print(f"  {line}")


def _build_from_gtss(args, artist: str, title: str, folder: Path, build_with) -> Report:
    """`build_with` the file that guitar-tab-sync-service makes for the song. When its audio does not match Jammit's, the
    service's other versions of the song are tried in turn, and the first that matches is used."""
    used: set[str] = set()
    try:
        return build_with(fetch(args.align_to_gtss, args.gtss_token, artist, title, folder, used=used))
    except AlignError as e:
        first = e
    print(f"{first}\nlooking for another version of the song")
    try:
        others = other_versions(args.align_to_gtss, args.gtss_token, artist, title, used)
    except FetchError as e:
        print(f"  the other versions cannot be listed: {e}")
        raise first
    tried = 0
    for i, match in enumerate(others):
        if str(match["song"]) in used:
            continue
        name = f"{match.get('artist')} - {match.get('title')}"
        print(f"trying another version: {name} (song {match['song']})")
        own = folder / str(i)  # two versions can have files of one name
        own.mkdir()
        tried += 1
        try:
            report = build_with(fetch(args.align_to_gtss, args.gtss_token, artist, title, own, match=match, used=used))
        except (AlignError, AudioError, FetchError, PackError, ValueError, OSError) as e:
            print(f"  not this one: {e}")
            continue
        report.warnings.append(f"aligned to another version, '{name}' (song {match['song']}), as the audio of the first "
                               "did not match: its notation may differ")
        return report
    raise AlignError(f"{first} (tried {tried} other version{'' if tried == 1 else 's'} of the song)")


def _align_song(parts: dict[str, Path], output: Path | None, outdir: Path, args, skip_existing: bool = False) -> int:
    """One song from the zips of all its parts, aligned. Same return codes as `_convert_one`."""
    flag = "--align-to-gtss" if args.align_to_gtss else "--align-to"
    try:
        primary_part = next(p for p in ALL_PARTS if p in parts)
        primary = load(parts[primary_part])
        artist, title = str(primary.info.get("artist", "")), str(primary.info.get("title", ""))
        expected = expected_parts(artist, title)
        missing = [p for p in expected if p not in parts]
        if missing:
            raise PackError(f"{flag} needs the zip of every part; missing {', '.join(missing)}")
        name = f"{artist or 'Unknown'} - {title or 'Untitled'} (jammit stems).mpak"
        out = output or outdir / re.sub(r'[\\/:*?"<>|]+', "_", name)
        if skip_existing and out.exists():
            print(f"skipped {out} (already exists)")
            return SKIPPED
        companions = [load(parts[p]) for p in expected if p != primary_part]
        with tempfile.TemporaryDirectory(prefix="jcf2mpak-api-") as tmp:
            def build_with(reference: Path) -> Report:
                return build(primary, companions, reference, out,
                             audio_format=args.format, recording=args.recording, keep_reference=args.keep_reference,
                             systems_per_page=args.systems_per_page, quality=args.quality)

            report = (_build_from_gtss(args, artist, title, Path(tmp), build_with)
                      if args.align_to_gtss else build_with(Path(args.align_to)))
    except (JcfError, NowlineError, AudioError, AlignError, PackError, FetchError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out}")
    _print_report(report)
    return 0


def _main_align(args, sources: list[Path]) -> int:
    """The stems of a song, aligned to the audio of a .gp or .mpak file, which is given or made by guitar-tab-sync-service.
    `sources` are zips or folders of the song; its other parts are looked up beside them. With --align-to-gtss, one folder
    of songs does every song in it."""
    flag = "--align-to-gtss" if args.align_to_gtss else "--align-to"
    try:
        if args.align_to_gtss:
            server_url(args.align_to_gtss)
        given: list[Path] = []
        folder = None  # the one input, when it is a folder of songs
        for src in sources:
            if src.is_dir() and not (src / "info.plist").is_file():
                given += _find_inputs(src)
                folder = src if len(sources) == 1 else None
            else:
                given.append(src.resolve())
        songs = _chosen(_song_groups(given), args.filter)
        if args.filter and not songs:
            raise PackError(f"no song's file name holds '{args.filter}'")
        if args.combine:
            wanted = {_long_song(key) for key in songs}
            if len(wanted) != 1 or any(not peek_info(p) for p in given):
                raise PackError("--combine needs the zips or folders of the parts of exactly one Jammit song")
            siblings = [p for g in {p.parent for p in given} for p in _find_inputs(g)]
            found = _song_groups(given + [p for p in siblings if p not in given])
            return _combine_song([parts for key, parts in found.items() if _long_song(key) in wanted], args)
        # a folder of one song with -o naming a .mpak is that song, written to that file
        one_file = len(songs) == 1 and str(args.output or "").lower().endswith(".mpak")
        if args.align_to_gtss and folder and songs and not one_file:
            return _each_song(args, songs, _align_song)
        if len(songs) != 1 or any(not peek_info(p) for p in given):
            raise PackError(f"{flag} needs the zips or folders of exactly one Jammit song")
        key = next(iter(songs))
        siblings = [p for g in {p.parent for p in given} for p in _find_inputs(g)]
        parts = _song_groups(given + [p for p in siblings if p not in given])[key]
    except (PackError, FetchError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return _align_song(parts, Path(args.output) if args.output else None, Path("."), args)


def _long_song(key: tuple[str, str]) -> tuple[str, str]:
    """The artist and title of a song's key, without the part that the title names."""
    return key[0], base_title(key[1])


def _combine_song(songs: list[dict[str, Path]], args) -> int:
    """One long song from the zips of all its parts, aligned to the file of the whole song. `songs` holds the zips of each part,
    by instrument."""
    flag = "--align-to-gtss" if args.align_to_gtss else "--align-to"
    try:
        loaded, missing, notes = [], [], []
        for parts in songs:
            primary_part = next(p for p in ALL_PARTS if p in parts)
            primary = load(parts[primary_part])
            expected = expected_parts(str(primary.info.get("artist", "")), str(primary.info.get("title", "")))
            lacking = [f"{p} of {primary.info.get('title')}" for p in expected if p not in parts]
            if args.allow_missing:
                notes += [f"no zip for the {what}: its sound is in the stem 'Other' there" for what in lacking]
            else:
                missing += lacking
            loaded.append([primary, *(load(parts[p]) for p in expected if p != primary_part and p in parts)])
        artist, title = str(loaded[0][0].info.get("artist", "")), base_title(str(loaded[0][0].info.get("title", "")))
        missing += missing_titles(artist, title, [str(f[0].info.get("title", "")) for f in loaded])
        if missing:
            raise PackError(f"--combine needs the zip of every part; missing {'; '.join(missing)}. With "
                            "--allow-missing, a part that lacks an instrument is taken without it")
        if len(loaded) < 2:
            raise PackError(f"--combine is for a song in several parts, and only one part of '{title}' is here: use "
                            f"{flag} without it")
        name = f"{artist or 'Unknown'} - {title or 'Untitled'} (jammit stems).mpak"
        out = Path(args.output) if args.output else Path(re.sub(r'[\\/:*?"<>|]+', "_", name))
        with tempfile.TemporaryDirectory(prefix="jcf2mpak-api-") as tmp:
            def build_with(reference: Path) -> Report:
                return combine(loaded, title, reference, out, audio_format=args.format, recording=args.recording,
                               keep_reference=args.keep_reference, systems_per_page=args.systems_per_page,
                               quality=args.quality)

            report = (_build_from_gtss(args, artist, title, Path(tmp), build_with)
                      if args.align_to_gtss else build_with(Path(args.align_to)))
    except (JcfError, NowlineError, AudioError, AlignError, PackError, FetchError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    report.warnings[:0] = notes
    print(f"wrote {out}")
    _print_report(report)
    return 0


def _each_song(args, groups: dict[tuple[str, str], dict[str, Path]], full_song) -> int:
    """Runs `full_song` on every song that has all its parts. A song that lacks some gets the guitar part's own pack,
    with its Band track, if it has one."""
    outdir = Path(args.output) if args.output else Path(".")
    outdir.mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    failed: list[str] = []
    for i, ((artist, title), parts) in enumerate(groups.items(), 1):
        expected = expected_parts(artist, title)
        missing = [p for p in expected if p not in parts]
        if not missing:
            item = parts[next(p for p in expected if p in parts)]
            print(f"[{i}/{len(groups)}] {item}")
            result = full_song(parts, None, outdir, args, skip_existing=not args.overwrite)
        elif "guitar" in parts:
            item = parts["guitar"]
            print(f"[{i}/{len(groups)}] {item}")
            print(f"no stems: missing {', '.join(missing)}; converting the guitar part without stems")
            result = _convert_one(item, None, outdir, set(), args, skip_existing=not args.overwrite)
        else:
            print(f"skipped {next(iter(parts.values())).name}: missing {', '.join(missing)}")
            result = SKIPPED
        done += result == 0
        skipped += result == SKIPPED
        if result == 1:
            failed.append(item.name)
    print(f"\n{done} converted, {skipped} skipped, {len(failed)} failed")
    for name in failed:
        print(f"  failed: {name}")
    return 1 if failed else 0


def _main_stems(args, src: Path) -> int:
    if src.is_dir() and not (src / "info.plist").is_file():  # a folder of songs: every song that has all its parts
        songs = _chosen(_song_groups(_find_inputs(src)), args.filter)
        if args.filter and not songs:
            print(f"error: no song's file name holds '{args.filter}'", file=sys.stderr)
            return 1
        return _each_song(args, songs, _convert_stems)
    # one song: its other parts are the zips beside it
    info = peek_info(src)
    if not info:
        print(f"error: {src}: not a Jammit song folder", file=sys.stderr)
        return 1
    key = _song_key(info)
    siblings = _find_inputs(src.resolve().parent)
    parts = _song_groups([src.resolve()] + [p for p in siblings if p != src.resolve()]).get(key, {})
    return _convert_stems(parts, Path(args.output) if args.output else None, Path("."), args)


def _convert_one(src: Path, output: Path | None, outdir: Path, used: set[Path], args, skip_existing: bool = False) -> int:
    """0 converted, 1 failed, SKIPPED when its .mpak already exists (only if `skip_existing`)."""
    try:
        jcf = load(src)
        if output:
            out = output
        else:
            out = outdir / (re.sub(r'[\\/:*?"<>|]+', "_", f"{jcf.info.get('artist', 'Unknown')} - {jcf.info.get('title', 'Untitled')}") + ".mpak")
            if out in used:  # another instrument of the same song
                stem = re.sub(r"(\.jcf)?\.zip$|\.jcf$", "", src.name, flags=re.I)
                out = out.with_name(f"{out.stem} ({stem}).mpak")
            used.add(out)  # recorded even when skipped, so the names of later instruments stay the same
            if skip_existing and out.exists():
                print(f"skipped {out} (already exists)")
                return SKIPPED
        report = convert(jcf, out, systems_per_page=args.systems_per_page, quality=args.quality,
                         audio_format=args.format)
    except (JcfError, NowlineError, AudioError, ValueError) as e:
        print(f"error: {src}: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out}")
    _print_report(report)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jcf2mpak", description="Convert a Jammit song folder (.jcf, or a zip of one) to a Music Pack (.mpak). Given a folder of songs, converts every .zip and .jcf in it.")
    ap.add_argument("input", nargs="+", help="a song folder, a .jcf.zip / .zip of one, or a folder holding several of these (with --align-to or --align-to-gtss, any number of one song's zips; --align-to-gtss also takes a folder of songs)")
    ap.add_argument("-o", "--output", help="output file (default: '<artist> - <title>.mpak' in the current directory); with a folder of songs, the output directory")
    ap.add_argument("--systems-per-page", type=int, default=7, help="systems of music on each PDF page (default 7)")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality of the PDF pages, 1-95 (default 90)")
    ap.add_argument("--format", choices=sorted(AUDIO_FORMATS), default="m4a", help="audio format for recordings: m4a (AAC, smaller) or flac (lossless) (default m4a)")
    ap.add_argument("--filter", metavar="TEXT", help="with a folder of songs, only those whose file name holds this text, such as 'dream theater'; case, spaces, underscores and punctuation are ignored")
    ap.add_argument("--overwrite", action="store_true", help="with a folder of songs, convert every song again instead of skipping those whose .mpak already exists")
    ap.add_argument("--stem", action="store_true", help="build the pack from the stems of every part (guitar, bass, drums, keys and vocals) instead of the Band track, so a reader can play any mix of them. Needs the zip of every part of the song, in the folder given or beside the zip given")
    ap.add_argument("--align-to", metavar="FILE", help="a .mpak with a Guitar Pro score and audio, or a .gp file with embedded audio: writes that score and audio as a .mpak with the song's stems as its default audio, their sync points moved from the audio's, and Jammit's PDF scores. Needs the zip of every part of the song, as --stem does")
    ap.add_argument("--align-to-gtss", metavar="HOST:PORT", help="as --align-to, but the file is the full band pack that guitar-tab-sync-service at this address makes for the song's artist and title; its job is waited for")
    ap.add_argument("--gtss-token", metavar="TOKEN", help="with --align-to-gtss, optional: the access token, for a service that requires one")
    ap.add_argument("--recording", metavar="ID", help="with an .mpak to align to: the full mix recording to align to (default: its first original recording)")
    ap.add_argument("--allow-missing", action="store_true", help="with --combine: go on when a part lacks the zip of an instrument. Its sound stays in the stem 'Other' there")
    ap.add_argument("--combine", action="store_true", help="with --align-to or --align-to-gtss, for a song that Jammit sells in parts, such as '(Pt. I)': the file is of the whole song, and the stems of every part are put one after another on their own timeline, with its sync points moved onto them. Needs the zip of every instrument of every part (see --allow-missing)")
    ap.add_argument("--keep-reference", action="store_true", help="with --align-to or --align-to-gtss: keep the reference's recordings, and the audio and sync points embedded in a .gp score (default: they are removed, so the stems are the only audio)")
    ap.add_argument("--log", metavar="FILE", default="jcf2mpak.log", help="file that everything printed is also appended to; it is kept until you delete it (default: jcf2mpak.log in the current directory)")
    ap.add_argument("--error-log", metavar="FILE", default="jcf2mpak.errors.log", help="file that errors and tracebacks alone are also appended to; it is kept until you delete it (default: jcf2mpak.errors.log in the current directory)")
    args = ap.parse_args(argv)
    if args.align_to is not None and args.align_to_gtss is not None:
        ap.error("give --align-to or --align-to-gtss, not both")
    if args.gtss_token is not None and args.align_to_gtss is None:
        ap.error("--gtss-token needs --align-to-gtss")
    if args.align_to is None and args.align_to_gtss is None:
        if args.combine:
            ap.error("--combine needs --align-to or --align-to-gtss")
        if args.recording or args.keep_reference:
            ap.error("--recording and --keep-reference need --align-to or --align-to-gtss")
        if len(args.input) > 1:
            ap.error("one input only, except with --align-to or --align-to-gtss")
    if args.allow_missing and not args.combine:
        ap.error("--allow-missing needs --combine")
    with logged(Path(args.log), Path(args.error_log)):
        return _run(args)


def _run(args) -> int:
    if args.align_to is not None or args.align_to_gtss is not None:
        return _main_align(args, [Path(p) for p in args.input])
    src = Path(args.input[0])
    if args.stem:
        return _main_stems(args, src)
    if src.is_dir() and not (src / "info.plist").is_file():
        inputs = _find_inputs(src)
        if inputs and args.filter:
            inputs = [p for p in inputs if _named(p, args.filter)]
            if not inputs:
                print(f"error: no file name holds '{args.filter}'", file=sys.stderr)
                return 1
        if inputs:
            outdir = Path(args.output) if args.output else Path(".")
            outdir.mkdir(parents=True, exist_ok=True)
            used: set[Path] = set()
            failed = skipped = 0
            for i, item in enumerate(inputs, 1):
                print(f"[{i}/{len(inputs)}] {item}")
                result = _convert_one(item, None, outdir, used, args, skip_existing=not args.overwrite)
                if result == SKIPPED:
                    skipped += 1
                else:
                    failed += result
            print(f"\n{len(inputs) - failed - skipped} converted, {skipped} skipped, {failed} failed")
            return 1 if failed else 0
    return _convert_one(src, Path(args.output) if args.output else None, Path("."), set(), args)


if __name__ == "__main__":
    sys.exit(main())

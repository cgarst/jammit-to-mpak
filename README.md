# jammit-to-mpak

Converts a Jammit song folder (`.jcf`, or a zip of one) into a [Music Pack](https://github.com/cgarst/MusicPackSpec)
(`.mpak`) file: the notation as PDF, the audio as AAC in an `.m4a` (or FLAC, with `--format flac`), and the cursor data as sync
points, so a reader can follow the score along with the recording.

[MajesticTab](https://github.com/cgarst/majestictab) is a compatible Music Pack reader.

```
pip install -e .
jcf2mpak "Dream_Theater_Under_a_Glass_Moon_guitar.jcf.zip"          # writes "Dream Theater - Under a Glass Moon.mpak"
jcf2mpak song_folder -o out.mpak --systems-per-page 7
jcf2mpak song_folder --format flac                                  # lossless FLAC audio instead of AAC
jcf2mpak ~/Jammit/songs -o ~/mpaks                                  # a folder of songs: converts every .zip and .jcf in it
```

Needs Python 3.10+, Pillow, NumPy, and `ffmpeg`/`ffprobe` on the PATH (Jammit's audio is AIFF-C IMA ADPCM, which ffmpeg decodes).

## Choosing songs from a folder (`--filter`)

With a folder of songs, `--filter` limits the run to the songs whose file names hold a text. Case, spaces, underscores
and punctuation are ignored, so `"dream theater"` matches `..._Dream_Theater_6_00_guitar.jcf.zip`. With `--stem` or
`--align-to-gtss`, a song that matches keeps all of its parts.

```
jcf2mpak downloads --stem -o mpaks --filter "dream theater"
```

## Logs

Everything `jcf2mpak` prints, errors and tracebacks included, is also appended to `jcf2mpak.log` in the current directory (`--log FILE` for another file). Errors and tracebacks alone are appended to `jcf2mpak.errors.log` there too (`--error-log FILE`). Nothing trims or deletes either file, so they grow until you delete them.

## What comes out

| Jammit | Music Pack |
|---|---|
| `<id>_jcfn_NN`, `<id>_jcft_NN` (PNG strips) | one PDF score for each notation and tab set, built from the strips, each with `origin` set to `Jammit`, so a reader can show the notation and tab sets of a song as one entry |
| `nowline.nodes` | a `pdf` sync file for each score: every beat gets a page and an `x`, `y` position |
| `beats.plist` | the recording's beat file (`beats/<recording>.json`), with downbeats |
| `sections.plist` | `sections` in the beat file, named from the section codes |
| `<id>_jcfx` (audio) | M4A or FLAC (see [Audio format](#audio-format---format)); see [Two modes](#two-modes-default-and---stem) for which tracks the pack gets |
| `patches.plist` and the `.L6T` files | the recording's tone file (`tones/<recording>.json`): which Line 6 patch each guitar track uses where, with the `.L6T` files stored as they are (see [Tone changes](#tone-changes)) |
| `info.plist` | `song`: title, artist, album, genre, publisher (`publishedBy`), composer (`writtenBy`), year (`copyright`) |
| `tuning.plist` | `instruments` (tuning) on the score |

In the default mode, "Band" is the first recording, so it is the one a reader plays first. The stems and the sync use its timeline (`syncFrom`).

The run prints what it carried, what it left out (cover art, `skillLevel`, `sku`, and so on, none of
which has a place in the specification), and any warnings.

## Audio format (`--format`)

| Value | Result |
|---|---|
| `m4a` (default) | AAC at 192 kbit/s in an MP4 container, with the index at the start of the file. The files are smaller, but the encoding is lossy. |
| `flac` | Lossless FLAC, in larger files. The tool writes 4096-sample blocks. Blocks under 256 samples are valid, but macOS WebKit can't decode them, so Safari and the MajesticTab desktop app would fail to play the audio. |

Jammit's audio is already lossy, so FLAC doesn't restore quality; it only avoids a second lossy encode. `--format` applies to every recording, including the `--stem` mix. `mpak-join` reads both formats.

## Two modes: default and `--stem`

Jammit sells a song as one zip for each instrument group it released: some of guitar, bass, drums, keys and vocals. Most
songs have all five, but some have fewer. Each zip holds the song with that group's part removed ("Band", the backing
track) and the group's own recording (a stem).

```
jcf2mpak Another_Day_guitar.jcf.zip                           # default: one group
jcf2mpak Another_Day_guitar.jcf.zip --stem                    # --stem: every group (the song's other zips are looked up beside it)
jcf2mpak ~/Jammit/songs --stem -o ~/mpaks                     # a folder: every song whose zips are all in it
```

| | Default | `--stem` |
|---|---|---|
| Input | the one zip or folder you give | every zip the song has, matched by artist and title in `info.plist` |
| Audio tracks | the group's stem or stems, plus a `Band` track (the `backing` recording, with `without` listing the stems it lacks) | a stem for each of the song's groups, and no `Band` track |
| What a reader can do | play along with the group muted, using `Band` | play all stems together as the full mix, or leave out any of them (for example no guitar, or no vocals) |
| Score and cursor | the group's own | from the first zip in the order guitar, bass, drums, keys, vocals |
| Output name | `<artist> - <title>.mpak` | `<artist> - <title> (stems).mpak` |

The tool knows which groups a song has from a built-in copy of the Jammit catalog (`src/jammit_to_mpak/catalog.py`). For a song
not in the catalog it expects all five. If you lack any expected zip, `--stem` refuses the song. In a folder of songs, it
skips that song and says what is missing.

### The `Other` stem

Some sound belongs to no group, such as percussion, strings or effects. With `--stem`, the tool checks whether the
stems leave out part of the first zip's full mix (its `Band` plus its stems). If they do, it renders the difference
(`Band - other stems`) as an `Other` stem (`instrument: "other"`), so all stems together still sum to the full mix.

The tool adds `Other` when the leftover is within 20 dB of the mix. Jammit's audio is lossy, so a leftover a few tens of
dB below the mix is only the codec's noise, and the tool ignores it.

## Tone changes

Jammit's guitar folders say which Line 6 amp and effects patch (`.L6T` file) the guitar uses and where it changes. The tool
turns that into a Music Pack tone file ([SPEC section 7, "Tone file"](https://github.com/cgarst/MusicPackSpec)), so a player
can set up the right tone at the right place.

- **One part for each guitar track.** `Track_1` and `Track_2` of `patches.plist` are the first and second audio track of the folder
  that is not "Band". Each part names its track (`trackName`) and links to the stem made from it (`stem`), so a reader
  that is told which stem the player replaces can pick the right part. Only the guitar folders have any: bass, drums,
  keys and vocal folders have empty lists.
- **Where a change falls.** Each change names a section and counts beats from its start (`Chorus 2`, `-4` is the pickup
  before it). The tool turns that into milliseconds on the beat grid, sorts the changes (the numbering in `patches.plist`
  is not in time order), and keeps the section name in `section`. A change counted back before the first beat applies from the start.
- **Patches.** Each `.L6T` file is stored once under `tones/`, with `format: "line6-l6t"`. Its name is the part of the file
  name that the song's files do not share (`2chorus`, `main`), and `notes` has the preset name that the file holds. The
  names are the Jammit authors', so the tool does not say whether a tone is clean or distorted.
- **Pickup.** `pickupType` and `pickupPosition` are kept as they are in an `x-jammit-pickup` field on the change, with the
  meaning unknown.
- **Placed by the other recordings.** The tone file is on the recording that holds the beat file; every other recording
  inherits it (`syncFrom`), so it applies whichever stems are played. `mpak-join` merges the tone files of the parts of a long song.

A change that cannot be placed is left out with a warning, and the rest of the file is kept: a marker that is not a section of
the song (about 5% of the changes in the folders tried, mostly sections with a name that has a code too rare to learn), a marker
that names two sections, or a beat outside the song. Where two changes fall at the same time the later one is kept.

## Adding the stems to a Guitar Pro pack (`--align-to`)

```
jcf2mpak Another_Day_guitar.jcf.zip --align-to "Another Day.mpak"           # a pack with a .gp score and audio
jcf2mpak Another_Day_*.jcf.zip --align-to "Another Day.gp" -o out.mpak      # a .gp file with embedded audio
```

Needs the zip of every part of the song, as `--stem` does; the other parts are looked up beside the zips given. The
default output is `<artist> - <title> (jammit stems).mpak`.

The output holds:

| | Contents |
|---|---|
| Scores | the Guitar Pro score first (without any audio it carried, see below), then Jammit's PDF scores for every part |
| Recordings | the stems (and `Other`, as with `--stem`) only. The reference's own recordings (the full mix, backing tracks and any others) are removed, with their audio and sync files, once aligned against |
| Sync | for the Guitar Pro score, the reference's points moved onto Jammit's timeline; for the PDFs, Jammit's own cursor data |
| Beats | Jammit's |

Jammit's audio is not trimmed, padded, resampled or changed in level. Only the sync points move. The tool compares
where the notes start in Jammit's full mix and in the reference audio, and finds a start offset and a speed difference
(two transfers of one recording often differ by a few tenths of a percent, and by up to a few percent; speeds within 8%
are searched). Where no single speed fits the whole song, it follows the difference along the song, including a sudden
jump where one of the two has a little more or less in it, if the song runs steadily on both sides. The reference may be
a different mix or master. A different performance or edit is refused. The run prints the offset, the speed, any jumps,
how well they fit, and any stretch of the song that does not fit.

When the reference has bars from before Jammit's audio starts, the bar times are written as points that name their bar,
and the early bars are left out. This works only for a `.gp` score without jumps, such as a D.S., and a list with no more
times than the score has played bars, counting its repeats and alternate endings;
otherwise such a song is refused. Bars that the reference gives the same time are set 1 ms apart, with a warning.

A reader ignores a whole list of bar times that is longer than the score plays bars. Where the list has one time too
many, which is where the last bar ends, that time is left out, with a warning. A longer surplus is kept as it is, and
the run warns that a reader will ignore the list.

The stems are therefore on a different timeline from the reference's recordings, and have their own sync. The
reference's sync is only as accurate as it was: moving it does not correct bars that were placed early or late.

| Option | Meaning |
|---|---|
| `--keep-reference` | keep the reference's recordings after the stems, with their audio and sync files unchanged, and store the Guitar Pro score exactly as supplied |
| `--recording ID` | the full mix recording of an `.mpak` to align to (default: its first original recording) |

Without `--keep-reference`, a `.gp` score that carries audio is not stored as supplied. The tool cuts out
the backing track, the audio and the sync points, and leaves the rest of the score as it was. The bars do not change,
so the pack's sync points still apply; the score's `sha256` and `size` are those of the new file.

The reference must hold its audio (a file in the pack, or audio embedded in the `.gp`). A YouTube link alone cannot be
aligned.

### Getting the file from guitar-tab-sync-service (`--align-to-gtss`)

Instead of a file, give the address of a running
[guitar-tab-sync-service](https://github.com/cgarst/guitar-tab-sync-service), which makes one:

```
jcf2mpak Another_Day_guitar.jcf.zip --align-to-gtss 127.0.0.1:47810
jcf2mpak Another_Day_guitar.jcf.zip --align-to-gtss 127.0.0.1:47810 --gtss-token <token>   # a service that asks for one
```

The tool searches the service for the song's artist and title from `info.plist` and takes the first match if it has
that title (a scene number before it, such as `Scene Two: II.`, is ignored). If it does not, the tool looks through the
service's other matches for one that does, preferring the same artist, and the song fails when none has it. A title that
adds a note in brackets, such as `Hollow Years (Live, Budokan)`, also makes the tool look: it takes a closer title if
the service offers one, and the first match if not. (The job for a rejected first match is left running on the service.)
A title numbered within a longer work, such as `A Mind Beside Itself II. Voices`, that is not found whole is searched
for again as what follows the Roman numeral (`Voices`), and then only a song by the same artist is taken.
When the audio of the song it takes does not match Jammit's, the tool tries the artist's other versions of the title in
the service's matches, such as `Anybody Listening? V2` or one with a note in brackets, and uses the first that aligns,
with a warning that names it. Each one is another job for the service.
It aligns to the song's full band pack. Everything under [`--align-to`](#adding-the-stems-to-a-guitar-pro-pack---align-to) applies, with
that pack as the reference.

- The address is `host:port`, which means `http`; give `https://...` for a service behind TLS. A path prefix is kept.
- `--gtss-token` is optional: only a service that was set up with an access token needs it.
- The tool prints the job's progress and waits as long as the job takes. If you press Ctrl-C, the job keeps running on
  the service, and the same command picks it up. If the service has deleted a finished job's files, the song is run
  again.
- The download is deleted after the run.

Given one folder of songs, it does every song in it, one job at a time, and `-o` is the output directory:

```
jcf2mpak ~/Jammit/songs --align-to-gtss 127.0.0.1:47810 -o ~/mpaks
```

- A song whose `(jammit stems).mpak` already exists is skipped without asking the service; `--overwrite` does it again.
- A song that lacks the zip of some part gets the guitar part's own pack, with its Band track and without alignment, as
  with `--stem`. Without a guitar zip it is skipped.
- A song that fails (no match, a job that fails, audio that cannot be aligned) is reported and the run goes on. The
  names of the failed songs are listed at the end. No other pack is written in its place.
- A folder that holds one song, with `-o` naming a `.mpak`, is written to that file.

`--align-to` takes one song only.
- The tool prints the artist and song it was matched to (`gtss matched:`) and the song's page at the tab source. Check
  them: a different song or performance is refused at alignment.

## A song in several parts, with one file of the whole song (`--combine`)

Jammit sells some long songs in parts, such as `A Change of Seasons (Pt. I)` to `(Pt. VI,VII)`. `--combine` puts all of
them into one pack, aligned to one file of the whole song:

```
jcf2mpak *Change_of_Seasons*.zip --combine --align-to-gtss 127.0.0.1:47810 --gtss-token <token>
jcf2mpak X_Pt_I_guitar.jcf.zip --combine --align-to "X.mpak"    # the other zips are looked up beside it
```

It needs the zip of every instrument of every part that the catalog lists. With `--allow-missing`, a part that lacks an
instrument's zip is taken without it: that instrument's sound stays in the stem `Other` there, and the run says so. A
whole part cannot be missing. With `--align-to-gtss`, the service is asked
for the title without `(Pt. ...)`. The default output is `<artist> - <title> (jammit stems).mpak`.

Everything under [`--align-to`](#adding-the-stems-to-a-guitar-pro-pack---align-to) applies: Jammit's audio is not
resampled or changed in level, only sync points move, and the reference's recordings are removed unless
`--keep-reference` is given. On top of that:

| | Contents |
|---|---|
| Stems | one for each of Jammit's tracks, the parts' audio on one timeline. A track that a part lacks is silent there. `Guitar` in one part goes into `Guitar 1` where other parts number their guitars |
| Scores | the Guitar Pro score, then Jammit's notation, one PDF for each track with the pages of the parts in order |
| Beats, sections, cursor, tones | Jammit's |

- Each part's full mix is aligned to the reference, and that sets where the part starts: the first at 0, and each next
  one so that it and the part before agree on the moment of the song where they change over. Where they overlap their
  audio is added together (Jammit fades one out and the other in), and the beats, cursor and tones change over at one
  time, which the run prints.
- A part whose audio cannot be aligned as a whole, because the delay changes too fast or jumps by seconds, is aligned
  **bar by bar** instead, between its neighbours: each bar of the Guitar Pro score is matched to a downbeat of Jammit's
  by its number of beats, the audio around it, and a delay that changes little from bar to bar or jumps once. The score's
  sync then lands on Jammit's downbeats. The run warns for such a part: check its cursor by ear. This needs at least one
  part that aligns the usual way, part numbers in the titles, and bar times in the reference's sync.
- A part that cannot be aligned either way fails the song.

[`mpak-join`](#joining-the-parts-of-a-long-song-mpak-join) instead glues finished packs end to end, with no reference.

## How the cursor data works

`nowline.nodes` holds, for each notation track, one record for each beat of `beats.plist`: a packed
`(system << 16) | bar` and the pixel `x` in the strip. The strips are one tall image cut into systems of `scoreSystemInterval` pixels. This tool lays `--systems-per-page`
systems on each PDF page with no margins, so a beat's page, `x` and `y` follow exactly. See `src/jammit_to_mpak/nowline.py`.

Section codes were read off the titles printed in the notation of real songs; unknown codes are written as
`Section <code>` with a warning (`src/jammit_to_mpak/sections.py`).

## Joining the parts of a long song (`mpak-join`)

```
mpak-join "X (Pt. I) (stems).mpak" "X (Pt. II, III) (stems).mpak" "X (Pt. IV) (stems).mpak" -o "X (stems).mpak"
```

Glues packs end to end, in the order given. Scores are appended page after page; each part's beats, sections and sync
points move by the length (and pages) of the parts before it; every audio track is the parts' audio joined without a gap
(decoded and re-encoded once, each part trimmed or padded to the timeline recording's length so the stems stay aligned).
A track some part lacks is silent for that part. Scores, tracks and sync files are not added or dropped. A score has one
tuning, so where the parts differ the one with the most strings is written. The title defaults to the first part's
without `(Pt. ...)`; `--title` overrides it.

## Limits

- One song folder is one instrument group (guitar, bass, drums, keys or vocals). Folders of the same song are merged only with `--stem`.
- The click and the user track are not files in the folder, so they are not written.
- Audio offsets that other tools hard-code for a few songs are not applied.

## Tests

```
pip install -e ".[test]"
MPAK_SPEC_DIR=/path/to/MusicPakSpec pytest
```

The tests build a tiny synthetic song folder; the repository holds no real song data. With `MPAK_SPEC_DIR` set (and
`node`), they also run the specification's reference validator on the output.

## License

Mozilla Public License 2.0; see [LICENSE](LICENSE).

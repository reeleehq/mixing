> built 2026-12-23 03:22 UTC from d59109a (main) · mixing 0.0.148. Details: build_info.json

# index.html.md

# mixing

Tools for **video and audio editing** in Python — slicing, fades, audio replace/mix, Ken Burns, thumbnails, subtitles, speech-to-text + filler removal, TTS dubbing, and chapter detection.

```bash
pip install 'mixing[media]'   # audio + video editing (moviepy, opencv, scipy, pydub)
pip install mixing            # base: only the pure modules (srt, chapters, errors, util, egress, transcript, TTS)
```

The base install is light on purpose: it carries no media backend (and so no bundled ffmpeg binary). `mixing.audio` and `mixing.video` need the `media` extra; importing them without it raises an `ImportError` that says so.

## Quick start

```python
import mixing  # cheap: no moviepy/opencv loaded yet

assert mixing.has_ffmpeg()  # most ops need ffmpeg on PATH

# --- audio ---
from mixing.audio import Audio

Audio("song.mp3")[10:30].fade_in(2).fade_out(3).save(output="clip.mp3")

# --- video ---
from mixing.video import replace_audio, ken_burns_video

replace_audio("clip.mp4", "music.mp3", mix_ratio=0.7, output="mixed.mp4")
ken_burns_video("cover.jpg", duration=8, output="cover.mp4")

# --- transcript: remove "uh"/"um" (ElevenLabs Scribe + ffmpeg) ---
from mixing.transcript import remove_fillers

result = remove_fillers("talk.mov", "out/")  # uses $ELEVENLABS_API_KEY
print(result.cleaned_media)
```

## Core ideas (learn once)

**The `output` protocol.** Every result-producing function takes one `output`
argument whose *role* is constant and *type* is open:

```python
crop_video("in.mp4", 5, 15, output="out.mp4")  # file → writes it, returns Path
crop_video("in.mp4", 5, 15, output="clips/")  # dir  → auto-named file inside
crop_video("in.mp4", 5, 15)  # None → saves beside the input
fade_in("in.mp3", output=lambda audio: audio)  # callable → receives the result
```

Object producers (audio editing) return the in-memory object when `output=None`, so you can chain and save when ready. Functions that emit *several* artifacts qualify the destinations (`remove_fillers(media, output_dir=…, output_media=…)`).

**Lazy & tiered.** `import mixing` (and `import mixing.chapters` /
`mixing.srt`) pull **no** heavy backends; moviepy/opencv/pydub load only when you touch a name that needs them. Import the facade (`mixing.Video`) or the subpackage (`from mixing.video import Video`).

**Sliceable media.** `Audio` and `Video` are lazy, sliceable, context-managed
views:

```python
from mixing.video import Video

with Video("movie.mp4") as v:
    v[10:30].save(output="cut.mp4")  # seconds; v[100] returns a single frame
```

**Logging, not printing.** `mixing` never writes progress messages to stdout —
every module logs through `logging.getLogger(__name__)`, and the package root carries a `NullHandler`, so `mixing` is silent by default. This keeps library calls usable from a stdout-parsing consumer. To see mixing’s own progress messages (e.g. while working interactively, or when an operation like `mixing.video.genai.generate_video` fails and you want the full diagnostic), opt in with:

```python
import logging

logging.basicConfig(level=logging.INFO)  # or level=logging.ERROR for errors only
```

## Requirements

- **ffmpeg** on PATH (most operations). macOS: `brew install ffmpeg`;
  Debian/Ubuntu: `sudo apt install ffmpeg`; Windows: download from [ffmpeg.org](https://ffmpeg.org/download.html) and add `bin` to PATH.
- **ElevenLabs API key** for `mixing.transcript` / `mixing.dubbing`
  (`ELEVENLABS_API_KEY` or `ELEVEN_API_KEY`, or pass `api_key=`). Responses are cached on disk, so re-runs are free and offline.
- **Google Cloud** auth for AI video generation
  (`mixing.video.genai`, Vertex AI Veo).

### Optional extras

```bash
pip install mixing[media]      # moviepy / opencv / scipy / pydub: mixing.audio + mixing.video
pip install mixing[audio]      # an alias: media + soundfile (kept for existing installs)
pip install mixing[widget]     # interactive Jupyter audio widget
pip install mixing[gen]        # Google Vertex AI Veo generation
pip install mixing[llm]        # aix — chapter titling + SRT translation
pip install mixing[clipboard]  # get file paths from the clipboard
pip install mixing[beats]      # librosa — beat/downbeat/onset analysis
pip install mixing[ml]         # torch + transformers — find_segments(strategy="audioset"): songs vs jingles vs talk
```

## What’s inside

| Subpackage           | Highlights                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
|----------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `mixing.audio`       | `Audio`, `fade_in/out`, `crop_audio`, `concatenate_audio`, `overlay_audio`, `loop_audio`, `duck_audio`, `find_audio_offset`, `find_segments`/`extract_segments` (incl. `strategy="audioset"`, extra `ml`), `text_before_segments`, `find_talk_edges` (host talk at a song’s start/end), `beat_grid`/`BeatGrid` (extra `beats`), `loudness` (BS.1770 LUFS), `level_turns` (per-speaker loudness matching), `process_turns`, `voice_profile` (per-speaker f0/loudness/timbre), `shift_pitch` (formant-preserving with rubberband) |
| `mixing.video`       | `Video`, `crop_video`, `loop_video`, `change_speed`, `replace_audio`, `normalize_audio`, `overlay_ambient_bed`, `ken_burns_video`/`ken_burns_film`, `concatenate_videos` (+ transitions: `crossfade_transition`, `fade_through_black`, …), `make_thumbnail`, `write_subtitles_in_video`, `SOCIAL_SIZES`                                                                                                                                                                                                                         |
| `mixing.video.genai` | `generate_video` (Vertex AI Veo)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `mixing.transcript`  | `transcribe`, `remove_fillers`, `srt_for_media`, `words_to_srt`/`words_to_prose`                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `mixing.chapters`    | `detect_chapters`, `Chapter`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `mixing.dubbing`     | `text_to_speech`, `list_voices`, `translate_srt`, `dub_video_from_srt`                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `mixing.srt`         | `Cue`, `parse_srt`, `dump_srt`, `seconds_to_srt_time`                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

See the [skills](.claude/skills/) for the full, example-driven API of each.

## Driving it with AI agents

`mixing` is built to be driven by AI coding agents. The fastest, most reliable way to use it is through the bundled **skills** and **agents** in
[`.claude/`](.claude/) — task-oriented playbooks that encode the right functions, the calling conventions, and the gotchas, so an agent gets it right the first time.

**Skills** (`.claude/skills/`) — *how to use mixing for a task*:

| Skill                                                            | Use it for                                                                          |
|------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`mixing`](.claude/skills/mixing/SKILL.md)                       | **Start here** — router, architecture, the `output` protocol, extras                |
| [`mixing-audio`](.claude/skills/mixing-audio/SKILL.md)           | slice, fade, crop, concat, overlay, normalize, align, segment audio                 |
| [`mixing-video`](.claude/skills/mixing-video/SKILL.md)           | slice, crop, loop, speed, replace/normalize audio, Ken Burns, thumbnails, subtitles |
| [`mixing-transcript`](.claude/skills/mixing-transcript/SKILL.md) | transcribe, remove fillers, SRT/prose, chapters                                     |
| [`mixing-dubbing`](.claude/skills/mixing-dubbing/SKILL.md)       | TTS re-voicing & SRT translation                                                    |

**Agents** (`.claude/agents/`):

- [`mixing-editor`](.claude/agents/mixing-editor.md) — performs an editing task end-to-end (“edit this media …”).
- [`mixing-dev`](.claude/agents/mixing-dev.md) — works *on* the mixing codebase.

Using Claude Code? These are discovered automatically from `.claude/`. The architectural contract they share lives in [`.claude/CLAUDE.md`](.claude/CLAUDE.md).

## License

Apache-2.0


# api.html.md

# API reference

| [`mixing`](_autosummary/mixing.html.md#module-mixing)   | Tools for video and audio editing.   |
|-------------------------------------------------------------------------|--------------------------------------|


# _autosummary/mixing.html.md

# mixing

Tools for video and audio editing.

`mixing` is organized into focused subpackages, each with a clear dependency
footprint so you only pay for what you import:

- `mixing.audio` — sliceable `Audio`, fades, crop,
  concat, overlay, alignment, segmentation (needs `pydub`).
- `mixing.video` — sliceable `Video`, crop, loop,
  audio replace/normalize, Ken Burns, thumbnails, subtitles (needs `moviepy`
  / `opencv`).
- [`mixing.transcript`](_autosummary/mixing.transcript.html.md#module-mixing.transcript) — speech-to-text (ElevenLabs Scribe, stdlib HTTP),
  filler removal, transcript formats (no heavy deps).
- [`mixing.dubbing`](_autosummary/mixing.dubbing.html.md#module-mixing.dubbing) — text-to-speech re-voicing / translation from SRT.
- [`mixing.srt`](_autosummary/mixing.srt.html.md#module-mixing.srt) — canonical SRT/timeline parsing & formatting (pure).
- [`mixing.chapters`](_autosummary/mixing.chapters.html.md#module-mixing.chapters) — transcript → chapter markers (pure; LLM optional).
- [`mixing.edit`](_autosummary/mixing.edit.html.md#module-mixing.edit) — render a re-edit from sound and picture edit lists,
  frame-exact (stdlib + ffmpeg; stills via `burns`).

**Lazy by design.** Importing `mixing` (or a light submodule such as
`mixing.chapters` / `mixing.srt`) does **not** import `moviepy` or
`opencv`. The heavy backends load only when you first touch a name that needs
them — e.g. `mixing.Video` or `from mixing.video import replace_audio`.

The top-level namespace is a curated, lazily-resolved facade over the
subpackages; see `__all__`. For the full surface of a subsystem, import
it directly (`from mixing.audio import ...`).

### Functions

| [`detect_chapters`](_autosummary/mixing.html.md#mixing.detect_chapters)(transcript, \*[, duration, ...])   | Detect chapter markers from a `transcript`.                                                              |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| [`dump_srt`](_autosummary/mixing.html.md#mixing.dump_srt)(cues)                                     | Serialize cues back to SRT text, renumbering from 1.                                                     |
| [`has_ffmpeg`](_autosummary/mixing.html.md#mixing.has_ffmpeg)()                                       | Return True if the `ffmpeg` binary is available on `PATH`.                                               |
| [`parse_srt`](_autosummary/mixing.html.md#mixing.parse_srt)(srt_text)                                | Parse SRT text into a list of [`Cue`](_autosummary/mixing.html.md#mixing.Cue) objects.              |
| [`parse_vtt`](_autosummary/mixing.html.md#mixing.parse_vtt)(vtt_text, \*[, clean])                   | Parse WebVTT into cues; the counterpart of [`parse_srt()`](_autosummary/mixing.html.md#mixing.parse_srt). |
| [`parse_vtt_words`](_autosummary/mixing.html.md#mixing.parse_vtt_words)(vtt_text)                          | Parse a WebVTT caption file into a word list shaped like Scribe's.                                       |
| [`remove_fillers`](_autosummary/mixing.html.md#mixing.remove_fillers)(input_media, output_dir, \*[, ...]) | End-to-end filler removal.                                                                               |
| [`seconds_to_srt_time`](_autosummary/mixing.html.md#mixing.seconds_to_srt_time)(seconds)                       | Format a time in seconds as an SRT timestamp `HH:MM:SS,mmm`.                                             |
| [`srt_for_media`](_autosummary/mixing.html.md#mixing.srt_for_media)(media, \*[, srt_path, reuse, ...])   | Return `(srt_text, srt_path)` for `media`, transcribing if needed.                                       |
| [`srt_time_to_seconds`](_autosummary/mixing.html.md#mixing.srt_time_to_seconds)(timestamp)                     | Parse an `HH:MM:SS,mmm` (or `.mmm`) SRT timestamp to seconds.                                            |
| [`text_to_speech`](_autosummary/mixing.html.md#mixing.text_to_speech)(text, voice_id, \*[, api_key, ...]) | Synthesize `text` to speech with ElevenLabs and return audio bytes.                                      |
| [`transcribe`](_autosummary/mixing.html.md#mixing.transcribe)(audio, \*[, api_key, model_id, ...])    | Transcribe `audio` with ElevenLabs Scribe.                                                               |
| [`translate_srt`](_autosummary/mixing.html.md#mixing.translate_srt)(srt, target_language, \*[, ...])     | Translate the cue text of an SRT to `target_language`, keeping timings.                                  |

### Classes

| [`Chapter`](_autosummary/mixing.html.md#mixing.Chapter)(start, title)                          | A chapter marker: a start time (seconds) and a short title.                                              |
|-------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| [`Cue`](_autosummary/mixing.html.md#mixing.Cue)(index, start, end, text)                   | One SRT subtitle cue.                                                                                    |
| [`FillerRemovalResult`](_autosummary/mixing.html.md#mixing.FillerRemovalResult)(cleaned_media, ...[, ...]) | Paths and computed ranges produced by [`remove_fillers()`](_autosummary/mixing.html.md#mixing.remove_fillers). |

### Exceptions

| [`GainCappedWarning`](_autosummary/mixing.html.md#mixing.GainCappedWarning)([message, subject, ...])   | A leveling gain was capped at `max_gain_db` (it would mostly amplify noise).   |
|-----------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| [`MixingError`](_autosummary/mixing.html.md#mixing.MixingError)                                  | Base for every error `mixing` raises on its own behalf.                        |
| [`WindowTooWideForClip`](_autosummary/mixing.html.md#mixing.WindowTooWideForClip)(\*, clip_index, ...)    | An explicit analysis window leaves a clip no second, independent look.         |

### *class* mixing.Chapter(start, title)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A chapter marker: a start time (seconds) and a short title.

### *class* mixing.Cue(index, start, end, text)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One SRT subtitle cue.

#### index

1-based cue number.

* **Type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### start

Start time in seconds.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### end

End time in seconds.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### text

Cue text (may contain embedded newlines).

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### *property* duration *: [float](https://docs.python.org/3/builtins/functions.html#float)*

Cue duration in seconds (never negative).

### *class* mixing.FillerRemovalResult(cleaned_media, transcript_md, transcript_srt, cleaned_md, cleaned_srt, scribe_json, cuts_json, keeps_json, duration, cuts=list(), keeps=list())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Paths and computed ranges produced by [`remove_fillers()`](_autosummary/mixing.html.md#mixing.remove_fillers).

### *exception* mixing.GainCappedWarning(message='', `*`, subject=None, measured_lufs=None, target_lufs=None, requested_gain_db=None, max_gain_db=None)

Bases: [`UserWarning`](https://docs.python.org/3/builtins/exceptions.html#UserWarning)

A leveling gain was capped at `max_gain_db` (it would mostly amplify noise).

Raised (as a warning) by `mixing.loudness.level_group()` and
`mixing.loudness.level_file()`. A `UserWarning` subclass, so a caller
can tell it from any other warning
(`warnings.catch_warnings` + `issubclass`, or a `"error"` filter on
this class alone), with the numbers as attributes.

#### subject

what was leveled (`level_group`’s `subject=`, default
`"group"`; `level_file`’s source file name).

#### measured_lufs

its measured loudness.

#### target_lufs

the loudness asked for.

#### requested_gain_db

the gain that would have reached it.

#### max_gain_db

the cap the gain was held to.

### *exception* mixing.MixingError

Bases: [`Exception`](https://docs.python.org/3/builtins/exceptions.html#Exception)

Base for every error `mixing` raises on its own behalf.

### *exception* mixing.WindowTooWideForClip(`*`, clip_index, clip_duration_s, window_s, hop_s, max_window_s)

Bases: [`MixingError`](_autosummary/mixing.errors.html.md#mixing.errors.MixingError), [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError)

An explicit analysis window leaves a clip no second, independent look.

Raised by `mixing.audio.align_clips_to_reference()` when the caller passes a
`window_s` wider than [`max_window_s`](_autosummary/mixing.html.md#mixing.WindowTooWideForClip.max_window_s) — the length above which the clip holds
no second INDEPENDENT window, so the consensus vote has nothing to arbitrate and
`support` comes back `None`.

Why an error and not a clamp or a silent single window: the caller asked for a
windowed vote and would otherwise receive a single whole-clip correlation whose
only signal is the ABSENCE of a support number — indistinguishable from a clip
that is genuinely too short to support at any window (issue #43). Clamping would
be worse still: an explicit `window_s` is the caller saying what a window means
for their material, and silently measuring at a different one makes `support`
incomparable across a set for a reason nothing reports.

It subclasses [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError) because it is an argument that cannot be honored,
so existing `except ValueError` handlers around alignment keep working.

#### clip_index

Position of the offending clip in the `clips` sequence, or
`None` when the caller did not identify one.

#### clip_duration_s

The clip’s duration in seconds.

#### window_s

The window that was asked for.

#### hop_s

The hop in force — the caller’s, or the one derived from `window_s`.
Reported because it is part of the grid that was asked for; it is NOT part
of the bound, which does not depend on it (see
`_max_supportable_window_s()`).

#### max_window_s

The largest window that still leaves this clip a second,
independent look. The bound is inclusive, so for any clip long enough to be
worth aligning a retry at exactly this window measures — which is what makes
it worth reporting. A degenerate clip of a sample or two has no such window
at all; the value is floored at one sample there and is a lower bound rather
than a promise.

### mixing.detect_chapters(transcript, `*`, duration=None, min_chapters=3, max_chapters=8, min_spacing=10.0, target_count=None, segment_fn=None, model=None)

Detect chapter markers from a `transcript`.

* **Parameters:**
  * **transcript** – One of — a Scribe response `dict` (with `"words"`), a
    Scribe `words` list, SRT text, or a list of cue dicts/objects
    exposing `start`/`end`/`text`.
  * **duration** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Media duration in seconds. Inferred from the transcript’s
    last timestamp when omitted; used to choose a sensible chapter
    count and to bound the final marker.
  * **min_chapters** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Minimum chapters worth showing. If fewer survive the
    constraints, an **empty list** is returned.
  * **max_chapters** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Upper bound on chapter count.
  * **min_spacing** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Minimum seconds between consecutive chapters (players such
    as YouTube require >= 10s).
  * **target_count** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Desired chapter count. When omitted, scales with
    `duration` (roughly one chapter per ~1.5 min, clamped to
    `[min_chapters, max_chapters]`).
  * **segment_fn** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)], [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]]) – Pluggable segmenter `(segments, target_count) -> [{start,
    title}]`. Defaults to `default_segment_fn()` (LLM-backed).
  * **model** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional LLM model override for the default segmenter.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Chapter`](_autosummary/mixing.chapters.html.md#mixing.chapters.Chapter)]
* **Returns:**
  A list of [`Chapter`](_autosummary/mixing.html.md#mixing.Chapter), first at `0:00`, spaced by at least
  `min_spacing` — or `[]` when the media can’t support
  `min_chapters` (e.g. it is too short).

### mixing.dump_srt(cues)

Serialize cues back to SRT text, renumbering from 1.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.has_ffmpeg()

Return True if the `ffmpeg` binary is available on `PATH`.

Most real video work in `mixing` (concatenation, trim/pad, dimension
normalization, audio replacement) shells out to ffmpeg via moviepy.
Without it, some operations degrade silently — producing wrong-duration
or lower-quality output instead of failing. Callers should check this at
startup and refuse to run rather than emit broken media.

```pycon
>>> isinstance(has_ffmpeg(), bool)
True
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### mixing.parse_srt(srt_text)

Parse SRT text into a list of [`Cue`](_autosummary/mixing.html.md#mixing.Cue) objects.

Tolerant of blank-line spacing variations and of either `,` or `.` as
the millisecond separator. Cues without a valid time line are skipped.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]

### mixing.parse_vtt(vtt_text, `*`, clean=True)

Parse WebVTT into cues; the counterpart of [`parse_srt()`](_autosummary/mixing.html.md#mixing.parse_srt).

Tolerates a missing hour field, cue settings, and `NOTE`/`STYLE` blocks.
Cue identifiers are dropped: `Cue.index` is the cue’s 1-based position in
the file. A cue with no text is kept (`text=""`). With `clean` (default)
inline timestamp and `<c>` tags are stripped, entities unescaped and all
whitespace, line breaks included, collapsed to single spaces; `clean=False`
keeps each cue’s text as written (lines joined by newlines).

```pycon
>>> [(c.start, c.end, c.text) for c in parse_vtt(
...     "WEBVTT\n\n01:02.500 --> 01:04.000\n<c>Hi</c> there")]
[(62.5, 64.0, 'Hi there')]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]

### mixing.parse_vtt_words(vtt_text)

Parse a WebVTT caption file into a word list shaped like Scribe’s.

Each entry is `{"text", "start", "end", "type": "word"}` (seconds), the same
shape [`mixing.transcript.transcribe()`](_autosummary/mixing.transcript.html.md#mixing.transcript.transcribe) returns under `"words"`, so the
result plugs into the word-level helpers (`words_to_srt`,
`mixing.audio.segmentation.text_before_segments()`, …).

YouTube auto-captions carry per-word timings as inline `<hh:mm:ss.mmm>`
tags; text before a line’s first tag takes the cue start (or, on a later
line of the same cue, the latest timing seen), and the rolling duplicate lines
(no inline timings) are ignored. A file with no inline timings falls back to
one entry per cue (its whole text). A word ends where the next one starts
(capped at its cue end). Tags are stripped and HTML entities unescaped.

```pycon
>>> vtt = '''WEBVTT
...
... 00:00:12.240 --> 00:00:15.509 align:start position:0%
... Music<00:00:12.639><c> with</c><00:00:12.800><c> meaning</c>
...
... 00:00:15.509 --> 00:00:15.519 align:start position:0%
... Music with meaning
... '''
>>> [(w["text"], w["start"]) for w in parse_vtt_words(vtt)]
[('Music', 12.24), ('with', 12.639), ('meaning', 12.8)]
>>> parse_vtt_words("1\n00:01.000 --> 00:02.500\nRock &amp; roll\n\nNOTE hi\n")
[{'text': 'Rock & roll', 'start': 1.0, 'end': 2.5, 'type': 'word'}]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### mixing.remove_fillers(input_media, output_dir, `*`, output_media=None, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}), api_key=None, scribe_kwargs=None, apply_keeps_kwargs=None, extract_audio_kwargs=None, keep_intermediate=True, scribe_data=None)

End-to-end filler removal.

* **Parameters:**
  * **input_media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Video or audio file to clean.
  * **output_dir** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Directory to write transcripts and intermediate files into.
    Created if missing.
  * **output_media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Output cleaned media path. Defaults to
    `output_dir / f"{stem}.cleaned.mp4"`.
  * **audio_events** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default filler / event sets.
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – ElevenLabs API key (else env `ELEVENLABS_API_KEY` or `ELEVEN_API_KEY`).
  * **scribe_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to [`transcribe()`](_autosummary/mixing.html.md#mixing.transcribe).
  * **apply_keeps_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to `apply_keeps()`.
  * **extract_audio_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to `extract_audio()`
    (`ffmpeg=`, `timeout=`, …).
  * **keep_intermediate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If `False`, delete the extracted audio file.
  * **scribe_data** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – If provided, skip the network call and use this dict
    (must match Scribe’s response shape). Useful for tests / replays.
* **Return type:**
  [`FillerRemovalResult`](_autosummary/mixing.transcript.pipeline.html.md#mixing.transcript.pipeline.FillerRemovalResult)
* **Returns:**
  A [`FillerRemovalResult`](_autosummary/mixing.html.md#mixing.FillerRemovalResult) with file paths and the computed
  cut/keep ranges.

### mixing.seconds_to_srt_time(seconds)

Format a time in seconds as an SRT timestamp `HH:MM:SS,mmm`.

Milliseconds are *rounded* (not truncated), with carry handled correctly,
and negative inputs clamp to zero.

```pycon
>>> seconds_to_srt_time(2592.187)
'00:43:12,187'
>>> seconds_to_srt_time(1.5)
'00:00:01,500'
>>> seconds_to_srt_time(-3)
'00:00:00,000'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.srt_for_media(media, `*`, srt_path=None, reuse=True, refresh=False, cache=True, max_chars=80, \*\*transcribe_kwargs)

Return `(srt_text, srt_path)` for `media`, transcribing if needed.

* **Parameters:**
  * **media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Audio or video file (Scribe extracts audio from video).
  * **srt_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Where the SRT lives/should be written. Defaults to the media
    path with an `.srt` suffix.
  * **reuse** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` (default) and the SRT already exists, read and
    return it without re-transcribing.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Force re-transcription even if the SRT exists (overwrites it).
  * **cache** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Pass-through to [`mixing.transcript.transcribe()`](_autosummary/mixing.transcript.html.md#mixing.transcript.transcribe)’s on-disk
    response cache.
  * **max_chars** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Max characters per SRT cue when generating.
  * **transcribe_kwargs** – Extra args forwarded to `transcribe` (e.g.
    `language_code`, `diarize`).
* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]
* **Returns:**
  The SRT text and the path it lives at.

### mixing.srt_time_to_seconds(timestamp)

Parse an `HH:MM:SS,mmm` (or `.mmm`) SRT timestamp to seconds.

```pycon
>>> srt_time_to_seconds('00:43:12,187')
2592.187
>>> srt_time_to_seconds('00:00:01.500')
1.5
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### mixing.text_to_speech(text, voice_id, `*`, api_key=None, model_id='eleven_multilingual_v2', output_format='mp3_44100_128', voice_settings=None, language_code=None, timeout=600.0, cache=True, refresh=False, return_cache_status=False)

Synthesize `text` to speech with ElevenLabs and return audio bytes.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text to speak.
  * **voice_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ElevenLabs voice id (see `list_voices()`).
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – TTS model id. Defaults to `eleven_multilingual_v2`.
  * **output_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ElevenLabs `output_format` query value, e.g.
    `mp3_44100_128` (default), `mp3_44100_192` (needs a paid
    tier), or `pcm_44100`.
  * **voice_settings** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Override the default voice settings (stability,
    similarity_boost, style, use_speaker_boost). Merged over
    `DFLT_VOICE_SETTINGS`.
  * **language_code** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional ISO-639-1 hint (e.g. `"fr"`). Only some
    models honor it; ignored by others.
  * **timeout** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Total request timeout in seconds.
  * **cache** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – `True` (default) → use `default_cache_dir()`. `False`
    → no cache. A path → use that directory. The cache key is a
    SHA-256 of the text plus every parameter that affects the audio.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` and `cache` is enabled, force a re-call and
    overwrite the cached entry.
  * **return_cache_status** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True`, return `(audio, was_cached)` instead
    of just `audio`. `was_cached` is `True` iff the bytes came from the
    on-disk cache (no ElevenLabs call = no spend), so a caller can attribute
    real cost. Default `False` keeps the `bytes` return.
* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes) | [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]
* **Returns:**
  Raw audio bytes in `output_format` (MP3 by default) — or, when
  `return_cache_status` is `True`, a `(audio, was_cached)` tuple.
* **Raises:**
  * [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – No API key supplied and `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) unset.
  * [**HTTPError**](https://docs.python.org/3/library/urllib.error.html#urllib.error.HTTPError) – Request failed (4xx/5xx).

### mixing.transcribe(audio, `*`, api_key=None, model_id='scribe_v1', timestamps_granularity='word', tag_audio_events=True, diarize=False, language_code=None, extra_fields=None, timeout=600.0, cache=False, refresh=False)

Transcribe `audio` with ElevenLabs Scribe.

* **Parameters:**
  * **audio** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)]) – Path to an audio/video file, or raw bytes.
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Scribe model id (currently `scribe_v1`).
  * **timestamps_granularity** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – `"word"` (default), `"character"`, or `"none"`.
  * **tag_audio_events** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to surface `(laughs)` / `(coughs)` etc.
  * **diarize** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Speaker diarization on/off.
  * **language_code** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional BCP-47 hint to skip language detection.
  * **extra_fields** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Additional multipart fields to send (forward compatible).
  * **timeout** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Total request timeout in seconds.
  * **cache** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – `False` (default) → no cache. `True` → use
    `default_cache_dir()`. A path → use that directory.
    The cache key is the SHA-256 of the audio bytes plus all
    request parameters that affect the response.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` and `cache` is enabled, force a re-call
    and overwrite the cached entry. Useful for invalidating
    stale entries when Scribe upgrades its model.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  The raw JSON response from ElevenLabs (a dict). When
  `timestamps_granularity="word"` (default), the response contains
  a `"words"` list where each entry has at minimum
  `{"text", "start", "end", "type", "confidence"}`. Non-word
  events (`type != "word"`) include `(laughs)` etc. when
  `tag_audio_events=True`.
* **Raises:**
  * [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – No API key supplied and `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) unset.
  * [**HTTPError**](https://docs.python.org/3/library/urllib.error.html#urllib.error.HTTPError) – Request failed (4xx/5xx).

### mixing.translate_srt(srt, target_language, `*`, source_language=None, translate_fn=None)

Translate the cue text of an SRT to `target_language`, keeping timings.

* **Parameters:**
  * **srt** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]]) – SRT text or a list of [`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue) objects.
  * **target_language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Human-readable target language (e.g. `"French"`).
  * **source_language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional source language hint.
  * **translate_fn** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]]) – A callable `(texts, target_language, source_language)
    -> list[str]` returning one translation per input text, in order.
    Defaults to `default_translate_fn()` (LLM-backed).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Translated SRT text with the original cue timings.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – The translator returned a different number of segments than
      it was given.

### Modules

| [`chapters`](_autosummary/mixing.chapters.html.md#module-mixing.chapters)       | Detect chapter markers from a transcript — platform-agnostic.                                                                                                   |
|----------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`dubbing`](_autosummary/mixing.dubbing.html.md#module-mixing.dubbing)         | Text-to-speech dubbing: re-voice or translate a video from its SRT.                                                                                             |
| [`edit`](_autosummary/mixing.edit.html.md#module-mixing.edit)               | Render a re-edit of a finished video from a sound edit list and its picture clips.                                                                              |
| [`egress`](_autosummary/mixing.egress.html.md#module-mixing.egress)           | Canonical *egress*: route a produced result to its destination.                                                                                                 |
| [`errors`](_autosummary/mixing.errors.html.md#module-mixing.errors)           | Typed errors `mixing` raises — the home for exceptions a caller may want to catch.                                                                              |
| [`probe`](_autosummary/mixing.probe.html.md#module-mixing.probe)             | One light media probe: `ffprobe` first, ffmpeg's banner as the fallback.                                                                                        |
| [`srt`](_autosummary/mixing.srt.html.md#module-mixing.srt)                 | Canonical SRT / timeline parsing and formatting (pure, dependency-free).                                                                                        |
| [`transcript`](_autosummary/mixing.transcript.html.md#module-mixing.transcript)   | Transcript-driven media editing.                                                                                                                                |
| [`util`](_autosummary/mixing.util.html.md#module-mixing.util)               | General utilities for mixing video, audio, etc.                                                                                                                 |
| [`demux`](_autosummary/mixing.demux.html.md#module-mixing.demux)             | A muxed file's sound as WAV: `audio_track()`.                                                                                                                   |
| [`ffmpeg`](_autosummary/mixing.ffmpeg.html.md#module-mixing.ffmpeg)           | Run one ffmpeg process with a watchdog: the runner `mixing.decode` and [`mixing.probe`](_autosummary/mixing.probe.html.md#module-mixing.probe) share. |
| [`filtergraph`](_autosummary/mixing.filtergraph.html.md#module-mixing.filtergraph) | Pure ffmpeg filter-string builders: no media dependency, no I/O.                                                                                                |


# _autosummary/mixing.chapters.html.md

# mixing.chapters

Detect chapter markers from a transcript — platform-agnostic.

A *chapter* is a `(start_seconds, title)` pair marking a topic shift. This
module turns a transcript (ElevenLabs Scribe response/words, SRT text, or a
list of cues) into a list of [`Chapter`](_autosummary/mixing.chapters.html.md#mixing.chapters.Chapter) objects, with titles produced by
a pluggable LLM segmenter. The result is intentionally **target-neutral** —
formatting chapters into YouTube description timestamps, podcast PSC, or ID3
chapter frames is the job of a publication layer (e.g. the `yb` package).

The detector enforces the constraints common to chapter-aware players:
first chapter at `0:00`, a minimum spacing between chapters, and a minimum
count below which chapters are not worth showing (an empty list is returned so
callers can cleanly skip them — e.g. for a very short clip).

### Module Attributes

| [`SegmentFn`](_autosummary/mixing.chapters.html.md#mixing.chapters.SegmentFn)                     | str}].                                                                                                                                       |
|--------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| [`SECONDS_PER_CHAPTER_HEURISTIC`](_autosummary/mixing.chapters.html.md#mixing.chapters.SECONDS_PER_CHAPTER_HEURISTIC) | Heuristic spacing used to pick a default chapter count when `target_count` is not given: roughly one chapter per this many seconds of media. |

### Functions

| [`default_segment_fn`](_autosummary/mixing.chapters.html.md#mixing.chapters.default_segment_fn)(segments, target_count, \*)   | LLM-backed segmenter using `aix.chat`.      |
|---------------------------------------------------------------------------------------------------|---------------------------------------------|
| [`detect_chapters`](_autosummary/mixing.chapters.html.md#mixing.chapters.detect_chapters)(transcript, \*[, duration, ...]) | Detect chapter markers from a `transcript`. |

### Classes

| [`Chapter`](_autosummary/mixing.chapters.html.md#mixing.chapters.Chapter)(start, title)   | A chapter marker: a start time (seconds) and a short title.   |
|--------------------------------------------------------------------------|---------------------------------------------------------------|

### *class* mixing.chapters.Chapter(start, title)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A chapter marker: a start time (seconds) and a short title.

### mixing.chapters.SECONDS_PER_CHAPTER_HEURISTIC *= 90.0*

Heuristic spacing used to pick a default chapter count when `target_count`
is not given: roughly one chapter per this many seconds of media. ~90s (1.5
minutes) is a common chapter cadence for talks/tutorials.

### mixing.chapters.SegmentFn

str}].
`segments` is a list of `{"start", "end", "text"}` sentence-ish units.

* **Type:**
  A segmenter maps (segments, target_count) -> [{“start”
* **Type:**
  [*float*](https://docs.python.org/3/builtins/functions.html#float), ”title”

alias of `Callable`[[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)], [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]

### mixing.chapters.default_segment_fn(segments, target_count, `*`, model=None)

LLM-backed segmenter using `aix.chat`.

Presents the timestamped sentences and asks for `target_count` chapter
boundaries as a JSON array of `{"start", "title"}`. Pass your own
`segment_fn` to [`detect_chapters()`](_autosummary/mixing.chapters.html.md#mixing.chapters.detect_chapters) to avoid the `aix` dependency.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### mixing.chapters.detect_chapters(transcript, `*`, duration=None, min_chapters=3, max_chapters=8, min_spacing=10.0, target_count=None, segment_fn=None, model=None)

Detect chapter markers from a `transcript`.

* **Parameters:**
  * **transcript** – One of — a Scribe response `dict` (with `"words"`), a
    Scribe `words` list, SRT text, or a list of cue dicts/objects
    exposing `start`/`end`/`text`.
  * **duration** ([`float`](https://docs.python.org/3/builtins/functions.html#float) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Media duration in seconds. Inferred from the transcript’s
    last timestamp when omitted; used to choose a sensible chapter
    count and to bound the final marker.
  * **min_chapters** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Minimum chapters worth showing. If fewer survive the
    constraints, an **empty list** is returned.
  * **max_chapters** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Upper bound on chapter count.
  * **min_spacing** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Minimum seconds between consecutive chapters (players such
    as YouTube require >= 10s).
  * **target_count** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Desired chapter count. When omitted, scales with
    `duration` (roughly one chapter per ~1.5 min, clamped to
    `[min_chapters, max_chapters]`).
  * **segment_fn** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)], [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]]) – Pluggable segmenter `(segments, target_count) -> [{start,
    title}]`. Defaults to [`default_segment_fn()`](_autosummary/mixing.chapters.html.md#mixing.chapters.default_segment_fn) (LLM-backed).
  * **model** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional LLM model override for the default segmenter.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Chapter`](_autosummary/mixing.chapters.html.md#mixing.chapters.Chapter)]
* **Returns:**
  A list of [`Chapter`](_autosummary/mixing.chapters.html.md#mixing.chapters.Chapter), first at `0:00`, spaced by at least
  `min_spacing` — or `[]` when the media can’t support
  `min_chapters` (e.g. it is too short).


# _autosummary/mixing.dubbing.html.md

# mixing.dubbing

Text-to-speech dubbing: re-voice or translate a video from its SRT.

The transcript side of [`mixing`](_autosummary/mixing.html.md#module-mixing) turns speech into SRT (ElevenLabs
Scribe); this subpackage closes the loop — turning SRT back into speech with
an ElevenLabs voice and muxing it over the video, optionally translating the
SRT first to produce a foreign-language dub.

Building blocks:

> - [`text_to_speech()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.text_to_speech) / [`synthesize_to_file()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.synthesize_to_file) — ElevenLabs TTS.
> - [`list_voices()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.list_voices) / [`find_voice()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.find_voice) — discover account voices.
> - [`parse_srt()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.parse_srt) / [`dump_srt()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.dump_srt) / [`translate_srt()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.translate_srt) — SRT I/O
>   and LLM-backed translation.
> - `dub_video_from_srt()` — the end-to-end pipeline.

The HTTP clients use stdlib only (no `requests` / `elevenlabs` SDK), so
this adds no required deps. Needs ffmpeg on PATH and an ElevenLabs API key
(env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) or explicit `api_key=`). Translation needs
either the `aix` package (`pip install 'mixing[llm]'`) or a custom
`translate_fn`.

**Lazy by design.** Like the top-level [`mixing`](_autosummary/mixing.html.md#module-mixing) facade, this subpackage
uses PEP 562 `__getattr__` so that the TTS / SRT building blocks
([`text_to_speech()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.text_to_speech), [`list_voices()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.list_voices), [`parse_srt()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.parse_srt),
[`Cue`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.Cue), …) import with **no** `moviepy` dependency. Only
`dub_video_from_srt()` — the end-to-end pipeline that muxes audio over a
video — pulls `moviepy`, and only when it is first accessed.

Quick start:

```pycon
>>> from mixing.dubbing import dub_video_from_srt, translate_srt
>>> dub_video_from_srt("promo.mp4", "promo.srt", voice_id="...", output="promo.en.mp4")
>>> fr_srt = translate_srt(open("promo.srt").read(), "French")
```

### Functions

| [`output_format_encode_args`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.output_format_encode_args)([output_format])         | ffmpeg output arguments that encode audio as ElevenLabs' `{codec}_{rate}[_{kbps}]` `output_format` (codec, rate, bitrate, muxer); e.g. `encode_args=` for `mixing.splice.replace_span_file()`.   |
|-----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`default_cache_dir`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.default_cache_dir)()                                | Default on-disk cache for synthesized audio.                                                                                                                                                     |
| [`text_to_speech`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.text_to_speech)(text, voice_id, \*[, api_key, ...]) | Synthesize `text` to speech with ElevenLabs and return audio bytes.                                                                                                                              |
| [`synthesize_to_file`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.synthesize_to_file)(text, voice_id, path, ...)      | Synthesize `text` and write the audio to `path`.                                                                                                                                                 |
| [`list_voices`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.list_voices)(\*[, api_key, timeout])                | List the voices available on the account.                                                                                                                                                        |
| [`find_voice`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.find_voice)(query, \*[, api_key, voices])           | Return the first voice whose name or labels contain `query` (case-insensitive).                                                                                                                  |
| [`search_shared_voices`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.search_shared_voices)(\*[, language, ...])          | Search ElevenLabs' public *shared voice library* (not just the account).                                                                                                                         |
| [`add_shared_voice`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.add_shared_voice)(public_owner_id, voice_id, ...)   | Add a shared-library voice to the account so it can be synthesized.                                                                                                                              |
| [`parse_srt`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.parse_srt)(srt_text)                                | Parse SRT text into a list of [`Cue`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.Cue) objects.                                                                                                      |
| [`dump_srt`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.dump_srt)(cues)                                     | Serialize cues back to SRT text, renumbering from 1.                                                                                                                                             |
| [`srt_time_to_seconds`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.srt_time_to_seconds)(timestamp)                     | Parse an `HH:MM:SS,mmm` (or `.mmm`) SRT timestamp to seconds.                                                                                                                                    |
| [`translate_srt`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.translate_srt)(srt, target_language, \*[, ...])     | Translate the cue text of an SRT to `target_language`, keeping timings.                                                                                                                          |
| [`default_translate_fn`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.default_translate_fn)(texts, target_language)       | LLM-backed translator (segment-count preserving) using `aix.chat`.                                                                                                                               |

### Classes

| [`Cue`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.Cue)(index, start, end, text)   | One SRT subtitle cue.   |
|---------------------------------------------------------------------------------|-------------------------|

### *class* mixing.dubbing.Cue(index, start, end, text)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One SRT subtitle cue.

#### index

1-based cue number.

* **Type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### start

Start time in seconds.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### end

End time in seconds.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### text

Cue text (may contain embedded newlines).

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### *property* duration *: [float](https://docs.python.org/3/builtins/functions.html#float)*

Cue duration in seconds (never negative).

### mixing.dubbing.add_shared_voice(public_owner_id, voice_id, name, `*`, api_key=None, timeout=60.0)

Add a shared-library voice to the account so it can be synthesized.

Idempotent-ish: if a voice of exactly this name is already on the account,
returns its existing id instead of erroring on a duplicate add.

* **Parameters:**
  * **public_owner_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – `public_owner_id` from [`search_shared_voices()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.search_shared_voices).
  * **voice_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The shared voice’s `voice_id`.
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Name to give the added voice on the account.
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  The account-local `voice_id` to pass to [`text_to_speech()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.text_to_speech).

### mixing.dubbing.default_cache_dir()

Default on-disk cache for synthesized audio.

Honors `$MIXING_TTS_CACHE_DIR`, then `$XDG_CACHE_HOME`, then
`~/.cache/`. Final segment is always `mixing/tts`.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### mixing.dubbing.default_translate_fn(texts, target_language, source_language=None, `*`, model=None)

LLM-backed translator (segment-count preserving) using `aix.chat`.

Translates all segments in a single call, returning a JSON array so the
one-to-one mapping with the input cues is preserved. Falls back to a clear
error if `aix` is not importable — pass your own `translate_fn` then.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### mixing.dubbing.dump_srt(cues)

Serialize cues back to SRT text, renumbering from 1.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.dubbing.find_voice(query, `*`, api_key=None, voices=None)

Return the first voice whose name or labels contain `query` (case-insensitive).

Convenience for picking a voice by a human name (e.g. `"Brian"`) or a
label keyword (e.g. `"french"`) without memorizing voice ids.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### mixing.dubbing.list_voices(`*`, api_key=None, timeout=60.0)

List the voices available on the account.

* **Parameters:**
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
  * **timeout** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Request timeout in seconds.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]
* **Returns:**
  A list of voice dicts. Each has at least `voice_id`, `name`,
  `category`, and a `labels` dict (`accent`, `description`,
  `age`, `gender`, `use_case`) describing the voice.
* **Raises:**
  [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – No API key supplied and `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) unset.

### mixing.dubbing.output_format_encode_args(output_format='mp3_44100_128')

ffmpeg output arguments that encode audio as ElevenLabs’
`{codec}_{rate}[_{kbps}]` `output_format` (codec, rate, bitrate, muxer);
e.g. `encode_args=` for `mixing.splice.replace_span_file()`.

```pycon
>>> output_format_encode_args("mp3_44100_128")
['-c:a', 'libmp3lame', '-ar', '44100', '-b:a', '128k', '-f', 'mp3']
>>> output_format_encode_args("pcm_16000")
['-c:a', 'pcm_s16le', '-ar', '16000', '-f', 's16le']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### mixing.dubbing.parse_srt(srt_text)

Parse SRT text into a list of [`Cue`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.Cue) objects.

Tolerant of blank-line spacing variations and of either `,` or `.` as
the millisecond separator. Cues without a valid time line are skipped.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]

### mixing.dubbing.search_shared_voices(`*`, language=None, use_cases=None, gender=None, category=None, sort=None, page_size=40, api_key=None, timeout=60.0, \*\*extra_params)

Search ElevenLabs’ public *shared voice library* (not just the account).

Useful for finding a native voice in a target language (e.g. a French
advertising voice) that is not yet on the account. Add the chosen voice
with [`add_shared_voice()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.add_shared_voice), then synthesize with the returned id.

* **Parameters:**
  * **language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – ISO-639-1 language filter, e.g. `"fr"`.
  * **use_cases** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – e.g. `"advertisement"`, `"narrative_story"`.
  * **gender** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `"male"` / `"female"` / `"neutral"`.
  * **category** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – e.g. `"professional"`, `"high_quality"`.
  * **sort** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – e.g. `"trending"`.
  * **page_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Max results.
  * **extra_params** – Any other query params the endpoint accepts.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]
* **Returns:**
  A list of shared-voice dicts. Each has `voice_id` and
  `public_owner_id` (both needed by [`add_shared_voice()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.add_shared_voice)), plus
  `name`, `language`, `accent`, `gender`, `use_case`,
  `description`.

### mixing.dubbing.srt_time_to_seconds(timestamp)

Parse an `HH:MM:SS,mmm` (or `.mmm`) SRT timestamp to seconds.

```pycon
>>> srt_time_to_seconds('00:43:12,187')
2592.187
>>> srt_time_to_seconds('00:00:01.500')
1.5
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### mixing.dubbing.synthesize_to_file(text, voice_id, path, \*\*kwargs)

Synthesize `text` and write the audio to `path`.

Thin convenience wrapper over [`text_to_speech()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.text_to_speech). Extra keyword
arguments are forwarded unchanged.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)
* **Returns:**
  The path written.

### mixing.dubbing.text_to_speech(text, voice_id, `*`, api_key=None, model_id='eleven_multilingual_v2', output_format='mp3_44100_128', voice_settings=None, language_code=None, timeout=600.0, cache=True, refresh=False, return_cache_status=False)

Synthesize `text` to speech with ElevenLabs and return audio bytes.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text to speak.
  * **voice_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ElevenLabs voice id (see [`list_voices()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.list_voices)).
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – TTS model id. Defaults to `eleven_multilingual_v2`.
  * **output_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ElevenLabs `output_format` query value, e.g.
    `mp3_44100_128` (default), `mp3_44100_192` (needs a paid
    tier), or `pcm_44100`.
  * **voice_settings** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Override the default voice settings (stability,
    similarity_boost, style, use_speaker_boost). Merged over
    `DFLT_VOICE_SETTINGS`.
  * **language_code** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional ISO-639-1 hint (e.g. `"fr"`). Only some
    models honor it; ignored by others.
  * **timeout** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Total request timeout in seconds.
  * **cache** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – `True` (default) → use [`default_cache_dir()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.default_cache_dir). `False`
    → no cache. A path → use that directory. The cache key is a
    SHA-256 of the text plus every parameter that affects the audio.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` and `cache` is enabled, force a re-call and
    overwrite the cached entry.
  * **return_cache_status** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True`, return `(audio, was_cached)` instead
    of just `audio`. `was_cached` is `True` iff the bytes came from the
    on-disk cache (no ElevenLabs call = no spend), so a caller can attribute
    real cost. Default `False` keeps the `bytes` return.
* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes) | [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]
* **Returns:**
  Raw audio bytes in `output_format` (MP3 by default) — or, when
  `return_cache_status` is `True`, a `(audio, was_cached)` tuple.
* **Raises:**
  * [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – No API key supplied and `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) unset.
  * [**HTTPError**](https://docs.python.org/3/library/urllib.error.html#urllib.error.HTTPError) – Request failed (4xx/5xx).

### mixing.dubbing.translate_srt(srt, target_language, `*`, source_language=None, translate_fn=None)

Translate the cue text of an SRT to `target_language`, keeping timings.

* **Parameters:**
  * **srt** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]]) – SRT text or a list of [`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue) objects.
  * **target_language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Human-readable target language (e.g. `"French"`).
  * **source_language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional source language hint.
  * **translate_fn** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]]) – A callable `(texts, target_language, source_language)
    -> list[str]` returning one translation per input text, in order.
    Defaults to [`default_translate_fn()`](_autosummary/mixing.dubbing.html.md#mixing.dubbing.default_translate_fn) (LLM-backed).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Translated SRT text with the original cue timings.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – The translator returned a different number of segments than
      it was given.

### Modules

| [`srt`](_autosummary/mixing.dubbing.srt.html.md#module-mixing.dubbing.srt)   | SRT translation for dubbing — built on the canonical [`mixing.srt`](_autosummary/mixing.srt.html.md#module-mixing.srt).   |
|----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| [`tts`](_autosummary/mixing.dubbing.tts.html.md#module-mixing.dubbing.tts)   | ElevenLabs text-to-speech (TTS) HTTP client.                                                                                          |


# _autosummary/mixing.dubbing.srt.html.md

# mixing.dubbing.srt

SRT translation for dubbing — built on the canonical [`mixing.srt`](_autosummary/mixing.srt.html.md#module-mixing.srt).

SRT parsing/serialization and the [`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue) model live in
[`mixing.srt`](_autosummary/mixing.srt.html.md#module-mixing.srt); this module re-exports them and adds the dubbing-specific
piece: translating cue *text* into another language while preserving timings.

Translation is pluggable: pass any `translate_fn` that maps a list of strings
to a list of the same length. The default uses an LLM via the `aix` package
(provider-agnostic) when it is importable.

### Module Attributes

| [`TranslateFn`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.TranslateFn)   | A translator maps (texts, target_language, source_language) -> texts.   |
|----------------------------------------------------------------|-------------------------------------------------------------------------|

### Functions

| [`parse_srt`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.parse_srt)(srt_text)                            | Parse SRT text into a list of [`Cue`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.Cue) objects.   |
|-------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| [`dump_srt`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.dump_srt)(cues)                                 | Serialize cues back to SRT text, renumbering from 1.                                          |
| [`srt_time_to_seconds`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.srt_time_to_seconds)(timestamp)                 | Parse an `HH:MM:SS,mmm` (or `.mmm`) SRT timestamp to seconds.                                 |
| [`translate_srt`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.translate_srt)(srt, target_language, \*[, ...]) | Translate the cue text of an SRT to `target_language`, keeping timings.                       |
| [`default_translate_fn`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.default_translate_fn)(texts, target_language)   | LLM-backed translator (segment-count preserving) using `aix.chat`.                            |

### Classes

| [`Cue`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.Cue)(index, start, end, text)   | One SRT subtitle cue.   |
|---------------------------------------------------------------------------------|-------------------------|

### *class* mixing.dubbing.srt.Cue(index, start, end, text)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One SRT subtitle cue.

#### index

1-based cue number.

* **Type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### start

Start time in seconds.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### end

End time in seconds.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### text

Cue text (may contain embedded newlines).

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### *property* duration *: [float](https://docs.python.org/3/builtins/functions.html#float)*

Cue duration in seconds (never negative).

### mixing.dubbing.srt.TranslateFn

A translator maps (texts, target_language, source_language) -> texts.

alias of `Callable`[[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `str | None`], `list[str]`]

### mixing.dubbing.srt.default_translate_fn(texts, target_language, source_language=None, `*`, model=None)

LLM-backed translator (segment-count preserving) using `aix.chat`.

Translates all segments in a single call, returning a JSON array so the
one-to-one mapping with the input cues is preserved. Falls back to a clear
error if `aix` is not importable — pass your own `translate_fn` then.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### mixing.dubbing.srt.dump_srt(cues)

Serialize cues back to SRT text, renumbering from 1.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.dubbing.srt.parse_srt(srt_text)

Parse SRT text into a list of [`Cue`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.Cue) objects.

Tolerant of blank-line spacing variations and of either `,` or `.` as
the millisecond separator. Cues without a valid time line are skipped.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]

### mixing.dubbing.srt.srt_time_to_seconds(timestamp)

Parse an `HH:MM:SS,mmm` (or `.mmm`) SRT timestamp to seconds.

```pycon
>>> srt_time_to_seconds('00:43:12,187')
2592.187
>>> srt_time_to_seconds('00:00:01.500')
1.5
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### mixing.dubbing.srt.translate_srt(srt, target_language, `*`, source_language=None, translate_fn=None)

Translate the cue text of an SRT to `target_language`, keeping timings.

* **Parameters:**
  * **srt** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]]) – SRT text or a list of [`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue) objects.
  * **target_language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Human-readable target language (e.g. `"French"`).
  * **source_language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional source language hint.
  * **translate_fn** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]]) – A callable `(texts, target_language, source_language)
    -> list[str]` returning one translation per input text, in order.
    Defaults to [`default_translate_fn()`](_autosummary/mixing.dubbing.srt.html.md#mixing.dubbing.srt.default_translate_fn) (LLM-backed).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Translated SRT text with the original cue timings.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – The translator returned a different number of segments than
      it was given.


# _autosummary/mixing.dubbing.tts.html.md

# mixing.dubbing.tts

ElevenLabs text-to-speech (TTS) HTTP client.

Stdlib-only — no `requests` or `elevenlabs` SDK dependency, mirroring
[`mixing.transcript.scribe`](_autosummary/mixing.transcript.scribe.html.md#module-mixing.transcript.scribe). Synthesizes speech from text and lists the
voices available on the account.

The default model is `eleven_multilingual_v2` — ElevenLabs’ high-quality,
multilingual model (handles English, French, and ~30 other languages with the
same voice), which is the right default for dubbing into multiple languages.

An optional on-disk cache (enabled by default here, since the same line is
often re-synthesized across runs) skips the network call when the same text +
voice + model + settings have been synthesized before.

Quick start:

```pycon
>>> from mixing.dubbing import list_voices, synthesize_to_file
>>> voices = list_voices()
>>> synthesize_to_file("Hello world", voices[0]["voice_id"], "hello.mp3")
```

### Module Attributes

| [`DFLT_MODEL_ID`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.DFLT_MODEL_ID)        | High-quality, multilingual default model (one voice speaks many languages).                                                                           |
|-----------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`DFLT_OUTPUT_FORMAT`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.DFLT_OUTPUT_FORMAT)   | Highest standard MP3 quality that does not require a paid tier.                                                                                       |
| [`OUTPUT_FORMAT_CODECS`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.OUTPUT_FORMAT_CODECS) | what re-encodes audio into the same format (a line spliced into a take, say).                                                                         |
| [`DFLT_VOICE_SETTINGS`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.DFLT_VOICE_SETTINGS)  | Voice settings for dubbing fidelity — see [`DFLT_MODEL_ID`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.DFLT_MODEL_ID) on why this is not tuned for expressiveness. |

### Functions

| [`add_shared_voice`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.add_shared_voice)(public_owner_id, voice_id, ...)   | Add a shared-library voice to the account so it can be synthesized.                                                                                                                            |
|-----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`default_cache_dir`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.default_cache_dir)()                                | Default on-disk cache for synthesized audio.                                                                                                                                                   |
| [`find_voice`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.find_voice)(query, \*[, api_key, voices])           | Return the first voice whose name or labels contain `query` (case-insensitive).                                                                                                                |
| [`list_voices`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.list_voices)(\*[, api_key, timeout])                | List the voices available on the account.                                                                                                                                                      |
| [`output_format_encode_args`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.output_format_encode_args)([output_format])         | ffmpeg output arguments that encode audio as ElevenLabs' `{codec}_{rate}[_{kbps}]` `output_format` (codec, rate, bitrate, muxer); e.g. `encode_args=` for `mixing.splice.replace_span_file()`. |
| [`search_shared_voices`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.search_shared_voices)(\*[, language, ...])          | Search ElevenLabs' public *shared voice library* (not just the account).                                                                                                                       |
| [`synthesize_to_file`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.synthesize_to_file)(text, voice_id, path, ...)      | Synthesize `text` and write the audio to `path`.                                                                                                                                               |
| [`text_to_speech`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.text_to_speech)(text, voice_id, \*[, api_key, ...]) | Synthesize `text` to speech with ElevenLabs and return audio bytes.                                                                                                                            |

### mixing.dubbing.tts.DFLT_MODEL_ID *= 'eleven_multilingual_v2'*

High-quality, multilingual default model (one voice speaks many languages).

**This is a DUBBING default, and deliberately not an expressive one.** A dub
has to track a performance that already exists: the timing is fixed by the
source, the delivery belongs to the original actor, and per-take variance is
a defect rather than life. `eleven_multilingual_v2` is steady and speaks
many languages in one voice, which is what that job wants.

**If you are writing NARRATION or COMMENTARY, this is the wrong tool.** Use
`braidio`, which owns expressive delivery and defaults to `eleven_v3`
so inline `[audio tags]` fire — the single biggest lever on whether a read
sounds alive (measured: plain text 70.8 Hz of pitch range, densely tagged
124.4 Hz). v2 cannot render those tags at all, so a narration built on this
default is capped at the flat end before a word is written.

### mixing.dubbing.tts.DFLT_OUTPUT_FORMAT *= 'mp3_44100_128'*

Highest standard MP3 quality that does not require a paid tier.

### mixing.dubbing.tts.DFLT_VOICE_SETTINGS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)]* *= {'similarity_boost': 0.8, 'stability': 0.5, 'style': 0.0, 'use_speaker_boost': True}*

Voice settings for dubbing fidelity — see [`DFLT_MODEL_ID`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.DFLT_MODEL_ID) on why this
is not tuned for expressiveness. `stability` ~0.5 keeps the read steady;
`similarity_boost` ~0.8 keeps timbre faithful to the chosen voice.

### mixing.dubbing.tts.OUTPUT_FORMAT_CODECS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [str](https://docs.python.org/3/builtins/stdtypes.html#str)]]* *= {'alaw': ('pcm_alaw', 'alaw'), 'mp3': ('libmp3lame', 'mp3'), 'opus': ('libopus', 'ogg'), 'pcm': ('pcm_s16le', 's16le'), 'ulaw': ('pcm_mulaw', 'mulaw'), 'wav': ('pcm_s16le', 'wav')}*

what
re-encodes audio into the same format (a line spliced into a take, say).

* **Type:**
  ElevenLabs `output_format` codec family -> `(ffmpeg encoder, muxer)`

### mixing.dubbing.tts.add_shared_voice(public_owner_id, voice_id, name, `*`, api_key=None, timeout=60.0)

Add a shared-library voice to the account so it can be synthesized.

Idempotent-ish: if a voice of exactly this name is already on the account,
returns its existing id instead of erroring on a duplicate add.

* **Parameters:**
  * **public_owner_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – `public_owner_id` from [`search_shared_voices()`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.search_shared_voices).
  * **voice_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The shared voice’s `voice_id`.
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Name to give the added voice on the account.
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  The account-local `voice_id` to pass to [`text_to_speech()`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.text_to_speech).

### mixing.dubbing.tts.default_cache_dir()

Default on-disk cache for synthesized audio.

Honors `$MIXING_TTS_CACHE_DIR`, then `$XDG_CACHE_HOME`, then
`~/.cache/`. Final segment is always `mixing/tts`.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### mixing.dubbing.tts.find_voice(query, `*`, api_key=None, voices=None)

Return the first voice whose name or labels contain `query` (case-insensitive).

Convenience for picking a voice by a human name (e.g. `"Brian"`) or a
label keyword (e.g. `"french"`) without memorizing voice ids.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### mixing.dubbing.tts.list_voices(`*`, api_key=None, timeout=60.0)

List the voices available on the account.

* **Parameters:**
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
  * **timeout** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Request timeout in seconds.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]
* **Returns:**
  A list of voice dicts. Each has at least `voice_id`, `name`,
  `category`, and a `labels` dict (`accent`, `description`,
  `age`, `gender`, `use_case`) describing the voice.
* **Raises:**
  [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – No API key supplied and `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) unset.

### mixing.dubbing.tts.output_format_encode_args(output_format='mp3_44100_128')

ffmpeg output arguments that encode audio as ElevenLabs’
`{codec}_{rate}[_{kbps}]` `output_format` (codec, rate, bitrate, muxer);
e.g. `encode_args=` for `mixing.splice.replace_span_file()`.

```pycon
>>> output_format_encode_args("mp3_44100_128")
['-c:a', 'libmp3lame', '-ar', '44100', '-b:a', '128k', '-f', 'mp3']
>>> output_format_encode_args("pcm_16000")
['-c:a', 'pcm_s16le', '-ar', '16000', '-f', 's16le']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### mixing.dubbing.tts.search_shared_voices(`*`, language=None, use_cases=None, gender=None, category=None, sort=None, page_size=40, api_key=None, timeout=60.0, \*\*extra_params)

Search ElevenLabs’ public *shared voice library* (not just the account).

Useful for finding a native voice in a target language (e.g. a French
advertising voice) that is not yet on the account. Add the chosen voice
with [`add_shared_voice()`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.add_shared_voice), then synthesize with the returned id.

* **Parameters:**
  * **language** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – ISO-639-1 language filter, e.g. `"fr"`.
  * **use_cases** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – e.g. `"advertisement"`, `"narrative_story"`.
  * **gender** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – `"male"` / `"female"` / `"neutral"`.
  * **category** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – e.g. `"professional"`, `"high_quality"`.
  * **sort** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – e.g. `"trending"`.
  * **page_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Max results.
  * **extra_params** – Any other query params the endpoint accepts.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]
* **Returns:**
  A list of shared-voice dicts. Each has `voice_id` and
  `public_owner_id` (both needed by [`add_shared_voice()`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.add_shared_voice)), plus
  `name`, `language`, `accent`, `gender`, `use_case`,
  `description`.

### mixing.dubbing.tts.synthesize_to_file(text, voice_id, path, \*\*kwargs)

Synthesize `text` and write the audio to `path`.

Thin convenience wrapper over [`text_to_speech()`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.text_to_speech). Extra keyword
arguments are forwarded unchanged.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)
* **Returns:**
  The path written.

### mixing.dubbing.tts.text_to_speech(text, voice_id, `*`, api_key=None, model_id='eleven_multilingual_v2', output_format='mp3_44100_128', voice_settings=None, language_code=None, timeout=600.0, cache=True, refresh=False, return_cache_status=False)

Synthesize `text` to speech with ElevenLabs and return audio bytes.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text to speak.
  * **voice_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ElevenLabs voice id (see [`list_voices()`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.list_voices)).
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – TTS model id. Defaults to `eleven_multilingual_v2`.
  * **output_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ElevenLabs `output_format` query value, e.g.
    `mp3_44100_128` (default), `mp3_44100_192` (needs a paid
    tier), or `pcm_44100`.
  * **voice_settings** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Override the default voice settings (stability,
    similarity_boost, style, use_speaker_boost). Merged over
    [`DFLT_VOICE_SETTINGS`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.DFLT_VOICE_SETTINGS).
  * **language_code** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional ISO-639-1 hint (e.g. `"fr"`). Only some
    models honor it; ignored by others.
  * **timeout** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Total request timeout in seconds.
  * **cache** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – `True` (default) → use [`default_cache_dir()`](_autosummary/mixing.dubbing.tts.html.md#mixing.dubbing.tts.default_cache_dir). `False`
    → no cache. A path → use that directory. The cache key is a
    SHA-256 of the text plus every parameter that affects the audio.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` and `cache` is enabled, force a re-call and
    overwrite the cached entry.
  * **return_cache_status** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True`, return `(audio, was_cached)` instead
    of just `audio`. `was_cached` is `True` iff the bytes came from the
    on-disk cache (no ElevenLabs call = no spend), so a caller can attribute
    real cost. Default `False` keeps the `bytes` return.
* **Return type:**
  [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes) | [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]
* **Returns:**
  Raw audio bytes in `output_format` (MP3 by default) — or, when
  `return_cache_status` is `True`, a `(audio, was_cached)` tuple.
* **Raises:**
  * [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – No API key supplied and `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) unset.
  * [**HTTPError**](https://docs.python.org/3/library/urllib.error.html#urllib.error.HTTPError) – Request failed (4xx/5xx).


# _autosummary/mixing.edit.html.md

# mixing.edit

Render a re-edit of a finished video from a sound edit list and its picture clips.

Re-editing a finished talking-head video with an editor’s eye means two edit
lists of the same length: the **sound** (which source spans play, and where a
silence is inserted) and the **picture** over it (the source, punched in or
not, or a held still with a slow move, dissolving or cutting between clips).
[`render()`](_autosummary/mixing.edit.html.md#mixing.edit.render) takes both and renders the film, frame-exact:

```pycon
>>> from mixing.edit import Span, Gap, Cam, Still, render
>>> render(
...     [Span(0.0, 4.2, "a"), Span(5.0, 9.0, "b"), Gap(1.5, "card"), Span(9.0, 12.0, "a")],
...     {"a": Cam(), "b": Cam(zoom=1.3, cx=0.4), "card": Still("card.png", dissolve_in=0.5)},
...     source="talk.mp4",
... )
```

**Sound.** Each segment is a [`Span`](_autosummary/mixing.edit.html.md#mixing.edit.Span) of source seconds or a [`Gap`](_autosummary/mixing.edit.html.md#mixing.edit.Gap)
of silence. Spans snap to source frames. Consecutive spans that are contiguous
in the source play as one unbroken run; every other join gets a short fade
([`JOIN_FADE_S`](_autosummary/mixing.edit.html.md#mixing.edit.JOIN_FADE_S)) so it does not click.

**Picture.** Each segment names a clip id. Consecutive segments with the same
id form **one** picture clip, so a [`Still`](_autosummary/mixing.edit.html.md#mixing.edit.Still) keeps its move across a sound
cut (that is how a pause is removed invisibly) and a [`Cam`](_autosummary/mixing.edit.html.md#mixing.edit.Cam) punch-in
hides a jump cut. Under a [`Cam`](_autosummary/mixing.edit.html.md#mixing.edit.Cam) clip:

- a span shows its own source frames;
- a [`Gap`](_autosummary/mixing.edit.html.md#mixing.edit.Gap) **holds the frame next to it**: the last frame of the
  previous span of the same clip, or, when the gap opens the clip, the first
  frame of the next span. (A Cam clip made only of gaps has nothing to show
  and is refused.)

**Frame-exact by construction.** The timeline runs at the source rate as a
[`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction) (`30000/1001` stays exact; `fps=` overrides).
Output frame boundaries are cumulative integer frame counts and each sound
boundary is `round(frame * sample_rate / fps)` of the **same** frame boundary
(one rounding per boundary, never accumulated), so sound and picture never
drift and end on the same instant. [`timeline()`](_autosummary/mixing.edit.html.md#mixing.edit.timeline) is that arithmetic, pure
and testable without ffmpeg; [`render()`](_autosummary/mixing.edit.html.md#mixing.edit.render) executes it.

**Dissolves.** `dissolve_in=D` on a clip renders it `D/2` early and the
outgoing clip `D/2` late (a Cam clip shows the source frames beyond its
span, a Still runs its move longer), joined with ffmpeg `xfade`, so the total
length is unchanged.

**Picture and sound fades.** `closing_fade=` fades the last frames to black
and the sound to silence over the same frames (the last frame is black and
silent).

**Overlays.** Each [`Overlay`](_autosummary/mixing.edit.html.md#mixing.edit.Overlay) is an image with alpha shown over a time
range (optionally fading), composited in the final pass, which also applies an
optional closing fade and muxes the sound. An overlay starting at or after the
film’s end is refused; one running past it is clipped to it, its fades
shortened to fit. A `tituli` label is one way to
make the image (`tituli.render(lower_third(...), frame)` returns a PIL image,
which an [`Overlay`](_autosummary/mixing.edit.html.md#mixing.edit.Overlay) accepts); nothing here depends on `tituli`.

**Stills** go through a strategy slot, `still_renderer`, defaulting to
[`burns_still_renderer()`](_autosummary/mixing.edit.html.md#mixing.edit.burns_still_renderer): the move is resolved by `burns.resolve_move`
(named moves such as `"push_in"`, or an explicit path), a still of another
aspect is pillar- or letterboxed rather than silently cropped, and windows
stay inside the still’s content box. `burns` comes from the `media` extra
and is imported only when a still is rendered.

**Bounded memory.** The picture is rendered as parts: one small ffmpeg run per
source piece (seek, resample, trim, punch-in) or still slice, one two-input
run per dissolve, each written as a lossless intermediate in a temporary
directory, then read back to back by the concat demuxer in the final pass. No
run opens more than two decoders, however many segments the edit has. The
sound is assembled in memory from one PCM decode of the source (32-bit float:
about 115 MB for five minutes of 48 kHz stereo).

**What is assumed of the source.**

- It has a video and a sound stream (the first of each is used) and an even
  width and height (the delivery is `yuv420p`); others are refused.
- Source seconds count from the first video frame. A sound stream that starts
  later or earlier (its `start_time`) is shifted back into sync.
- Frame-exact identity assumes a constant frame rate. A variable-rate source
  (`r_frame_rate` and `avg_frame_rate` disagree) is resampled by time to
  its nominal rate, each frame the nearest source frame, with a warning;
  `fps=` resamples the same way.
- A display rotation is applied by ffmpeg on decode; the size used is the
  displayed one.
- The source’s length is its counted video packets (`ffprobe`) or, without
  `ffprobe` or for a variable-rate source, its duration; a span past it is
  refused. Without `ffprobe` the rate is read from ffmpeg’s banner (snapped
  by [`as_rate()`](_autosummary/mixing.edit.html.md#mixing.edit.as_rate)) and both streams are taken to start together. The
  source is read by [`mixing.probe`](_autosummary/mixing.probe.html.md#module-mixing.probe) (shared with
  `mixing.video.cutaways`).
- The PCM sound is handled as little-endian float (every platform ffmpeg
  ships for in practice).

Everything runs through `ffmpeg` subprocesses ([`mixing.util.ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe));
importing this module pulls no media library.

### Module Attributes

| [`JOIN_FADE_S`](_autosummary/mixing.edit.html.md#mixing.edit.JOIN_FADE_S)         | long enough to remove the click of a waveform cut, short enough to be inaudible.   |
|----------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`DEFAULT_ENCODE_ARGS`](_autosummary/mixing.edit.html.md#mixing.edit.DEFAULT_ENCODE_ARGS) | Encode of the delivered film.                                                      |

### Functions

| [`as_rate`](_autosummary/mixing.edit.html.md#mixing.edit.as_rate)(value)                                    | A frame rate as an exact [`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction).   |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| [`punch_in_box`](_autosummary/mixing.edit.html.md#mixing.edit.punch_in_box)(width, height, \*, zoom[, cx, cy])   | The `(x, y, w, h)` pixel crop of a punch-in, kept inside the frame.                                           |
| [`timeline`](_autosummary/mixing.edit.html.md#mixing.edit.timeline)(segments, clips, \*, fps, sample_rate)   | The frame-exact plan of an edit: frame and sample boundaries, sound and picture pieces.                       |
| [`probe_source`](_autosummary/mixing.edit.html.md#mixing.edit.probe_source)(path)                                | Displayed size, exact frame rate, frame count, sound format and stream offsets of `path`.                     |
| [`burns_still_renderer`](_autosummary/mixing.edit.html.md#mixing.edit.burns_still_renderer)(still, \*, frames, fps, ...) | Render `still` as exactly `frames` frames of `size` with `burns`.                                             |
| [`render`](_autosummary/mixing.edit.html.md#mixing.edit.render)(segments, clips, \*, source[, ...])        | Render the edit `segments` / `clips` of `source`, frame-exact.                                                |

### Classes

| [`Span`](_autosummary/mixing.edit.html.md#mixing.edit.Span)(src_in, src_out, clip)                       | Sound from source second `src_in` to `src_out`, under picture clip `clip`.                                          |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| [`Gap`](_autosummary/mixing.edit.html.md#mixing.edit.Gap)(duration, clip)                               | `duration` seconds of silence, under picture clip `clip`.                                                           |
| [`Cam`](_autosummary/mixing.edit.html.md#mixing.edit.Cam)([zoom, cx, cy, dissolve_in])                  | The source picture, punched in by `zoom` centred at `(cx, cy)`.                                                     |
| [`Still`](_autosummary/mixing.edit.html.md#mixing.edit.Still)(image[, path, zoom, fit, content_box, ...]) | A held still image with a slow move.                                                                                |
| [`Overlay`](_autosummary/mixing.edit.html.md#mixing.edit.Overlay)(image, start, end[, x, y, fade])          | An image with alpha shown over output seconds `[start, end)`.                                                       |
| [`SourceInfo`](_autosummary/mixing.edit.html.md#mixing.edit.SourceInfo)(width, height, fps[, frames, ...])     | What a render needs to know about its source (see [`probe_source()`](_autosummary/mixing.edit.html.md#mixing.edit.probe_source)). |
| [`Timeline`](_autosummary/mixing.edit.html.md#mixing.edit.Timeline)(fps, sample_rate, frame_bounds, ...)     | Frame and sample boundaries of an edit (see [`timeline()`](_autosummary/mixing.edit.html.md#mixing.edit.timeline)).           |

### *class* mixing.edit.Cam(zoom=1.0, cx=0.5, cy=0.5, dissolve_in=0.0)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The source picture, punched in by `zoom` centred at `(cx, cy)`.

`cx`, `cy` are fractions of the frame; the window is cropped (kept
inside the frame) then scaled back to the source size. `dissolve_in` (s)
dissolves into this clip from the previous one.

### mixing.edit.DEFAULT_ENCODE_ARGS *= ('-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart')*

Encode of the delivered film.

### *class* mixing.edit.Gap(duration, clip)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

`duration` seconds of silence, under picture clip `clip`.

### mixing.edit.JOIN_FADE_S *= 0.006*

long
enough to remove the click of a waveform cut, short enough to be inaudible.

* **Type:**
  Fade (s) at every sound join that is not a continuous source run

### *class* mixing.edit.Overlay(image, start, end, x=0, y=0, fade=0.0)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

An image with alpha shown over output seconds `[start, end)`.

`image` is a path or anything with `.save(path)` (a PIL image, e.g. a
`tituli` render). `x`, `y` are its position (pixels or an ffmpeg
`overlay` expression). `fade` (s) fades it in and out inside the range.

### *class* mixing.edit.SourceInfo(width, height, fps, frames=None, sample_rate=None, channels=None, video_start=0.0, audio_offset=0.0, variable_rate=False)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What a render needs to know about its source (see [`probe_source()`](_autosummary/mixing.edit.html.md#mixing.edit.probe_source)).

`width` x `height` is the **displayed** size (a 90/270-degree display
rotation swaps them; ffmpeg rotates on decode). `frames` is the frame
count at `fps`. `video_start` is where the first video frame sits after
the file’s start (what an input seek counts from), and `audio_offset`
how far the sound starts after the first video frame (negative: before).
`variable_rate` says the picture is not at a constant rate (it is then
resampled by time, and `frames` comes from the duration).

### *class* mixing.edit.Span(src_in, src_out, clip)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Sound from source second `src_in` to `src_out`, under picture clip `clip`.

### *class* mixing.edit.Still(image, path='hold', zoom=None, fit='fit', content_box=None, on_aspect_mismatch='raise', dissolve_in=0.0)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A held still image with a slow move.

`image` is a path or a PIL image. `path` is the move, resolved by
`burns.resolve_move`: a name from `burns.MOVES` (`"hold"`, the
default, `"push_in"`, `"drift_left"`, …), a `burns.BurnsPath`, or
its `to_dict()` payload. `zoom` is a named move’s end zoom (`None`:
`HOLD_ZOOM` for a hold, `burns`’ default otherwise).

`fit` decides what happens when the image’s aspect is not the frame’s:
`"fit"` (default) letter- or pillarboxes it, so the whole picture is
held and never silently cover-cropped; `"fill"` lets `burns` crop it to
cover the frame. `content_box` (normalized `(x, y, w, h)` of the image)
is the part that is picture, e.g. inside a pillarboxed card: every window
of the move is slid inside it (centred on it where the window is larger),
so a zoomed move never shows the bars. Bars added by `fit="fit"` are
outside the content box automatically. A transparent still is flattened
onto `PAD_COLOR`, its alpha honoured. `on_aspect_mismatch` is passed to
`burns.resolve_move` for an explicit path authored at another aspect
(`"raise"`, default, or `"refit"`).

The move spans the whole picture clip, whatever sound cuts happen under it.

### *class* mixing.edit.Timeline(fps, sample_rate, frame_bounds, sample_bounds, sound, picture)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Frame and sample boundaries of an edit (see [`timeline()`](_autosummary/mixing.edit.html.md#mixing.edit.timeline)).

`frame_bounds[k]` / `sample_bounds[k]` is where segment `k` starts;
the last entry is the total.

#### *property* total_frames *: [int](https://docs.python.org/3/builtins/functions.html#int)*

Total number of frames on the timeline.

#### *property* total_samples *: [int](https://docs.python.org/3/builtins/functions.html#int)*

Total number of audio samples on the timeline.

### mixing.edit.as_rate(value)

A frame rate as an exact [`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction).

Strings are parsed exactly; a float near an integer or an NTSC rate
(`k * 1000 / 1001`) is taken to mean it.

```pycon
>>> as_rate("30000/1001"), as_rate(29.97), as_rate(25), as_rate(23.976)
(Fraction(30000, 1001), Fraction(30000, 1001), Fraction(25, 1), Fraction(24000, 1001))
```

* **Return type:**
  [`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction)

### mixing.edit.burns_still_renderer(still, `*`, frames, fps, size, output)

Render `still` as exactly `frames` frames of `size` with `burns`.

The move is resolved by `burns.resolve_move` at the frame’s aspect
(named moves, explicit paths, and its `on_aspect_mismatch` refusal);
the image is letter- or pillarboxed to that aspect first when
`fit="fit"`, and every window is slid inside the content box (see
[`Still`](_autosummary/mixing.edit.html.md#mixing.edit.Still)). `burns` renders integer rates only, so a fractional
`fps` (29.97) is rendered at the next integer with the \*\*same frame
count\*\*; each part restamps the frames at the edit’s rate (the move runs
0.1% slower; no frame is dropped or repeated). The default
`still_renderer` of [`render()`](_autosummary/mixing.edit.html.md#mixing.edit.render); any callable with this signature
can replace it.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### mixing.edit.probe_source(path)

Displayed size, exact frame rate, frame count, sound format and stream
offsets of `path`.

Uses `ffprobe` (its `r_frame_rate` is the exact rational; packets are
counted, which reads but does not decode the file) when one is found
beside ffmpeg or on `PATH`, else ffmpeg’s banner (rate snapped by
[`as_rate()`](_autosummary/mixing.edit.html.md#mixing.edit.as_rate), frame count from the duration, no stream offsets). Warns
when the source looks variable-rate. The reading is
[`mixing.probe.probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe)’s; this is its view for a render.

* **Return type:**
  [`SourceInfo`](_autosummary/mixing.edit.html.md#mixing.edit.SourceInfo)

### mixing.edit.punch_in_box(width, height, `*`, zoom, cx=0.5, cy=0.5)

The `(x, y, w, h)` pixel crop of a punch-in, kept inside the frame.

```pycon
>>> punch_in_box(64, 36, zoom=2.0, cx=0.0, cy=0.0)
(0, 0, 32, 18)
>>> punch_in_box(1920, 1080, zoom=1.5)
(320, 180, 1280, 720)
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### mixing.edit.render(segments, clips, \*, source, overlays=(), fps=None, output=None, still_renderer=<function burns_still_renderer>, closing_fade=0.0, join_fade=0.006, encode_args=('-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-c: a', 'aac', '-b: a', '192k', '-movflags', '+faststart'))

Render the edit `segments` / `clips` of `source`, frame-exact.

* **Parameters:**
  * **segments** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Span`](_autosummary/mixing.edit.html.md#mixing.edit.Span), [`Gap`](_autosummary/mixing.edit.html.md#mixing.edit.Gap)]]) – the sound edit list, [`Span`](_autosummary/mixing.edit.html.md#mixing.edit.Span) / [`Gap`](_autosummary/mixing.edit.html.md#mixing.edit.Gap).
  * **clips** ([`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`Hashable`](https://docs.python.org/3/library/typing.html#typing.Hashable), [`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Cam`](_autosummary/mixing.edit.html.md#mixing.edit.Cam), [`Still`](_autosummary/mixing.edit.html.md#mixing.edit.Still)]]) – picture clip id -> [`Cam`](_autosummary/mixing.edit.html.md#mixing.edit.Cam) / [`Still`](_autosummary/mixing.edit.html.md#mixing.edit.Still).
  * **source** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – the finished video being re-edited (must have sound, and an
    even size).
  * **overlays** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`Overlay`](_autosummary/mixing.edit.html.md#mixing.edit.Overlay)]) – [`Overlay`](_autosummary/mixing.edit.html.md#mixing.edit.Overlay) images composited in the final pass.
  * **fps** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – the timeline rate; default the source’s exact rate.
  * **output** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`None`](https://docs.python.org/3/builtins/constants.html#None), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – where the film goes (see [`mixing.egress`](_autosummary/mixing.egress.html.md#module-mixing.egress)); default beside
    `source` as `<stem>_edit.mp4`.
  * **still_renderer** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – `still_renderer(still, *, frames, fps, size, output)`
    renders a [`Still`](_autosummary/mixing.edit.html.md#mixing.edit.Still) as `frames` frames (see
    [`burns_still_renderer()`](_autosummary/mixing.edit.html.md#mixing.edit.burns_still_renderer), the default).
  * **closing_fade** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – seconds of fade to black (and to silence) at the end.
  * **join_fade** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – seconds of fade at each sound join (see [`JOIN_FADE_S`](_autosummary/mixing.edit.html.md#mixing.edit.JOIN_FADE_S)).
  * **encode_args** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]) – the final encode’s ffmpeg arguments.
* **Return type:**
  [`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  The written `Path` or, when `output` is a callable, what it
  returns for that path.

### mixing.edit.timeline(segments, clips, `*`, fps, sample_rate, source_frames=None, join_fade=0.006)

The frame-exact plan of an edit: frame and sample boundaries, sound and
picture pieces. Pure: no file is read.

* **Parameters:**
  * **segments** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)) – [`Span`](_autosummary/mixing.edit.html.md#mixing.edit.Span) / [`Gap`](_autosummary/mixing.edit.html.md#mixing.edit.Gap).
  * **clips** ([`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`Hashable`](https://docs.python.org/3/library/typing.html#typing.Hashable), [`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Cam`](_autosummary/mixing.edit.html.md#mixing.edit.Cam), [`Still`](_autosummary/mixing.edit.html.md#mixing.edit.Still)]]) – clip id -> [`Cam`](_autosummary/mixing.edit.html.md#mixing.edit.Cam) / [`Still`](_autosummary/mixing.edit.html.md#mixing.edit.Still).
  * **fps** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – the timeline rate (see [`as_rate()`](_autosummary/mixing.edit.html.md#mixing.edit.as_rate)).
  * **sample_rate** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – the sound’s sample rate.
  * **source_frames** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – the source’s frame count at `fps`: a span past it is
    refused, and dissolve handles past it hold the last frame
    (`None`: assume the source runs on).
  * **join_fade** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – fade (s) at each sound join that is not a continuous run.
* **Return type:**
  [`Timeline`](_autosummary/mixing.edit.html.md#mixing.edit.Timeline)

```pycon
>>> plan = timeline([Span(0, 1, "a"), Gap(0.5, "a")], {"a": Cam()},
...                 fps="30000/1001", sample_rate=48000)
>>> plan.frame_bounds, plan.sample_bounds
((0, 30, 45), (0, 48048, 72072))
```


# _autosummary/mixing.egress.html.md

# mixing.egress

Canonical *egress*: route a produced result to its destination.

Across `mixing`, every result-producing function takes a single `output`
parameter whose **role** is constant — “what to do with the result” — while its
**type** is open:

| `output` value   | behavior                                                                                                 |
|------------------|----------------------------------------------------------------------------------------------------------|
| `None`           | return the in-memory result (object producers) or<br/>save next to the input (file producers); see below |
| a **file path**  | write the result there; return the `Path`                                                                |
| a **directory**  | write with an auto-derived name; return the `Path`                                                       |
| a **callable**   | return `output(result)` — the general escape hatch                                                       |

There are two flavors of producer, modeled by two helpers:

- [`deliver()`](_autosummary/mixing.egress.html.md#mixing.egress.deliver) — *object-first*: `output=None` returns the in-memory
  object (e.g. an `Audio`). Used by editing functions that
  build a value you may want to keep chaining.
- [`write_egress()`](_autosummary/mixing.egress.html.md#mixing.egress.write_egress) — *file-first*: `output=None` saves to a default path
  (typically beside the input) and returns it. Used by file→file operations
  whose whole point is to produce a file.

Both accept the same `output` forms, so callers learn one mental model.
`Output` is the shared type alias.

### Module Attributes

| [`Output`](_autosummary/mixing.egress.html.md#mixing.egress.Output)   | nothing, a filesystem path/dir, or a result-consuming sink.   |
|-----------------------------------------------------------|---------------------------------------------------------------|

### Functions

| [`is_path_output`](_autosummary/mixing.egress.html.md#mixing.egress.is_path_output)(output)                           | True if `output` denotes a filesystem path (`str` / `os.PathLike`).       |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [`is_sink`](_autosummary/mixing.egress.html.md#mixing.egress.is_sink)(output)                                  | True if `output` is a result-consuming callable (not a path).             |
| [`resolve_output_path`](_autosummary/mixing.egress.html.md#mixing.egress.resolve_output_path)(output, \*, default_name)    | Resolve a path/dir `output` to a concrete file `Path` (parents created).  |
| [`deliver`](_autosummary/mixing.egress.html.md#mixing.egress.deliver)(result, output, \*, write, default_name) | Object-first egress: route an in-memory `result` to `output`.             |
| [`write_egress`](_autosummary/mixing.egress.html.md#mixing.egress.write_egress)(output, \*, default_path, write)    | File-first egress: for operations whose primary effect is writing a file. |

### mixing.egress.Output

nothing, a filesystem path/dir, or a result-consuming sink.

* **Type:**
  An egress target

alias of [`None`](https://docs.python.org/3/builtins/constants.html#None) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | `os.PathLike[str]` | `Callable`[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### mixing.egress.deliver(result, output, `*`, write, default_name)

Object-first egress: route an in-memory `result` to `output`.

- `None` → return `result` unchanged (no I/O).
- sink callable → return `output(result)`.
- path/dir → `write(result, path)` then return the `Path`.

* **Parameters:**
  * **result** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – the produced in-memory value (e.g. an `Audio`).
  * **output** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`None`](https://docs.python.org/3/builtins/constants.html#None), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – the egress target (see module docstring).
  * **write** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – `write(result, path)` persists `result` to `path`.
  * **default_name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – filename to use when `output` is a directory.
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### mixing.egress.is_path_output(output)

True if `output` denotes a filesystem path (`str` / `os.PathLike`).

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### mixing.egress.is_sink(output)

True if `output` is a result-consuming callable (not a path).

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### mixing.egress.resolve_output_path(output, `*`, default_name)

Resolve a path/dir `output` to a concrete file `Path` (parents created).

A directory `output` (existing, or with a trailing separator) is joined
with `default_name`. Only call this when `output` is a path — not
`None` and not a sink.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### mixing.egress.write_egress(output, `*`, default_path, write)

File-first egress: for operations whose primary effect is writing a file.

- `None` → write to `default_path` (e.g. beside the input) and return it.
- sink callable → write to `default_path`, then return `output(path)`.
- path/dir → write to that file (dir → `default_path`’s name inside it).

* **Parameters:**
  * **output** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`None`](https://docs.python.org/3/builtins/constants.html#None), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – the egress target (see module docstring).
  * **default_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – where to write when `output` is `None` / a sink, and
    the source of the auto filename when `output` is a directory.
  * **write** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – `write(path)` performs the actual encode to `path`.
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)


# _autosummary/mixing.errors.html.md

# mixing.errors

Typed errors `mixing` raises — the home for exceptions a caller may want to catch.

Pure stdlib, imported by the lazy facade without pulling any backend, so a consumer
can `from mixing import WindowTooWideForClip` in a light module and still catch what
a heavy one raises.

The convention: an error class carries the MEASURED numbers as attributes, not only in
its message, so a caller can act on them (retry at the largest valid window, say) rather
than parse prose.

### Exceptions

| [`MixingError`](_autosummary/mixing.errors.html.md#mixing.errors.MixingError)                                | Base for every error `mixing` raises on its own behalf.                                                                                      |
|---------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| [`WindowTooWideForClip`](_autosummary/mixing.errors.html.md#mixing.errors.WindowTooWideForClip)(\*, clip_index, ...)  | An explicit analysis window leaves a clip no second, independent look.                                                                       |
| [`ProbeError`](_autosummary/mixing.errors.html.md#mixing.errors.ProbeError)                                 | ffmpeg/ffprobe could not read a media file (see [`mixing.probe.probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe)).   |
| [`MediaNotFoundError`](_autosummary/mixing.errors.html.md#mixing.errors.MediaNotFoundError)                         | The media file to probe does not exist (also a [`FileNotFoundError`](https://docs.python.org/3/builtins/exceptions.html#FileNotFoundError)). |
| [`GainCappedWarning`](_autosummary/mixing.errors.html.md#mixing.errors.GainCappedWarning)([message, subject, ...]) | A leveling gain was capped at `max_gain_db` (it would mostly amplify noise).                                                                 |

### *exception* mixing.errors.GainCappedWarning(message='', `*`, subject=None, measured_lufs=None, target_lufs=None, requested_gain_db=None, max_gain_db=None)

Bases: [`UserWarning`](https://docs.python.org/3/builtins/exceptions.html#UserWarning)

A leveling gain was capped at `max_gain_db` (it would mostly amplify noise).

Raised (as a warning) by `mixing.loudness.level_group()` and
`mixing.loudness.level_file()`. A `UserWarning` subclass, so a caller
can tell it from any other warning
(`warnings.catch_warnings` + `issubclass`, or a `"error"` filter on
this class alone), with the numbers as attributes.

#### subject

what was leveled (`level_group`’s `subject=`, default
`"group"`; `level_file`’s source file name).

#### measured_lufs

its measured loudness.

#### target_lufs

the loudness asked for.

#### requested_gain_db

the gain that would have reached it.

#### max_gain_db

the cap the gain was held to.

### *exception* mixing.errors.MediaNotFoundError

Bases: [`ProbeError`](_autosummary/mixing.errors.html.md#mixing.errors.ProbeError), [`FileNotFoundError`](https://docs.python.org/3/builtins/exceptions.html#FileNotFoundError)

The media file to probe does not exist (also a [`FileNotFoundError`](https://docs.python.org/3/builtins/exceptions.html#FileNotFoundError)).

### *exception* mixing.errors.MixingError

Bases: [`Exception`](https://docs.python.org/3/builtins/exceptions.html#Exception)

Base for every error `mixing` raises on its own behalf.

### *exception* mixing.errors.ProbeError

Bases: [`MixingError`](_autosummary/mixing.errors.html.md#mixing.errors.MixingError), [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError)

ffmpeg/ffprobe could not read a media file (see [`mixing.probe.probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe)).

A [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError), so the `except ValueError` handlers that caught the
probes it replaced keep working.

### *exception* mixing.errors.WindowTooWideForClip(`*`, clip_index, clip_duration_s, window_s, hop_s, max_window_s)

Bases: [`MixingError`](_autosummary/mixing.errors.html.md#mixing.errors.MixingError), [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError)

An explicit analysis window leaves a clip no second, independent look.

Raised by `mixing.audio.align_clips_to_reference()` when the caller passes a
`window_s` wider than [`max_window_s`](_autosummary/mixing.errors.html.md#mixing.errors.WindowTooWideForClip.max_window_s) — the length above which the clip holds
no second INDEPENDENT window, so the consensus vote has nothing to arbitrate and
`support` comes back `None`.

Why an error and not a clamp or a silent single window: the caller asked for a
windowed vote and would otherwise receive a single whole-clip correlation whose
only signal is the ABSENCE of a support number — indistinguishable from a clip
that is genuinely too short to support at any window (issue #43). Clamping would
be worse still: an explicit `window_s` is the caller saying what a window means
for their material, and silently measuring at a different one makes `support`
incomparable across a set for a reason nothing reports.

It subclasses [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError) because it is an argument that cannot be honored,
so existing `except ValueError` handlers around alignment keep working.

#### clip_index

Position of the offending clip in the `clips` sequence, or
`None` when the caller did not identify one.

#### clip_duration_s

The clip’s duration in seconds.

#### window_s

The window that was asked for.

#### hop_s

The hop in force — the caller’s, or the one derived from `window_s`.
Reported because it is part of the grid that was asked for; it is NOT part
of the bound, which does not depend on it (see
`_max_supportable_window_s()`).

#### max_window_s

The largest window that still leaves this clip a second,
independent look. The bound is inclusive, so for any clip long enough to be
worth aligning a retry at exactly this window measures — which is what makes
it worth reporting. A degenerate clip of a sample or two has no such window
at all; the value is floored at one sample there and is a lower bound rather
than a promise.


# _autosummary/mixing.probe.html.md

# mixing.probe

One light media probe: `ffprobe` first, ffmpeg’s banner as the fallback.

What a file holds (its displayed size, exact frame rate, frame count, stream
start times, rotation, duration, sound format), read by subprocess so that
importing this module pulls no media library (no moviepy, opencv, numpy or
PIL). [`mixing.edit`](_autosummary/mixing.edit.html.md#module-mixing.edit) and `mixing.video.cutaways` both read their
sources through it.

```pycon
>>> from mixing.probe import probe
>>> info = probe("talk.mp4")
>>> info.fps, info.frames, info.width, info.height
(Fraction(30000, 1001), 900, 1920, 1080)
```

**Two methods, one result.** [`probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe) returns a frozen [`MediaProbe`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe)
whose `method` says how it was read:

- `"ffprobe"` (exact): the rate is `r_frame_rate` as a
  [`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction) (`30000/1001` stays exact), the frame count is
  > the counted video packets (or the container’s `nb_frames` header), the
  > video starts at its `start_time` and the sound at its first **decoded**
  > frame (an opus stream’s first packet precedes it by its pre-skip), cover
  > art (`attached_pic`) is not taken for the picture, the rotation comes from the display
  > matrix (side data) or the `rotate` tag, and `r_frame_rate` is checked
  > against `avg_frame_rate` (and the packet count against the duration) to
  > detect a variable rate.
- `"banner"` (approximate): when no `ffprobe` sits beside
  [`mixing.util.ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe) or on `PATH` (imageio-ffmpeg’s build ships
  > none), the text `ffmpeg -i` prints is parsed by [`parse_banner()`](_autosummary/mixing.probe.html.md#mixing.probe.parse_banner). The
  > rates are the printed decimals (`tbr` as `fps`, `fps` as `avg_fps`)
  > snapped by [`snap_rate()`](_autosummary/mixing.probe.html.md#mixing.probe.snap_rate), the frame count is estimated from the
  > **container** duration, both streams are assumed to start with the file, and
  > a variable rate is seen only when the two printed rates disagree.

`ffprobe=` is the seam: the default finds one ([`find_ffprobe()`](_autosummary/mixing.probe.html.md#mixing.probe.find_ffprobe)), a path
uses that binary, `None` forces the banner. A file that does not exist raises
[`MediaNotFoundError`](_autosummary/mixing.errors.html.md#mixing.errors.MediaNotFoundError); one ffmpeg cannot read raises
[`ProbeError`](_autosummary/mixing.errors.html.md#mixing.errors.ProbeError) (both are `ValueError` subclasses).

### Module Attributes

| [`AUTO_FFPROBE`](_autosummary/mixing.probe.html.md#mixing.probe.AUTO_FFPROBE)   | `probe(ffprobe=AUTO_FFPROBE)` (the default) looks for an ffprobe with [`find_ffprobe()`](_autosummary/mixing.probe.html.md#mixing.probe.find_ffprobe); a path names one; `None` forces the banner.   |
|-----------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`FFPROBE_METHOD`](_autosummary/mixing.probe.html.md#mixing.probe.FFPROBE_METHOD) | [`MediaProbe.method`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.method) of an exact (`ffprobe`) and an approximate (`ffmpeg -i` banner) reading.                                          |

### Functions

| [`probe`](_autosummary/mixing.probe.html.md#mixing.probe.probe)(media, \*[, ffprobe, count_packets, ...])   | Probe `media` with ffprobe when there is one, else with ffmpeg's banner.                                                                                                                                                                                                                                                                                                                                                               |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`probe_duration`](_autosummary/mixing.probe.html.md#mixing.probe.probe_duration)(media, \*[, timeout, ffmpeg])      | The container duration of `media` in seconds, from `ffmpeg -i`, or `None`.                                                                                                                                                                                                                                                                                                                                                             |
| [`parse_banner`](_autosummary/mixing.probe.html.md#mixing.probe.parse_banner)(text)                                | A [`MediaProbe`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe) from the text `ffmpeg -i FILE` prints (approximate).                                                                                                                                                                                                                                                                                                                     |
| [`find_ffprobe`](_autosummary/mixing.probe.html.md#mixing.probe.find_ffprobe)(\*[, ffmpeg])                        | The ffprobe beside `ffmpeg` (default [`mixing.util.ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe); a bare name is looked up on `PATH`), else the one on `PATH`, \*\*except for the pip-bundled build\*\*: a PATH ffprobe is not trusted with it (builds disagree on codec priming and stream starts, #136) unless that is the PATH ffmpeg too, and the probe then falls back to the ffmpeg banner. |
| [`snap_rate`](_autosummary/mixing.probe.html.md#mixing.probe.snap_rate)(fps)                                    | A float frame rate as the exact rate it stands for.                                                                                                                                                                                                                                                                                                                                                                                    |

### Classes

| [`MediaProbe`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe)(method[, duration, width, ...])   | What [`probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe) read about a media file.                                                                                     |
|-----------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`MediaStream`](_autosummary/mixing.probe.html.md#mixing.probe.MediaStream)(kind[, codec, attached_pic])     | One stream of a media file, as [`probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe) lists them in [`MediaProbe.streams`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.streams). |

### mixing.probe.AUTO_FFPROBE *= 'auto'*

`probe(ffprobe=AUTO_FFPROBE)` (the default) looks for an ffprobe with
[`find_ffprobe()`](_autosummary/mixing.probe.html.md#mixing.probe.find_ffprobe); a path names one; `None` forces the banner.

### mixing.probe.FFPROBE_METHOD *= 'ffprobe'*

[`MediaProbe.method`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.method) of an exact (`ffprobe`) and an approximate
(`ffmpeg -i` banner) reading.

### *class* mixing.probe.MediaProbe(method, duration=None, width=None, height=None, rotation=0.0, fps=None, avg_fps=None, frames=None, packets=None, video_start=0.0, video_duration=None, audio_start=None, sample_rate=None, channels=None, variable_rate=False, has_audio=False, streams=())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What [`probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe) read about a media file.

Video fields are `None` (and `has_video` false) for an audio-only file;
sound fields are `None` (and `has_audio` false) for a silent one.

#### method

`"ffprobe"` (exact) or `"banner"` (approximate, see the
module docstring).

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### duration

the container’s duration (s), `None` when not stated.

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]

### width, height

the size of the first video stream’s decoded frames
after the display rotation (a 90/270-degree rotation swaps the
coded size, as ffmpeg’s decode does). The sample aspect ratio is
not applied: an anamorphic stream reports its storage size.

#### rotation

the display rotation in degrees, as ffmpeg reports it.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### fps

the nominal rate (`r_frame_rate`, else `avg_frame_rate`); from
the banner, its `tbr` (else its `fps`) snapped by [`snap_rate()`](_autosummary/mixing.probe.html.md#mixing.probe.snap_rate).

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction)]

#### avg_fps

`avg_frame_rate`; from the banner, its `fps`. `None`
when unset.

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction)]

#### frames

the frame count as the stream plays: the video packets when
known, else the video duration times [`playback_fps`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.playback_fps). At a
constant rate that is the count at `fps`; for a `variable_rate`
stream it is the frames decoded one by one (a 24 fps film whose
`r_frame_rate` reads 120 has its 192 frames, not 956), and
[`frames_at()`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.frames_at) gives the count resampled to a timeline rate.

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

#### packets

the video packet count, counted (`count_packets=True`) or
the container’s `nb_frames` header; `None` when unknown.

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

#### video_start

where the first video frame sits after the file’s start
(what an input seek counts from).

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### video_duration

the video stream’s own length (s).

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]

#### audio_start

where the sound’s first decoded frame plays after the
file’s start (from the banner, assumed `0.0`: it states no
stream start times).

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]

### sample_rate, channels

of the first audio stream.

#### variable_rate

the picture is not at a constant rate (the nominal and
average rates disagree by more than `VFR_TOLERANCE`, or, from
ffprobe, the packets disagree with the duration).

* **Type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### has_audio

the file has an audio stream.

* **Type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

#### streams

every stream of the file, in file order ([`MediaStream`](_autosummary/mixing.probe.html.md#mixing.probe.MediaStream)).

* **Type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`MediaStream`](_autosummary/mixing.probe.html.md#mixing.probe.MediaStream), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]

#### *property* audio_offset *: [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)[[float](https://docs.python.org/3/builtins/functions.html#float)]*

before).

* **Type:**
  How far the sound starts after the first video frame (negative

#### *property* coded_size *: [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)[[Tuple](https://docs.python.org/3/library/typing.html#typing.Tuple)[[int](https://docs.python.org/3/builtins/functions.html#int), [int](https://docs.python.org/3/builtins/functions.html#int)]]*

`(width, height)` as stored, before the display rotation.

#### *property* exact *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Whether this came from ffprobe (exact) rather than the banner.

#### frames_at(rate)

The frame count of the video resampled by time to `rate` (fps):
its duration times `rate`; `None` when the duration is unknown.

What a renderer with a `rate` timeline has from a variable-rate
source (each timeline frame the nearest source frame), as opposed to
[`frames`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.frames), the frames the stream holds.

`rate` is exact (a `Fraction`, an `int` or a `"30000/1001"`
string) or a float, snapped by [`snap_rate()`](_autosummary/mixing.probe.html.md#mixing.probe.snap_rate) (`29.97` is NTSC).

```pycon
>>> MediaProbe("ffprobe", video_duration=8.0).frames_at(120)
960
```

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

#### *property* has_video *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

Whether the media has a video picture (a known width).

#### *property* playback_fps *: [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)[[Fraction](https://docs.python.org/3/library/fractions.html#fractions.Fraction)]*

The rate the frames actually arrive at, decoded one by one.

`fps` (`r_frame_rate`) is the lowest rate that represents every
timestamp, not the rate frames arrive at: a 24 fps film with sub-frame
holes between its shots reads `120/1` (reeleehq/an#195, cutan’s
`stream_fps`). So for a `variable_rate` stream the average rate is
the playback rate (or, when the container states none, as mkv barely
does, [`frames`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.frames) over the duration); otherwise `fps` (`avg_fps`
when it is unset).

```pycon
>>> MediaProbe("ffprobe", fps=Fraction(120), avg_fps=Fraction(5760, 239),
...            variable_rate=True).playback_fps
Fraction(5760, 239)
>>> MediaProbe("ffprobe", fps=Fraction(24), avg_fps=Fraction(24)).playback_fps
Fraction(24, 1)
```

### *class* mixing.probe.MediaStream(kind, codec=None, attached_pic=False)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One stream of a media file, as [`probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe) lists them in [`MediaProbe.streams`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.streams).

#### kind

`"video"`, `"audio"`, `"subtitle"`, `"data"`, `"attachment"`
(ffprobe’s `codec_type`, the banner’s stream label, lower-cased). Cover
art is a `"video"` stream with `attached_pic`.

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### codec

the codec’s short name (`"h264"`, `"aac"`), `None` when not stated.

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### attached_pic

the stream is a still picture attached to the file (an mp3’s or
m4a’s cover art), not a picture track.

* **Type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### mixing.probe.find_ffprobe(`*`, ffmpeg=None)

The ffprobe beside `ffmpeg` (default [`mixing.util.ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe); a bare
name is looked up on `PATH`), else the one on `PATH`, \*\*except for the pip-bundled
build\*\*: a PATH ffprobe is not trusted with it (builds disagree on codec
priming and stream starts, #136) unless that is the PATH ffmpeg too, and the
probe then falls back to the ffmpeg banner.

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### mixing.probe.parse_banner(text)

A [`MediaProbe`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe) from the text `ffmpeg -i FILE` prints (approximate).

The banner states the container duration, the first video stream’s coded
size, its two rates (`N tbr` is ffmpeg’s guess at `r_frame_rate` and
becomes `fps`; `N fps` is `avg_frame_rate` and becomes `avg_fps`;
both snapped by [`snap_rate()`](_autosummary/mixing.probe.html.md#mixing.probe.snap_rate)), the display rotation and the first
audio stream’s rate and layout. It has no per-stream start times (both
streams are **assumed** to start with the file: `video_start` and
`audio_start` are `0.0`) and no packet count (`frames` is the
container duration times [`MediaProbe.playback_fps`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe.playback_fps)), so a variable rate is detected only
when the two printed rates disagree.

```pycon
>>> found = parse_banner('''Duration: 00:00:10.50, start: 0.0
...   Stream #0:0: Video: h264, yuv420p, 1920x1080 [SAR 1:1], 29.97 fps
...   Stream #0:1: Audio: aac, 48000 Hz, stereo, fltp''')
>>> found.fps, found.frames, (found.width, found.height), found.channels
(Fraction(30000, 1001), 315, (1920, 1080), 2)
```

* **Return type:**
  [`MediaProbe`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe)

### mixing.probe.probe(media, `*`, ffprobe='auto', count_packets=True, ffmpeg=None, timeout=None)

Probe `media` with ffprobe when there is one, else with ffmpeg’s banner.

* **Parameters:**
  * **media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – the file (or any location ffmpeg opens).
  * **ffprobe** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – the ffprobe binary. [`AUTO_FFPROBE`](_autosummary/mixing.probe.html.md#mixing.probe.AUTO_FFPROBE) (default) finds one
    with [`find_ffprobe()`](_autosummary/mixing.probe.html.md#mixing.probe.find_ffprobe) (beside `ffmpeg`); `None` forces the
    approximate banner ([`parse_banner()`](_autosummary/mixing.probe.html.md#mixing.probe.parse_banner)).
  * **count_packets** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – have ffprobe count the video packets (reads, but does
    not decode, the whole file) for an exact frame count. `False`
    uses the container’s `nb_frames` header, which mkv lacks.
  * **ffmpeg** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – the ffmpeg whose banner is read, and beside which ffprobe is
    looked for (default [`mixing.util.ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe); `"ffmpeg"` for
    the one on `PATH`), as `mixing.decode` takes it.
  * **timeout** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]) – seconds the whole probe may take (every ffprobe/ffmpeg run it
    makes); the run still going then is killed, with what it started,
    and [`FfmpegTimeout`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegTimeout) is raised. `None`
    (default) for no bound.
* **Raises:**
  * [**MediaNotFoundError**](_autosummary/mixing.errors.html.md#mixing.errors.MediaNotFoundError) – `media` does not exist (a `FileNotFoundError`
        too, so tell it from a missing `ffmpeg` by this class).
  * [**ProbeError**](_autosummary/mixing.errors.html.md#mixing.errors.ProbeError) – ffmpeg/ffprobe cannot read it, or the named `ffprobe`
        cannot be run.
  * [**OSError**](https://docs.python.org/3/builtins/exceptions.html#OSError) – the `ffmpeg` read for the banner cannot be run (a missing
        binary is a `FileNotFoundError`), as with `mixing.decode`.
  * [**FfmpegTimeout**](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegTimeout) – the probe ran past `timeout` (a `TimeoutError`).
  * [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – `ffprobe=""`, or `timeout` is not `None` or seconds > 0.
* **Return type:**
  [`MediaProbe`](_autosummary/mixing.probe.html.md#mixing.probe.MediaProbe)

### mixing.probe.probe_duration(media, `*`, timeout=30.0, ffmpeg=None)

The container duration of `media` in seconds, from `ffmpeg -i`, or `None`.

The cheap question alone: [`probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe)’s banner reading (one `ffmpeg -i`,
no ffprobe lookup), and `None` rather than an error whenever the duration
cannot be had: the file is missing or unreadable, its container states no
duration, or ffmpeg is still running `timeout` seconds after it started.
Unlike [`probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe) and `mixing.decode`, whose `timeout` defaults to
no bound and raises [`FfmpegTimeout`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegTimeout), this one is
bounded by default and answers `None`: it is the question a caller asks
before deciding anything, and must not hang it. On expiry ffmpeg is killed
with whatever it started (see [`mixing.ffmpeg.run_ffmpeg()`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.run_ffmpeg)).

* **Parameters:**
  * **media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – the file (or any location ffmpeg opens).
  * **timeout** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]) – seconds to wait for ffmpeg (default
    `DEFAULT_PROBE_DURATION_TIMEOUT`); `None` (or `inf`)
    waits forever.
  * **ffmpeg** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – the executable, as [`probe()`](_autosummary/mixing.probe.html.md#mixing.probe.probe) takes it.
* **Raises:**
  * [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – `timeout` is not `None` or a number of seconds > 0
        (see [`mixing.ffmpeg.check_timeout()`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.check_timeout)).
  * [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – no ffmpeg executable can be found (see
        [`mixing.util.ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe)).
  * [**OSError**](https://docs.python.org/3/builtins/exceptions.html#OSError) – the `ffmpeg` given cannot be run.
* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]

### mixing.probe.snap_rate(fps)

A float frame rate as the exact rate it stands for.

A rate near an integer or an NTSC rate (`k * 1000 / 1001`) is taken to
mean it; anything else is approximated with a denominator of at most
`MAX_RATE_DENOMINATOR`.

```pycon
>>> snap_rate(29.97), snap_rate(25.0), snap_rate(23.976), snap_rate(12.5)
(Fraction(30000, 1001), Fraction(25, 1), Fraction(24000, 1001), Fraction(25, 2))
```

* **Return type:**
  [`Fraction`](https://docs.python.org/3/library/fractions.html#fractions.Fraction)


# _autosummary/mixing.srt.html.md

# mixing.srt

Canonical SRT / timeline parsing and formatting (pure, dependency-free).

This is the single source of truth for SubRip (`.srt`) time handling in
`mixing`. Before consolidation the same logic was reimplemented in three
places (`dubbing.srt`, `video.video_subtitles`, `transcript.formats`)
with subtly different rounding and tolerance; those modules now re-export from
here.

The vocabulary:

- A **timestamp** is the `HH:MM:SS,mmm` string SRT uses; [`seconds_to_srt_time()`](_autosummary/mixing.srt.html.md#mixing.srt.seconds_to_srt_time)
  and [`srt_time_to_seconds()`](_autosummary/mixing.srt.html.md#mixing.srt.srt_time_to_seconds) convert between it and seconds (a `float`).
- A [`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue) is one subtitle block: a 1-based `index`, `start`/`end`
  in seconds, and `text` (which may contain embedded newlines).

Times are always seconds (`float`) everywhere except the timestamp string.

### Module Attributes

| [`TIME_RE`](_autosummary/mixing.srt.html.md#mixing.srt.TIME_RE)               | Matches an SRT cue time line, tolerant of `,` or `.` as the ms separator.   |
|------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`fmt_srt_time`](_autosummary/mixing.srt.html.md#mixing.srt.fmt_srt_time)(seconds) | Back-compat aliases — historically these names lived in different modules.  |

### Functions

| [`srt_time_to_seconds`](_autosummary/mixing.srt.html.md#mixing.srt.srt_time_to_seconds)(timestamp)                  | Parse an `HH:MM:SS,mmm` (or `.mmm`) SRT timestamp to seconds.                                            |
|--------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| [`seconds_to_srt_time`](_autosummary/mixing.srt.html.md#mixing.srt.seconds_to_srt_time)(seconds)                    | Format a time in seconds as an SRT timestamp `HH:MM:SS,mmm`.                                             |
| [`fmt_srt_time`](_autosummary/mixing.srt.html.md#mixing.srt.fmt_srt_time)(seconds)                           | Back-compat aliases — historically these names lived in different modules.                               |
| [`to_srt_time`](_autosummary/mixing.srt.html.md#mixing.srt.to_srt_time)(seconds)                            | Format a time in seconds as an SRT timestamp `HH:MM:SS,mmm`.                                             |
| [`parse_srt`](_autosummary/mixing.srt.html.md#mixing.srt.parse_srt)(srt_text)                             | Parse SRT text into a list of [`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue) objects.              |
| [`dump_srt`](_autosummary/mixing.srt.html.md#mixing.srt.dump_srt)(cues)                                  | Serialize cues back to SRT text, renumbering from 1.                                                     |
| [`shift_srt_timestamps`](_autosummary/mixing.srt.html.md#mixing.srt.shift_srt_timestamps)(srt_text[, shift_seconds]) | Shift every cue time line in `srt_text` by `shift_seconds`.                                              |
| [`parse_vtt`](_autosummary/mixing.srt.html.md#mixing.srt.parse_vtt)(vtt_text, \*[, clean])                | Parse WebVTT into cues; the counterpart of [`parse_srt()`](_autosummary/mixing.srt.html.md#mixing.srt.parse_srt). |
| [`parse_vtt_words`](_autosummary/mixing.srt.html.md#mixing.srt.parse_vtt_words)(vtt_text)                       | Parse a WebVTT caption file into a word list shaped like Scribe's.                                       |

### Classes

| [`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)(index, start, end, text)   | One SRT subtitle cue.   |
|---------------------------------------------------------------------------------|-------------------------|

### *class* mixing.srt.Cue(index, start, end, text)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One SRT subtitle cue.

#### index

1-based cue number.

* **Type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### start

Start time in seconds.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### end

End time in seconds.

* **Type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

#### text

Cue text (may contain embedded newlines).

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### *property* duration *: [float](https://docs.python.org/3/builtins/functions.html#float)*

Cue duration in seconds (never negative).

### mixing.srt.TIME_RE *= re.compile('(\\\\d{1,2}):(\\\\d{2}):(\\\\d{2})[,.](\\\\d{1,3})\\\\s\*-->\\\\s\*(\\\\d{1,2}):(\\\\d{2}):(\\\\d{2})[,.](\\\\d{1,3})')*

Matches an SRT cue time line, tolerant of `,` or `.` as the ms separator.

### mixing.srt.dump_srt(cues)

Serialize cues back to SRT text, renumbering from 1.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.srt.fmt_srt_time(seconds)

Back-compat aliases — historically these names lived in different modules.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.srt.parse_srt(srt_text)

Parse SRT text into a list of [`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue) objects.

Tolerant of blank-line spacing variations and of either `,` or `.` as
the millisecond separator. Cues without a valid time line are skipped.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]

### mixing.srt.parse_vtt(vtt_text, `*`, clean=True)

Parse WebVTT into cues; the counterpart of [`parse_srt()`](_autosummary/mixing.srt.html.md#mixing.srt.parse_srt).

Tolerates a missing hour field, cue settings, and `NOTE`/`STYLE` blocks.
Cue identifiers are dropped: `Cue.index` is the cue’s 1-based position in
the file. A cue with no text is kept (`text=""`). With `clean` (default)
inline timestamp and `<c>` tags are stripped, entities unescaped and all
whitespace, line breaks included, collapsed to single spaces; `clean=False`
keeps each cue’s text as written (lines joined by newlines).

```pycon
>>> [(c.start, c.end, c.text) for c in parse_vtt(
...     "WEBVTT\n\n01:02.500 --> 01:04.000\n<c>Hi</c> there")]
[(62.5, 64.0, 'Hi there')]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Cue`](_autosummary/mixing.srt.html.md#mixing.srt.Cue)]

### mixing.srt.parse_vtt_words(vtt_text)

Parse a WebVTT caption file into a word list shaped like Scribe’s.

Each entry is `{"text", "start", "end", "type": "word"}` (seconds), the same
shape [`mixing.transcript.transcribe()`](_autosummary/mixing.transcript.html.md#mixing.transcript.transcribe) returns under `"words"`, so the
result plugs into the word-level helpers (`words_to_srt`,
`mixing.audio.segmentation.text_before_segments()`, …).

YouTube auto-captions carry per-word timings as inline `<hh:mm:ss.mmm>`
tags; text before a line’s first tag takes the cue start (or, on a later
line of the same cue, the latest timing seen), and the rolling duplicate lines
(no inline timings) are ignored. A file with no inline timings falls back to
one entry per cue (its whole text). A word ends where the next one starts
(capped at its cue end). Tags are stripped and HTML entities unescaped.

```pycon
>>> vtt = '''WEBVTT
...
... 00:00:12.240 --> 00:00:15.509 align:start position:0%
... Music<00:00:12.639><c> with</c><00:00:12.800><c> meaning</c>
...
... 00:00:15.509 --> 00:00:15.519 align:start position:0%
... Music with meaning
... '''
>>> [(w["text"], w["start"]) for w in parse_vtt_words(vtt)]
[('Music', 12.24), ('with', 12.639), ('meaning', 12.8)]
>>> parse_vtt_words("1\n00:01.000 --> 00:02.500\nRock &amp; roll\n\nNOTE hi\n")
[{'text': 'Rock & roll', 'start': 1.0, 'end': 2.5, 'type': 'word'}]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### mixing.srt.seconds_to_srt_time(seconds)

Format a time in seconds as an SRT timestamp `HH:MM:SS,mmm`.

Milliseconds are *rounded* (not truncated), with carry handled correctly,
and negative inputs clamp to zero.

```pycon
>>> seconds_to_srt_time(2592.187)
'00:43:12,187'
>>> seconds_to_srt_time(1.5)
'00:00:01,500'
>>> seconds_to_srt_time(-3)
'00:00:00,000'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.srt.shift_srt_timestamps(srt_text, shift_seconds=0.0)

Shift every cue time line in `srt_text` by `shift_seconds`.

Negative values shift earlier; resulting negative times clamp to zero.

```pycon
>>> srt = '1\n00:43:12,187 --> 00:43:13,817\nHello world'
>>> '00:00:00,187 --> 00:00:01,817' in shift_srt_timestamps(srt, -2592)
True
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.srt.srt_time_to_seconds(timestamp)

Parse an `HH:MM:SS,mmm` (or `.mmm`) SRT timestamp to seconds.

```pycon
>>> srt_time_to_seconds('00:43:12,187')
2592.187
>>> srt_time_to_seconds('00:00:01.500')
1.5
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### mixing.srt.to_srt_time(seconds)

Format a time in seconds as an SRT timestamp `HH:MM:SS,mmm`.

Milliseconds are *rounded* (not truncated), with carry handled correctly,
and negative inputs clamp to zero.

```pycon
>>> seconds_to_srt_time(2592.187)
'00:43:12,187'
>>> seconds_to_srt_time(1.5)
'00:00:01,500'
>>> seconds_to_srt_time(-3)
'00:00:00,000'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/mixing.transcript.html.md

# mixing.transcript

Transcript-driven media editing.

Speech-to-text via ElevenLabs Scribe, filler-word detection, and
timeline-aware cuts of audio/video. Produces editable transcripts
(plain prose, SRT, word-level JSON) and applies cuts via ffmpeg.

The HTTP client uses stdlib only (no `requests` or `elevenlabs` SDK
dependency), so the package adds no required deps. The runtime needs
an ffmpeg (`mixing.util.ffmpeg_exe`) for media operations, and an ElevenLabs API key (env
var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) or explicit `api_key=`) for transcription.

Quick start:

```pycon
>>> from mixing.transcript import remove_fillers
>>> result = remove_fillers("input.mov", "out/")
>>> print(result.cleaned_media)
```

Lower-level building blocks:

```pycon
>>> from mixing.transcript import (
...     transcribe, build_cuts, keeps_from_cuts,
...     words_to_srt, words_to_prose, apply_keeps,
... )
```

Time authored text (a script, a cue) by the transcribed words:

```pycon
>>> from mixing.transcript import align_words, tokens_of
>>> heard = [("hello", 0.5, 0.9), ("there", 0.9, 1.3)]
>>> align_words(tokens_of("Hello there!"), heard).coverage
1.0
```

### Functions

| [`transcribe`](_autosummary/mixing.transcript.html.md#mixing.transcript.transcribe)(audio, \*[, api_key, model_id, ...])    | Transcribe `audio` with ElevenLabs Scribe.                                                                                                                                              |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`default_cache_dir`](_autosummary/mixing.transcript.html.md#mixing.transcript.default_cache_dir)()                                | Default on-disk cache for Scribe responses.                                                                                                                                             |
| [`is_filler`](_autosummary/mixing.transcript.html.md#mixing.transcript.is_filler)(item, \*[, fillers, audio_events])       | Return `True` if `item` is a filler word or a removable audio event.                                                                                                                    |
| [`build_cuts`](_autosummary/mixing.transcript.html.md#mixing.transcript.build_cuts)(words, \*[, fillers, ...])              | Compute time ranges to REMOVE.                                                                                                                                                          |
| [`keeps_from_cuts`](_autosummary/mixing.transcript.html.md#mixing.transcript.keeps_from_cuts)(cuts, duration)                    | Return ranges to KEEP given the cut ranges and total duration.                                                                                                                          |
| [`normalize_token`](_autosummary/mixing.transcript.html.md#mixing.transcript.normalize_token)(text)                              | Lowercase and strip non-alpha so `"Uh,"` -> `"uh"`.                                                                                                                                     |
| [`fmt_srt_time`](_autosummary/mixing.transcript.html.md#mixing.transcript.fmt_srt_time)(seconds)                              | Back-compat aliases — historically these names lived in different modules.                                                                                                              |
| [`words_to_srt`](_autosummary/mixing.transcript.html.md#mixing.transcript.words_to_srt)(words, \*[, max_chars, ...])          | Render an SRT from a Scribe word list (no filler removal, no remapping).                                                                                                                |
| [`words_to_srt_remapped`](_autosummary/mixing.transcript.html.md#mixing.transcript.words_to_srt_remapped)(words, cuts, \*[, ...])      | SRT aligned to a post-cut timeline.                                                                                                                                                     |
| [`words_to_prose`](_autosummary/mixing.transcript.html.md#mixing.transcript.words_to_prose)(words, \*[, paragraph_pause, ...])  | Render a Scribe word list as plain prose, with paragraph breaks on long pauses.                                                                                                         |
| [`remap_time_after_cuts`](_autosummary/mixing.transcript.html.md#mixing.transcript.remap_time_after_cuts)(t, cuts)                     | Map `t` from the original timeline onto the post-cut timeline.                                                                                                                          |
| [`extract_audio`](_autosummary/mixing.transcript.html.md#mixing.transcript.extract_audio)(input_path, output_path, \*[, ...])  | Extract a mono mp3 from `input_path` (suitable for STT).                                                                                                                                |
| [`apply_keeps`](_autosummary/mixing.transcript.html.md#mixing.transcript.apply_keeps)(input_path, output_path, keeps, \*)    | Re-encode `input_path` keeping only the listed time ranges.                                                                                                                             |
| [`srt_for_media`](_autosummary/mixing.transcript.html.md#mixing.transcript.srt_for_media)(media, \*[, srt_path, reuse, ...])   | Return `(srt_text, srt_path)` for `media`, transcribing if needed.                                                                                                                      |
| [`remove_fillers`](_autosummary/mixing.transcript.html.md#mixing.transcript.remove_fillers)(input_media, output_dir, \*[, ...]) | End-to-end filler removal.                                                                                                                                                              |
| [`align_words`](_autosummary/mixing.transcript.html.md#mixing.transcript.align_words)(reference, heard, \*[, bounds, ...])   | Time the `reference` tokens (what was meant to be said) by a recogniser's `heard` words of the same audio.                                                                              |
| [`normalize_word`](_autosummary/mixing.transcript.html.md#mixing.transcript.normalize_word)(text)                               | The form two words are matched by: [`tokens_of()`](_autosummary/mixing.transcript.html.md#mixing.transcript.tokens_of) the case-folded `text`, typographic apostrophes made straight, joined by single spaces. |
| [`tokens_of`](_autosummary/mixing.transcript.html.md#mixing.transcript.tokens_of)(text)                                    | The words of `text` as written: punctuation dropped, an apostrophe (straight or typographic) inside a word kept, case kept.                                                             |

### Classes

| [`FillerRemovalResult`](_autosummary/mixing.transcript.html.md#mixing.transcript.FillerRemovalResult)(cleaned_media, ...[, ...])   | Paths and computed ranges produced by [`remove_fillers()`](_autosummary/mixing.transcript.html.md#mixing.transcript.remove_fillers).   |
|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| [`AlignedWords`](_autosummary/mixing.transcript.html.md#mixing.transcript.AlignedWords)(words, matched, total[, anchors])   | [`align_words()`](_autosummary/mixing.transcript.html.md#mixing.transcript.align_words)'s result.                                   |

### *class* mixing.transcript.AlignedWords(words, matched, total, anchors=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

[`align_words()`](_autosummary/mixing.transcript.html.md#mixing.transcript.align_words)’s result.

`words` are the reference tokens timed, in reference order with
non-decreasing starts; `matched` of the `total` (every reference token,
those that normalize to nothing included) were anchored by a heard word
(the rest interpolated); `anchors` maps a reference index to the index,
in the heard list as given, of the word that anchored it.

#### *property* coverage *: [float](https://docs.python.org/3/builtins/functions.html#float)*

The share of reference tokens anchored by a heard word, 0..1.

### *class* mixing.transcript.FillerRemovalResult(cleaned_media, transcript_md, transcript_srt, cleaned_md, cleaned_srt, scribe_json, cuts_json, keeps_json, duration, cuts=list(), keeps=list())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Paths and computed ranges produced by [`remove_fillers()`](_autosummary/mixing.transcript.html.md#mixing.transcript.remove_fillers).

### mixing.transcript.align_words(reference, heard, \*, bounds=None, normalize=<function normalize_word>, split=<function tokens_of>)

Time the `reference` tokens (what was meant to be said) by a
recogniser’s `heard` words of the same audio.

`bounds` (`(start, end)` of the audio) time the ends when no anchor
does; without it the first and last heard words do. `normalize` is the
matching key (default [`normalize_word()`](_autosummary/mixing.transcript.html.md#mixing.transcript.normalize_word): case-folded, punctuation
dropped); pass your own for a language with elisions or a phonetic key.
`split` cuts a heard word into tokens like the reference’s (default
[`tokens_of()`](_autosummary/mixing.transcript.html.md#mixing.transcript.tokens_of); `None` keeps each heard word whole). Heard words must
come in time order (overlaps are fine); times must be finite.

The walk is `difflib`’s, roughly quadratic: about 0.2 s for 5,000 words,
4 s for 20,000; align long recordings by section.

```pycon
>>> heard = [("i", 0.0, 0.1), ("did", 0.1, 0.3), ("ask", 0.6, 0.9)]
>>> aligned = align_words(["I", "did", "NOT", "ask"], heard)
>>> aligned.words
[('I', 0.0, 0.1), ('did', 0.1, 0.3), ('NOT', 0.3, 0.6), ('ask', 0.6, 0.9)]
>>> aligned.matched, aligned.total, aligned.anchors
(3, 4, {0: 0, 1: 1, 3: 2})
```

Scribe’s word list works as is (spacing and audio events are skipped, and
`anchors` index the list as given):

```pycon
>>> scribe = [{"text": "Hi", "start": 0.0, "end": 0.2, "type": "word"},
...           {"text": " ", "start": 0.2, "end": 0.3, "type": "spacing"},
...           {"text": "there.", "start": 0.3, "end": 0.6, "type": "word"}]
>>> align_words(["hi", "there"], scribe).anchors
{0: 0, 1: 2}
```

* **Return type:**
  [`AlignedWords`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.AlignedWords)

### mixing.transcript.apply_keeps(input_path, output_path, keeps, `*`, video_codec='libx264', audio_codec='aac', crf=20, preset='medium', audio_bitrate='160k', faststart=True, overwrite=True, ffmpeg=None, timeout=None)

Re-encode `input_path` keeping only the listed time ranges.

* **Parameters:**
  * **input_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input audio/video file.
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output file (extension picks the container).
  * **keeps** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – `[{"start": float, "end": float}, ...]` time ranges in seconds.
  * **audio_bitrate** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Re-encode
    knobs forwarded to ffmpeg.
  * **faststart** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Add `-movflags +faststart` (mp4 web-streaming).
  * **overwrite** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Replace an existing output; `False` refuses one with a
    `FileExistsError`.
  * **ffmpeg** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – As in the module docstring.
  * **timeout** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]) – As in the module docstring.
* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)
* **Returns:**
  The output path.

### mixing.transcript.build_cuts(words, `*`, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}), absorb_trailing_space=True, merge_gap=0.08)

Compute time ranges to REMOVE.

* **Parameters:**
  * **words** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Scribe `words` array.
  * **fillers** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default filler set.
  * **audio_events** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default audio-event set.
  * **absorb_trailing_space** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Extend each cut to the end of the trailing
    `"spacing"` token, which avoids leaving a stranded pause.
  * **merge_gap** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Merge adjacent cuts when their gap is below this many seconds.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]
* **Returns:**
  List of `{"start": float, "end": float, "label": str}` dicts,
  sorted by start time and non-overlapping.

### mixing.transcript.default_cache_dir()

Default on-disk cache for Scribe responses.

Honors `$MIXING_TRANSCRIPT_CACHE_DIR`, then `$XDG_CACHE_HOME`,
then `~/.cache/`. Final segment is always `mixing/transcript`.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### mixing.transcript.extract_audio(input_path, output_path, `*`, sample_rate=16000, channels=1, bitrate='96k', overwrite=True, ffmpeg=None, timeout=None)

Extract a mono mp3 from `input_path` (suitable for STT).

Returns the output path. `ffmpeg` and `timeout` as in the module docstring.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### mixing.transcript.fmt_srt_time(seconds)

Format a time in seconds as an SRT timestamp `HH:MM:SS,mmm`.

Milliseconds are *rounded* (not truncated), with carry handled correctly,
and negative inputs clamp to zero.

```pycon
>>> seconds_to_srt_time(2592.187)
'00:43:12,187'
>>> seconds_to_srt_time(1.5)
'00:00:01,500'
>>> seconds_to_srt_time(-3)
'00:00:00,000'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.transcript.is_filler(item, `*`, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}))

Return `True` if `item` is a filler word or a removable audio event.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### mixing.transcript.keeps_from_cuts(cuts, duration)

Return ranges to KEEP given the cut ranges and total duration.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### mixing.transcript.normalize_token(text)

Lowercase and strip non-alpha so `"Uh,"` -> `"uh"`.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.transcript.normalize_word(text)

The form two words are matched by: [`tokens_of()`](_autosummary/mixing.transcript.html.md#mixing.transcript.tokens_of) the case-folded
`text`, typographic apostrophes made straight, joined by single spaces.

```pycon
>>> normalize_word(" It’s,")
"it's"
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.transcript.remap_time_after_cuts(t, cuts)

Map `t` from the original timeline onto the post-cut timeline.

If `t` falls inside a cut, snaps to the moment that cut would have
started in the post-cut timeline.

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### mixing.transcript.remove_fillers(input_media, output_dir, `*`, output_media=None, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}), api_key=None, scribe_kwargs=None, apply_keeps_kwargs=None, extract_audio_kwargs=None, keep_intermediate=True, scribe_data=None)

End-to-end filler removal.

* **Parameters:**
  * **input_media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Video or audio file to clean.
  * **output_dir** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Directory to write transcripts and intermediate files into.
    Created if missing.
  * **output_media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Output cleaned media path. Defaults to
    `output_dir / f"{stem}.cleaned.mp4"`.
  * **audio_events** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default filler / event sets.
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – ElevenLabs API key (else env `ELEVENLABS_API_KEY` or `ELEVEN_API_KEY`).
  * **scribe_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to [`transcribe()`](_autosummary/mixing.transcript.html.md#mixing.transcript.transcribe).
  * **apply_keeps_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to [`apply_keeps()`](_autosummary/mixing.transcript.html.md#mixing.transcript.apply_keeps).
  * **extract_audio_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to [`extract_audio()`](_autosummary/mixing.transcript.html.md#mixing.transcript.extract_audio)
    (`ffmpeg=`, `timeout=`, …).
  * **keep_intermediate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If `False`, delete the extracted audio file.
  * **scribe_data** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – If provided, skip the network call and use this dict
    (must match Scribe’s response shape). Useful for tests / replays.
* **Return type:**
  [`FillerRemovalResult`](_autosummary/mixing.transcript.pipeline.html.md#mixing.transcript.pipeline.FillerRemovalResult)
* **Returns:**
  A [`FillerRemovalResult`](_autosummary/mixing.transcript.html.md#mixing.transcript.FillerRemovalResult) with file paths and the computed
  cut/keep ranges.

### mixing.transcript.srt_for_media(media, `*`, srt_path=None, reuse=True, refresh=False, cache=True, max_chars=80, \*\*transcribe_kwargs)

Return `(srt_text, srt_path)` for `media`, transcribing if needed.

* **Parameters:**
  * **media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Audio or video file (Scribe extracts audio from video).
  * **srt_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Where the SRT lives/should be written. Defaults to the media
    path with an `.srt` suffix.
  * **reuse** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` (default) and the SRT already exists, read and
    return it without re-transcribing.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Force re-transcription even if the SRT exists (overwrites it).
  * **cache** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Pass-through to [`mixing.transcript.transcribe()`](_autosummary/mixing.transcript.html.md#mixing.transcript.transcribe)’s on-disk
    response cache.
  * **max_chars** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Max characters per SRT cue when generating.
  * **transcribe_kwargs** – Extra args forwarded to `transcribe` (e.g.
    `language_code`, `diarize`).
* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]
* **Returns:**
  The SRT text and the path it lives at.

### mixing.transcript.tokens_of(text)

The words of `text` as written: punctuation dropped, an apostrophe
(straight or typographic) inside a word kept, case kept. What a line’s
authored tokens are.

```pycon
>>> tokens_of("Hello, there — it’s ME!")
['Hello', 'there', 'it’s', 'ME']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### mixing.transcript.transcribe(audio, `*`, api_key=None, model_id='scribe_v1', timestamps_granularity='word', tag_audio_events=True, diarize=False, language_code=None, extra_fields=None, timeout=600.0, cache=False, refresh=False)

Transcribe `audio` with ElevenLabs Scribe.

* **Parameters:**
  * **audio** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)]) – Path to an audio/video file, or raw bytes.
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Scribe model id (currently `scribe_v1`).
  * **timestamps_granularity** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – `"word"` (default), `"character"`, or `"none"`.
  * **tag_audio_events** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to surface `(laughs)` / `(coughs)` etc.
  * **diarize** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Speaker diarization on/off.
  * **language_code** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional BCP-47 hint to skip language detection.
  * **extra_fields** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Additional multipart fields to send (forward compatible).
  * **timeout** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Total request timeout in seconds.
  * **cache** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – `False` (default) → no cache. `True` → use
    [`default_cache_dir()`](_autosummary/mixing.transcript.html.md#mixing.transcript.default_cache_dir). A path → use that directory.
    The cache key is the SHA-256 of the audio bytes plus all
    request parameters that affect the response.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` and `cache` is enabled, force a re-call
    and overwrite the cached entry. Useful for invalidating
    stale entries when Scribe upgrades its model.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  The raw JSON response from ElevenLabs (a dict). When
  `timestamps_granularity="word"` (default), the response contains
  a `"words"` list where each entry has at minimum
  `{"text", "start", "end", "type", "confidence"}`. Non-word
  events (`type != "word"`) include `(laughs)` etc. when
  `tag_audio_events=True`.
* **Raises:**
  * [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – No API key supplied and `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) unset.
  * [**HTTPError**](https://docs.python.org/3/library/urllib.error.html#urllib.error.HTTPError) – Request failed (4xx/5xx).

### mixing.transcript.words_to_prose(words, `*`, paragraph_pause=1.2, drop_fillers=False, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}))

Render a Scribe word list as plain prose, with paragraph breaks on long pauses.

* **Parameters:**
  * **words** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Scribe `words` array.
  * **paragraph_pause** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Insert a blank line when the gap between two
    consecutive non-filler words exceeds this many seconds.
  * **drop_fillers** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If `True`, omit filler words and removable audio events.
  * **audio_events** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default filler / event sets.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.transcript.words_to_srt(words, `*`, max_chars=80, sentence_endings='.?!')

Render an SRT from a Scribe word list (no filler removal, no remapping).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.transcript.words_to_srt_remapped(words, cuts, `*`, max_chars=80, sentence_endings='.?!', drop_fillers=True, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}))

SRT aligned to a post-cut timeline.

Each word’s timestamp is shifted earlier by the cumulative duration
of all cuts that ended before it, so the resulting SRT drops in over
the cleaned media.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Modules

| [`align`](_autosummary/mixing.transcript.align.html.md#module-mixing.transcript.align)       | Time authored words by a recogniser's timed words of the same audio.   |
|---------------------------------------------------------------------------------------------|------------------------------------------------------------------------|
| [`fillers`](_autosummary/mixing.transcript.fillers.html.md#module-mixing.transcript.fillers)   | Filler-word detection over Scribe-shaped word lists.                   |
| [`formats`](_autosummary/mixing.transcript.formats.html.md#module-mixing.transcript.formats)   | Transcript output formats: SRT, plain prose, time remapping.           |
| [`media`](_autosummary/mixing.transcript.media.html.md#module-mixing.transcript.media)       | ffmpeg-backed audio extraction and timeline-cut application.           |
| [`persist`](_autosummary/mixing.transcript.persist.html.md#module-mixing.transcript.persist)   | Reuse-or-create the SRT that lives next to a media file.               |
| [`pipeline`](_autosummary/mixing.transcript.pipeline.html.md#module-mixing.transcript.pipeline) | High-level filler-removal pipeline.                                    |
| [`scribe`](_autosummary/mixing.transcript.scribe.html.md#module-mixing.transcript.scribe)     | ElevenLabs Scribe (speech-to-text) HTTP client.                        |


# _autosummary/mixing.transcript.align.html.md

# mixing.transcript.align

Time authored words by a recogniser’s timed words of the same audio.

A script, a cue sheet or a line of dialogue says *what* was meant to be said; a
transcriber (ElevenLabs Scribe, Whisper, …) says *when* each word it heard was
said. [`align_words()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.align_words) walks the two in order ([`difflib.SequenceMatcher`](https://docs.python.org/3/library/difflib.html#difflib.SequenceMatcher))
and gives every authored token a time:

- a token a heard word matches (same [`normalize_word()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.normalize_word) form) takes that
  word’s times;
- a run heard differently (`friend` heard as `fred`) is spread over the
  misheard words’ span;
- a run not heard at all is spread over the gap to the next anchor;

spreading in proportion to token length, so every token gets a plausible slot,
and the result says how many were actually anchored (`matched` / `total`,
`coverage`) and by which heard word (`anchors`).

Heard words are split into tokens the way the reference is (`split=`,
default [`tokens_of()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.tokens_of)), so a heard `"twenty-five"` or `"U.S."` matches
the script’s `twenty`, `five` / `U`, `S`: each piece takes its share of
the word’s span, and anchors the word’s own index.

Stdlib only. Heard words may be `(text, start, end)` triples or mappings
(Scribe’s `text`/`start`/`end`/`type`, or Whisper’s `word`); Scribe’s
`spacing` and `audio_event` entries are skipped.

```pycon
>>> heard = [("i", 0.0, 0.1), ("did", 0.1, 0.3), ("ask", 0.6, 0.9)]
>>> align_words(["I", "did", "NOT", "ask"], heard).words
[('I', 0.0, 0.1), ('did', 0.1, 0.3), ('NOT', 0.3, 0.6), ('ask', 0.6, 0.9)]
```

### Module Attributes

| [`WordTiming`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.WordTiming)       | `(text, start_s, end_s)`.                                                                                                                                         |
|-------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`HeardWord`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.HeardWord)        | a [`WordTiming`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.WordTiming), or a mapping with `text` (or `word`), `start`, `end` (and optionally `type`, as in Scribe's list). |
| [`APOSTROPHES`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.APOSTROPHES)      | Apostrophes kept inside a word (straight and typographic).                                                                                                        |
| [`TOKEN_PATTERN`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.TOKEN_PATTERN)    | letters and digits, an apostrophe inside a word kept.                                                                                                             |
| [`SPOKEN_WORD_TYPE`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.SPOKEN_WORD_TYPE) | The Scribe word `type` that is speech (`spacing`/`audio_event` are not).                                                                                          |
| [`TEXT_KEYS`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.TEXT_KEYS)        | Keys a heard-word mapping may carry its text under (Scribe, Whisper).                                                                                             |
| [`TIME_DECIMALS`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.TIME_DECIMALS)    | Decimals kept on spread (interpolated) times, so sums do not drift visibly.                                                                                       |

### Functions

| [`align_words`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.align_words)(reference, heard, \*[, bounds, ...])   | Time the `reference` tokens (what was meant to be said) by a recogniser's `heard` words of the same audio.                                                                              |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`normalize_word`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.normalize_word)(text)                               | The form two words are matched by: [`tokens_of()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.tokens_of) the case-folded `text`, typographic apostrophes made straight, joined by single spaces. |
| [`tokens_of`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.tokens_of)(text)                                    | The words of `text` as written: punctuation dropped, an apostrophe (straight or typographic) inside a word kept, case kept.                                                             |

### Classes

| [`AlignedWords`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.AlignedWords)(words, matched, total[, anchors])   | [`align_words()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.align_words)'s result.   |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|

### mixing.transcript.align.APOSTROPHES *= "'’"*

Apostrophes kept inside a word (straight and typographic).

### *class* mixing.transcript.align.AlignedWords(words, matched, total, anchors=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

[`align_words()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.align_words)’s result.

`words` are the reference tokens timed, in reference order with
non-decreasing starts; `matched` of the `total` (every reference token,
those that normalize to nothing included) were anchored by a heard word
(the rest interpolated); `anchors` maps a reference index to the index,
in the heard list as given, of the word that anchored it.

#### *property* coverage *: [float](https://docs.python.org/3/builtins/functions.html#float)*

The share of reference tokens anchored by a heard word, 0..1.

### mixing.transcript.align.HeardWord

a [`WordTiming`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.WordTiming), or a mapping with `text` (or
`word`), `start`, `end` (and optionally `type`, as in Scribe’s list).

* **Type:**
  A recogniser’s word

alias of [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)] | [`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)

### mixing.transcript.align.SPOKEN_WORD_TYPE *= 'word'*

The Scribe word `type` that is speech (`spacing`/`audio_event` are not).

### mixing.transcript.align.TEXT_KEYS *= ('text', 'word')*

Keys a heard-word mapping may carry its text under (Scribe, Whisper).

### mixing.transcript.align.TIME_DECIMALS *= 6*

Decimals kept on spread (interpolated) times, so sums do not drift visibly.

### mixing.transcript.align.TOKEN_PATTERN *= re.compile("[^\\\\W_]+(?:['’][^\\\\W_]+)\*")*

letters and digits, an apostrophe inside a word kept.

* **Type:**
  A word as written

### mixing.transcript.align.WordTiming

`(text, start_s, end_s)`.

* **Type:**
  One timed word

alias of [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### mixing.transcript.align.align_words(reference, heard, \*, bounds=None, normalize=<function normalize_word>, split=<function tokens_of>)

Time the `reference` tokens (what was meant to be said) by a
recogniser’s `heard` words of the same audio.

`bounds` (`(start, end)` of the audio) time the ends when no anchor
does; without it the first and last heard words do. `normalize` is the
matching key (default [`normalize_word()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.normalize_word): case-folded, punctuation
dropped); pass your own for a language with elisions or a phonetic key.
`split` cuts a heard word into tokens like the reference’s (default
[`tokens_of()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.tokens_of); `None` keeps each heard word whole). Heard words must
come in time order (overlaps are fine); times must be finite.

The walk is `difflib`’s, roughly quadratic: about 0.2 s for 5,000 words,
4 s for 20,000; align long recordings by section.

```pycon
>>> heard = [("i", 0.0, 0.1), ("did", 0.1, 0.3), ("ask", 0.6, 0.9)]
>>> aligned = align_words(["I", "did", "NOT", "ask"], heard)
>>> aligned.words
[('I', 0.0, 0.1), ('did', 0.1, 0.3), ('NOT', 0.3, 0.6), ('ask', 0.6, 0.9)]
>>> aligned.matched, aligned.total, aligned.anchors
(3, 4, {0: 0, 1: 1, 3: 2})
```

Scribe’s word list works as is (spacing and audio events are skipped, and
`anchors` index the list as given):

```pycon
>>> scribe = [{"text": "Hi", "start": 0.0, "end": 0.2, "type": "word"},
...           {"text": " ", "start": 0.2, "end": 0.3, "type": "spacing"},
...           {"text": "there.", "start": 0.3, "end": 0.6, "type": "word"}]
>>> align_words(["hi", "there"], scribe).anchors
{0: 0, 1: 2}
```

* **Return type:**
  [`AlignedWords`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.AlignedWords)

### mixing.transcript.align.normalize_word(text)

The form two words are matched by: [`tokens_of()`](_autosummary/mixing.transcript.align.html.md#mixing.transcript.align.tokens_of) the case-folded
`text`, typographic apostrophes made straight, joined by single spaces.

```pycon
>>> normalize_word(" It’s,")
"it's"
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.transcript.align.tokens_of(text)

The words of `text` as written: punctuation dropped, an apostrophe
(straight or typographic) inside a word kept, case kept. What a line’s
authored tokens are.

```pycon
>>> tokens_of("Hello, there — it’s ME!")
['Hello', 'there', 'it’s', 'ME']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]


# _autosummary/mixing.transcript.fillers.html.md

# mixing.transcript.fillers

Filler-word detection over Scribe-shaped word lists.

A “word list” here is the `words` array in the ElevenLabs Scribe JSON
response — each entry has `text`, `start`, `end`, and `type`
(one of `"word"`, `"spacing"`, `"audio_event"`).

The two main outputs are:

- [`build_cuts()`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.build_cuts): time ranges to REMOVE (fillers + optional audio events).
- [`keeps_from_cuts()`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.keeps_from_cuts): complementary KEEP ranges, suitable for ffmpeg.

### Module Attributes

| [`DEFAULT_FILLER_TOKENS`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.DEFAULT_FILLER_TOKENS)       | Default filler tokens (lowercased, alpha-only, see [`normalize_token()`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.normalize_token)).   |
|------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| [`DEFAULT_AUDIO_EVENTS_TO_CUT`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.DEFAULT_AUDIO_EVENTS_TO_CUT) | Default audio-event tags to remove.                                                                                       |

### Functions

| [`build_cuts`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.build_cuts)(words, \*[, fillers, ...])        | Compute time ranges to REMOVE.                                       |
|-----------------------------------------------------------------------------------------------|----------------------------------------------------------------------|
| [`is_filler`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.is_filler)(item, \*[, fillers, audio_events]) | Return `True` if `item` is a filler word or a removable audio event. |
| [`keeps_from_cuts`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.keeps_from_cuts)(cuts, duration)              | Return ranges to KEEP given the cut ranges and total duration.       |
| [`normalize_token`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.normalize_token)(text)                        | Lowercase and strip non-alpha so `"Uh,"` -> `"uh"`.                  |

### mixing.transcript.fillers.DEFAULT_AUDIO_EVENTS_TO_CUT *: [frozenset](https://docs.python.org/3/builtins/stdtypes.html#frozenset)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]* *= frozenset({'(coughs)'})*

Default audio-event tags to remove. `(laughs)` is intentionally kept.

### mixing.transcript.fillers.DEFAULT_FILLER_TOKENS *: [frozenset](https://docs.python.org/3/builtins/stdtypes.html#frozenset)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]* *= frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'})*

Default filler tokens (lowercased, alpha-only, see [`normalize_token()`](_autosummary/mixing.transcript.fillers.html.md#mixing.transcript.fillers.normalize_token)).

### mixing.transcript.fillers.build_cuts(words, `*`, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}), absorb_trailing_space=True, merge_gap=0.08)

Compute time ranges to REMOVE.

* **Parameters:**
  * **words** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Scribe `words` array.
  * **fillers** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default filler set.
  * **audio_events** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default audio-event set.
  * **absorb_trailing_space** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Extend each cut to the end of the trailing
    `"spacing"` token, which avoids leaving a stranded pause.
  * **merge_gap** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Merge adjacent cuts when their gap is below this many seconds.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]
* **Returns:**
  List of `{"start": float, "end": float, "label": str}` dicts,
  sorted by start time and non-overlapping.

### mixing.transcript.fillers.is_filler(item, `*`, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}))

Return `True` if `item` is a filler word or a removable audio event.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### mixing.transcript.fillers.keeps_from_cuts(cuts, duration)

Return ranges to KEEP given the cut ranges and total duration.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### mixing.transcript.fillers.normalize_token(text)

Lowercase and strip non-alpha so `"Uh,"` -> `"uh"`.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/mixing.transcript.formats.html.md

# mixing.transcript.formats

Transcript output formats: SRT, plain prose, time remapping.

### Functions

| [`remap_time_after_cuts`](_autosummary/mixing.transcript.formats.html.md#mixing.transcript.formats.remap_time_after_cuts)(t, cuts)                    | Map `t` from the original timeline onto the post-cut timeline.                  |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`words_to_prose`](_autosummary/mixing.transcript.formats.html.md#mixing.transcript.formats.words_to_prose)(words, \*[, paragraph_pause, ...]) | Render a Scribe word list as plain prose, with paragraph breaks on long pauses. |
| [`words_to_srt`](_autosummary/mixing.transcript.formats.html.md#mixing.transcript.formats.words_to_srt)(words, \*[, max_chars, ...])         | Render an SRT from a Scribe word list (no filler removal, no remapping).        |
| [`words_to_srt_remapped`](_autosummary/mixing.transcript.formats.html.md#mixing.transcript.formats.words_to_srt_remapped)(words, cuts, \*[, ...])     | SRT aligned to a post-cut timeline.                                             |

### mixing.transcript.formats.remap_time_after_cuts(t, cuts)

Map `t` from the original timeline onto the post-cut timeline.

If `t` falls inside a cut, snaps to the moment that cut would have
started in the post-cut timeline.

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### mixing.transcript.formats.words_to_prose(words, `*`, paragraph_pause=1.2, drop_fillers=False, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}))

Render a Scribe word list as plain prose, with paragraph breaks on long pauses.

* **Parameters:**
  * **words** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Scribe `words` array.
  * **paragraph_pause** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Insert a blank line when the gap between two
    consecutive non-filler words exceeds this many seconds.
  * **drop_fillers** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If `True`, omit filler words and removable audio events.
  * **audio_events** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default filler / event sets.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.transcript.formats.words_to_srt(words, `*`, max_chars=80, sentence_endings='.?!')

Render an SRT from a Scribe word list (no filler removal, no remapping).

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.transcript.formats.words_to_srt_remapped(words, cuts, `*`, max_chars=80, sentence_endings='.?!', drop_fillers=True, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}))

SRT aligned to a post-cut timeline.

Each word’s timestamp is shifted earlier by the cumulative duration
of all cuts that ended before it, so the resulting SRT drops in over
the cleaned media.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/mixing.transcript.media.html.md

# mixing.transcript.media

ffmpeg-backed audio extraction and timeline-cut application.

These functions run one ffmpeg each, through [`mixing.ffmpeg.run_ffmpeg()`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.run_ffmpeg);
they have no Python dependencies beyond the stdlib. Both take `ffmpeg=` (the
executable; default [`mixing.util.ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe), which prefers the ffmpeg on
`PATH`, then a pip-bundled build) and `timeout=` (seconds the
run may take; it is killed, with what it started, and
[`FfmpegTimeout`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegTimeout) raised). A failed run raises
[`FfmpegError`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegError): a `RuntimeError` carrying the tail of
ffmpeg’s message, and a `subprocess.CalledProcessError` (`returncode`,
`stderr`) as before this used the shared runner.

### Functions

| [`apply_keeps`](_autosummary/mixing.transcript.media.html.md#mixing.transcript.media.apply_keeps)(input_path, output_path, keeps, \*)   | Re-encode `input_path` keeping only the listed time ranges.   |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| [`extract_audio`](_autosummary/mixing.transcript.media.html.md#mixing.transcript.media.extract_audio)(input_path, output_path, \*[, ...]) | Extract a mono mp3 from `input_path` (suitable for STT).      |

### mixing.transcript.media.apply_keeps(input_path, output_path, keeps, `*`, video_codec='libx264', audio_codec='aac', crf=20, preset='medium', audio_bitrate='160k', faststart=True, overwrite=True, ffmpeg=None, timeout=None)

Re-encode `input_path` keeping only the listed time ranges.

* **Parameters:**
  * **input_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input audio/video file.
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output file (extension picks the container).
  * **keeps** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – `[{"start": float, "end": float}, ...]` time ranges in seconds.
  * **audio_bitrate** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Re-encode
    knobs forwarded to ffmpeg.
  * **faststart** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Add `-movflags +faststart` (mp4 web-streaming).
  * **overwrite** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Replace an existing output; `False` refuses one with a
    `FileExistsError`.
  * **ffmpeg** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – As in the module docstring.
  * **timeout** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]) – As in the module docstring.
* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)
* **Returns:**
  The output path.

### mixing.transcript.media.extract_audio(input_path, output_path, `*`, sample_rate=16000, channels=1, bitrate='96k', overwrite=True, ffmpeg=None, timeout=None)

Extract a mono mp3 from `input_path` (suitable for STT).

Returns the output path. `ffmpeg` and `timeout` as in the module docstring.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)


# _autosummary/mixing.transcript.persist.html.md

# mixing.transcript.persist

Reuse-or-create the SRT that lives next to a media file.

Encodes the “transcribe once, persist, reuse” rule: the SRT lives alongside
the media (same folder, same basename, `.srt`). If it already exists it is
returned untouched — re-transcribing costs API credits and the file may have
been hand-corrected. Otherwise it is generated via ElevenLabs Scribe (whose
raw response is itself cached on disk) and written next to the media.

### Functions

| [`srt_for_media`](_autosummary/mixing.transcript.persist.html.md#mixing.transcript.persist.srt_for_media)(media, \*[, srt_path, reuse, ...])   | Return `(srt_text, srt_path)` for `media`, transcribing if needed.   |
|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------|

### mixing.transcript.persist.srt_for_media(media, `*`, srt_path=None, reuse=True, refresh=False, cache=True, max_chars=80, \*\*transcribe_kwargs)

Return `(srt_text, srt_path)` for `media`, transcribing if needed.

* **Parameters:**
  * **media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Audio or video file (Scribe extracts audio from video).
  * **srt_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Where the SRT lives/should be written. Defaults to the media
    path with an `.srt` suffix.
  * **reuse** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` (default) and the SRT already exists, read and
    return it without re-transcribing.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Force re-transcription even if the SRT exists (overwrites it).
  * **cache** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Pass-through to [`mixing.transcript.transcribe()`](_autosummary/mixing.transcript.html.md#mixing.transcript.transcribe)’s on-disk
    response cache.
  * **max_chars** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Max characters per SRT cue when generating.
  * **transcribe_kwargs** – Extra args forwarded to `transcribe` (e.g.
    `language_code`, `diarize`).
* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]
* **Returns:**
  The SRT text and the path it lives at.


# _autosummary/mixing.transcript.pipeline.html.md

# mixing.transcript.pipeline

High-level filler-removal pipeline.

Orchestrates: extract audio -> Scribe transcribe -> filler detection ->
ffmpeg cut -> write transcript outputs.

### Functions

| [`remove_fillers`](_autosummary/mixing.transcript.pipeline.html.md#mixing.transcript.pipeline.remove_fillers)(input_media, output_dir, \*[, ...])   | End-to-end filler removal.   |
|-------------------------------------------------------------------------------------------------------|------------------------------|

### Classes

| [`FillerRemovalResult`](_autosummary/mixing.transcript.pipeline.html.md#mixing.transcript.pipeline.FillerRemovalResult)(cleaned_media, ...[, ...])   | Paths and computed ranges produced by [`remove_fillers()`](_autosummary/mixing.transcript.pipeline.html.md#mixing.transcript.pipeline.remove_fillers).   |
|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|

### *class* mixing.transcript.pipeline.FillerRemovalResult(cleaned_media, transcript_md, transcript_srt, cleaned_md, cleaned_srt, scribe_json, cuts_json, keeps_json, duration, cuts=list(), keeps=list())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Paths and computed ranges produced by [`remove_fillers()`](_autosummary/mixing.transcript.pipeline.html.md#mixing.transcript.pipeline.remove_fillers).

### mixing.transcript.pipeline.remove_fillers(input_media, output_dir, `*`, output_media=None, fillers=frozenset({'ah', 'eh', 'er', 'erm', 'hmm', 'mhm', 'mm', 'mmm', 'uh', 'uhh', 'uhm', 'um', 'umm'}), audio_events=frozenset({'(coughs)'}), api_key=None, scribe_kwargs=None, apply_keeps_kwargs=None, extract_audio_kwargs=None, keep_intermediate=True, scribe_data=None)

End-to-end filler removal.

* **Parameters:**
  * **input_media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Video or audio file to clean.
  * **output_dir** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Directory to write transcripts and intermediate files into.
    Created if missing.
  * **output_media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Output cleaned media path. Defaults to
    `output_dir / f"{stem}.cleaned.mp4"`.
  * **audio_events** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Override the default filler / event sets.
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – ElevenLabs API key (else env `ELEVENLABS_API_KEY` or `ELEVEN_API_KEY`).
  * **scribe_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to `transcribe()`.
  * **apply_keeps_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to `apply_keeps()`.
  * **extract_audio_kwargs** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`object`](https://docs.python.org/3/builtins/functions.html#object)]]) – Extra kwargs forwarded to `extract_audio()`
    (`ffmpeg=`, `timeout=`, …).
  * **keep_intermediate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If `False`, delete the extracted audio file.
  * **scribe_data** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – If provided, skip the network call and use this dict
    (must match Scribe’s response shape). Useful for tests / replays.
* **Return type:**
  [`FillerRemovalResult`](_autosummary/mixing.transcript.pipeline.html.md#mixing.transcript.pipeline.FillerRemovalResult)
* **Returns:**
  A [`FillerRemovalResult`](_autosummary/mixing.transcript.pipeline.html.md#mixing.transcript.pipeline.FillerRemovalResult) with file paths and the computed
  cut/keep ranges.


# _autosummary/mixing.transcript.scribe.html.md

# mixing.transcript.scribe

ElevenLabs Scribe (speech-to-text) HTTP client.

Stdlib-only — no `requests` or `elevenlabs` SDK dependency, so this
module adds nothing to the project’s required deps. Returns the raw
JSON response which includes word-level timestamps (with per-word
`confidence`) when `timestamps_granularity="word"` (the default).

Optional on-disk cache: pass `cache=True` (default location) or
`cache=<path>` to skip a re-call when the same audio + params have
been transcribed before.

### Functions

| [`default_cache_dir`](_autosummary/mixing.transcript.scribe.html.md#mixing.transcript.scribe.default_cache_dir)()                             | Default on-disk cache for Scribe responses.   |
|--------------------------------------------------------------------------------------------------|-----------------------------------------------|
| [`transcribe`](_autosummary/mixing.transcript.scribe.html.md#mixing.transcript.scribe.transcribe)(audio, \*[, api_key, model_id, ...]) | Transcribe `audio` with ElevenLabs Scribe.    |

### mixing.transcript.scribe.default_cache_dir()

Default on-disk cache for Scribe responses.

Honors `$MIXING_TRANSCRIPT_CACHE_DIR`, then `$XDG_CACHE_HOME`,
then `~/.cache/`. Final segment is always `mixing/transcript`.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### mixing.transcript.scribe.transcribe(audio, `*`, api_key=None, model_id='scribe_v1', timestamps_granularity='word', tag_audio_events=True, diarize=False, language_code=None, extra_fields=None, timeout=600.0, cache=False, refresh=False)

Transcribe `audio` with ElevenLabs Scribe.

* **Parameters:**
  * **audio** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)]) – Path to an audio/video file, or raw bytes.
  * **api_key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – API key. Falls back to env var `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`).
  * **model_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Scribe model id (currently `scribe_v1`).
  * **timestamps_granularity** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – `"word"` (default), `"character"`, or `"none"`.
  * **tag_audio_events** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to surface `(laughs)` / `(coughs)` etc.
  * **diarize** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Speaker diarization on/off.
  * **language_code** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional BCP-47 hint to skip language detection.
  * **extra_fields** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Additional multipart fields to send (forward compatible).
  * **timeout** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Total request timeout in seconds.
  * **cache** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – `False` (default) → no cache. `True` → use
    [`default_cache_dir()`](_autosummary/mixing.transcript.scribe.html.md#mixing.transcript.scribe.default_cache_dir). A path → use that directory.
    The cache key is the SHA-256 of the audio bytes plus all
    request parameters that affect the response.
  * **refresh** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When `True` and `cache` is enabled, force a re-call
    and overwrite the cached entry. Useful for invalidating
    stale entries when Scribe upgrades its model.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  The raw JSON response from ElevenLabs (a dict). When
  `timestamps_granularity="word"` (default), the response contains
  a `"words"` list where each entry has at minimum
  `{"text", "start", "end", "type", "confidence"}`. Non-word
  events (`type != "word"`) include `(laughs)` etc. when
  `tag_audio_events=True`.
* **Raises:**
  * [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – No API key supplied and `ELEVENLABS_API_KEY` (or `ELEVEN_API_KEY`) unset.
  * [**HTTPError**](https://docs.python.org/3/library/urllib.error.html#urllib.error.HTTPError) – Request failed (4xx/5xx).


# _autosummary/mixing.util.html.md

# mixing.util

General utilities for mixing video, audio, etc.

### Module Attributes

| [`FFMPEG_ENV_VAR`](_autosummary/mixing.util.html.md#mixing.util.FFMPEG_ENV_VAR)   | Environment variable naming the ffmpeg [`ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe) returns, before any lookup.   |
|-------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------|
| [`PACKAGE_NAME`](_autosummary/mixing.util.html.md#mixing.util.PACKAGE_NAME)     | The distribution whose extras the install hints name.                                                                              |
| [`EXTRAS`](_autosummary/mixing.util.html.md#mixing.util.EXTRAS)           | `{extra: import names it supplies}`, each declared by the same-named extra in `pyproject.toml` (a test holds the two equal).       |

### Functions

| [`copy_to_clipboard`](_autosummary/mixing.util.html.md#mixing.util.copy_to_clipboard)(data)                      | Copy data to system clipboard.                                                                                                                                                            |
|-----------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`db_to_gain`](_autosummary/mixing.util.html.md#mixing.util.db_to_gain)(db)                               | Amplitude gain of `db` decibels: `10 ** (db / 20)`.                                                                                                                                       |
| [`db_to_power`](_autosummary/mixing.util.html.md#mixing.util.db_to_power)(db)                              | Power ratio of `db` decibels: `10 ** (db / 10)`.                                                                                                                                          |
| [`extra_for`](_autosummary/mixing.util.html.md#mixing.util.extra_for)(module)                            | The extra that supplies `module` (or a parent package of it), or `None`.                                                                                                                  |
| [`ffmpeg_exe`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe)()                                 | Resolve an ffmpeg executable: `$MIXING_FFMPEG`, else the one on `PATH`, else the pip-bundled build.                                                                                       |
| [`gain_to_db`](_autosummary/mixing.util.html.md#mixing.util.gain_to_db)(gain)                             | Decibels of an amplitude `gain` (or peak, RMS): `20 log10(gain)`.                                                                                                                         |
| [`get_path_from_clipboard`](_autosummary/mixing.util.html.md#mixing.util.get_path_from_clipboard)()                    | Get file path from clipboard and validate it.                                                                                                                                             |
| [`has_ffmpeg`](_autosummary/mixing.util.html.md#mixing.util.has_ffmpeg)()                                 | Return True if the `ffmpeg` binary is available on `PATH`.                                                                                                                                |
| [`install_hint`](_autosummary/mixing.util.html.md#mixing.util.install_hint)(extra)                          | The pip line that installs `extra`.                                                                                                                                                       |
| [`power_to_db`](_autosummary/mixing.util.html.md#mixing.util.power_to_db)(power)                           | Decibels of a power ratio (a mean square, an energy share): `10 log10`.                                                                                                                   |
| [`require_extra`](_autosummary/mixing.util.html.md#mixing.util.require_extra)(feature, extra, \*[, modules]) | Raise an informative `ImportError` if `extra` is not installed.                                                                                                                           |
| [`require_llm_chat`](_autosummary/mixing.util.html.md#mixing.util.require_llm_chat)(feature, \*, alternative)   | `aix.chat`, the LLM call behind `feature`, or an `ImportError` naming the `llm` extra and the `alternative` that needs no LLM.                                                            |
| [`require_media_extra`](_autosummary/mixing.util.html.md#mixing.util.require_media_extra)(feature, \*[, modules])  | [`require_extra()`](_autosummary/mixing.util.html.md#mixing.util.require_extra) for `media`: the moviepy / opencv / scipy / pydub backends that the base `pip install mixing` (pure modules only) lacks. |
| [`require_ml_extra`](_autosummary/mixing.util.html.md#mixing.util.require_ml_extra)(feature, \*[, modules])     | [`require_extra()`](_autosummary/mixing.util.html.md#mixing.util.require_extra) for `ml` (`torch` / `transformers`).                                                                                     |
| [`require_package`](_autosummary/mixing.util.html.md#mixing.util.require_package)(package_name, \*[, extra])   | Import a package, raising an informative error if not installed.                                                                                                                          |
| [`to_seconds`](_autosummary/mixing.util.html.md#mixing.util.to_seconds)(value, \*, unit, rate)            | Convert time value to seconds based on unit.                                                                                                                                              |

### mixing.util.EXTRAS *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), ...]]* *= {'audio': ('numpy', 'pydub', 'scipy', 'moviepy', 'cv2', 'PIL', 'burns', 'looks', 'soundfile'), 'beats': ('librosa',), 'clipboard': ('pyclip',), 'demucs': ('demucs',), 'gen': ('google.genai',), 'llm': ('aix',), 'loudness': ('numpy', 'scipy'), 'media': ('numpy', 'pydub', 'scipy', 'moviepy', 'cv2', 'PIL', 'burns', 'looks'), 'ml': ('torch', 'transformers'), 'separation': ('torch', 'torchaudio', 'huggingface_hub', 'librosa', 'soundfile', 'einops', 'rotary_embedding_torch', 'yamlargparse', 'tqdm', 'torchinfo', 'joblib'), 'voxy': ('voxy',), 'widget': ('ipywidgets', 'soundfile', 'IPython')}*

`{extra: import names it supplies}`,
each declared by the same-named extra in `pyproject.toml` (a test holds the
two equal). A name may be dotted (`google.genai`: `google` is a shared
namespace). A module in several extras (numpy) maps to the first, so the
broadest install wins; a caller that knows better names its extra
(`require_package("scipy.signal", extra=LOUDNESS_EXTRA)`). `extra_for` /
`install_hint` are public so a caller can map a missing module
(`ImportError.name`) to its install line.

* **Type:**
  The one table of mixing’s extras

### mixing.util.FFMPEG_ENV_VAR *= 'MIXING_FFMPEG'*

Environment variable naming the ffmpeg [`ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe) returns, before any lookup.

### mixing.util.PACKAGE_NAME *= 'mixing'*

The distribution whose extras the install hints name.

### mixing.util.copy_to_clipboard(data)

Copy data to system clipboard.

* **Parameters:**
  **data** ([`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Bytes (for binary data like images) or string to copy
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### mixing.util.db_to_gain(db)

Amplitude gain of `db` decibels: `10 ** (db / 20)`.

```pycon
>>> db_to_gain(-6.0)
0.501...
```

### mixing.util.db_to_power(db)

Power ratio of `db` decibels: `10 ** (db / 10)`.

```pycon
>>> db_to_power(20.0)
100.0
```

### mixing.util.extra_for(module)

The extra that supplies `module` (or a parent package of it), or `None`.

```pycon
>>> extra_for("scipy.signal"), extra_for("librosa"), extra_for("google.genai.types")
('media', 'beats', 'gen')
>>> extra_for("requests"), extra_for("google.protobuf")
(None, None)
```

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### mixing.util.ffmpeg_exe()

Resolve an ffmpeg executable: `$MIXING_FFMPEG`, else the one on `PATH`,
else the pip-bundled build.

`PATH` comes before the bundled binary so that ffmpeg and ffprobe, which
[`mixing.probe`](_autosummary/mixing.probe.html.md#module-mixing.probe) pairs, come from one install wherever a system ffmpeg
exists (the bundled build ships no ffprobe, and builds disagree on codec
priming and on some containers, #136, #145). The fallback is
`imageio-ffmpeg` (which itself honors `IMAGEIO_FFMPEG_EXE`), a moviepy
dependency and so present wherever mixing’s video stack is: this is what lets
subprocess-ffmpeg features work on a machine where only `pip install` ran.

* **Raises:**
  [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – when no ffmpeg executable can be found, naming both
      remedies (installing a system ffmpeg or `imageio-ffmpeg`).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

```pycon
>>> isinstance(ffmpeg_exe(), str)
True
```

### mixing.util.gain_to_db(gain)

Decibels of an amplitude `gain` (or peak, RMS): `20 log10(gain)`.

```pycon
>>> float(gain_to_db(10.0))
20.0
```

### mixing.util.get_path_from_clipboard()

Get file path from clipboard and validate it.

Intelligently extracts file paths from various clipboard contents including:

- Direct file paths
- File paths within error messages or tracebacks
- Quoted paths

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.util.has_ffmpeg()

Return True if the `ffmpeg` binary is available on `PATH`.

Most real video work in `mixing` (concatenation, trim/pad, dimension
normalization, audio replacement) shells out to ffmpeg via moviepy.
Without it, some operations degrade silently — producing wrong-duration
or lower-quality output instead of failing. Callers should check this at
startup and refuse to run rather than emit broken media.

```pycon
>>> isinstance(has_ffmpeg(), bool)
True
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### mixing.util.install_hint(extra)

The pip line that installs `extra`.

```pycon
>>> install_hint("media")
"pip install 'mixing[media]'"
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### mixing.util.power_to_db(power)

Decibels of a power ratio (a mean square, an energy share): `10 log10`.

```pycon
>>> float(power_to_db(100.0))
20.0
```

### mixing.util.require_extra(feature, extra, `*`, modules=None)

Raise an informative `ImportError` if `extra` is not installed.

Checks `modules` (default: every module the extra supplies) without
importing them; the error names the extra’s install line, and its
`name` is the first missing module.

```pycon
>>> require_extra("demo", "ml", modules=("math",))
>>> require_extra("demo", "ml", modules=("no_such_module_xyz",))
Traceback (most recent call last):
  ...
ImportError: demo requires the 'ml' extra ...
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### mixing.util.require_llm_chat(feature, `*`, alternative)

`aix.chat`, the LLM call behind `feature`, or an `ImportError` naming
the `llm` extra and the `alternative` that needs no LLM.

```pycon
>>> require_llm_chat("demo", alternative="segment_fn")
```

### mixing.util.require_media_extra(feature, `*`, modules=('numpy', 'pydub', 'scipy', 'moviepy', 'cv2', 'PIL', 'burns', 'looks'))

[`require_extra()`](_autosummary/mixing.util.html.md#mixing.util.require_extra) for `media`: the moviepy / opencv / scipy / pydub
backends that the base `pip install mixing` (pure modules only) lacks.

```pycon
>>> require_media_extra("demo", modules=("no_such_module_xyz",))
Traceback (most recent call last):
  ...
ImportError: demo requires the 'media' extra ...
```

### mixing.util.require_ml_extra(feature, `*`, modules=('torch', 'transformers'))

[`require_extra()`](_autosummary/mixing.util.html.md#mixing.util.require_extra) for `ml` (`torch` / `transformers`).

### mixing.util.require_package(package_name, `*`, extra=None)

Import a package, raising an informative error if not installed.

The hint names `extra` when given (the extra the caller belongs to: in
`mixing.loudness`, scipy comes from `loudness`, not `media`), else the
extra `EXTRAS` maps `package_name` to, else the package’s own pip line.
The error is a `ModuleNotFoundError` whose `name` is `package_name`,
so a caller can map it to its own install hint. An installed package whose
own imports fail re-raises that error unchanged, rather than claiming the
package is missing: that absent-vs-broken rule is the fleet’s shared one,
`i2.optional.optional_import` (imported here, on first call, so that
`import mixing` does not pay for `i2`).

```pycon
>>> math = require_package('math')
>>> math.pi
3.141592653589793
```

### mixing.util.to_seconds(value, `*`, unit, rate)

Convert time value to seconds based on unit.

* **Parameters:**
  * **value** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Time value to convert
  * **unit** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'seconds'`, `'frames'`, `'milliseconds'`], [`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'seconds'`, `'samples'`, `'milliseconds'`]]) – Unit of the value (‘seconds’, ‘frames’, ‘milliseconds’, ‘samples’)
  * **rate** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Frame rate (fps) for ‘frames’ or sample rate (Hz) for ‘samples’
* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)
* **Returns:**
  Time in seconds

### Examples

```pycon
>>> to_seconds(10, unit="seconds", rate=24)
10.0
>>> to_seconds(240, unit="frames", rate=24)
10.0
>>> to_seconds(10000, unit="milliseconds", rate=24)
10.0
```


# _autosummary/mixing.demux.html.md

# mixing.demux

A muxed file’s sound as WAV: [`audio_track()`](_autosummary/mixing.demux.html.md#mixing.demux.audio_track).

For the answer a video-to-audio model returns as a video (MMAudio, ThinkSound,
HunyuanVideo-Foley): the first audio stream decoded to PCM WAV at its own rate
and channel count (no resample, no downmix; 16-bit by default, `codec=` for
float), unlike [`mixing.transcript.media.extract_audio()`](_autosummary/mixing.transcript.media.html.md#mixing.transcript.media.extract_audio) (16 kHz mono mp3,
for speech-to-text). One ffmpeg run through [`mixing.ffmpeg.run_ffmpeg()`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.run_ffmpeg)
(`timeout=` kills it, and what it started). Pure stdlib, so importing it
pulls no media library.

```pycon
>>> from mixing.demux import audio_track
>>> wav = audio_track(answer_mp4_bytes)
>>> wav[:4], wav[8:12]
(b'RIFF', b'WAVE')
```

### Module Attributes

| [`DEFAULT_AUDIO_TRACK_CODEC`](_autosummary/mixing.demux.html.md#mixing.demux.DEFAULT_AUDIO_TRACK_CODEC)   | 16-bit PCM (`"pcm_f32le"` keeps a float decoder's samples, aac's say, unquantized, at twice the size).    |
|------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| [`DEFAULT_AUDIO_TRACK_TIMEOUT`](_autosummary/mixing.demux.html.md#mixing.demux.DEFAULT_AUDIO_TRACK_TIMEOUT) | Seconds [`audio_track()`](_autosummary/mixing.demux.html.md#mixing.demux.audio_track) lets ffmpeg run before killing it. |

### Functions

| [`audio_track`](_autosummary/mixing.demux.html.md#mixing.demux.audio_track)(media, \*[, output, codec, ...])   | The first audio stream of `media` as PCM WAV, at its own rate and channels.   |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|

### mixing.demux.DEFAULT_AUDIO_TRACK_CODEC *= 'pcm_s16le'*

16-bit PCM (`"pcm_f32le"` keeps a
float decoder’s samples, aac’s say, unquantized, at twice the size).

* **Type:**
  [`audio_track()`](_autosummary/mixing.demux.html.md#mixing.demux.audio_track)’s WAV sample format

### mixing.demux.DEFAULT_AUDIO_TRACK_TIMEOUT *= 120.0*

Seconds [`audio_track()`](_autosummary/mixing.demux.html.md#mixing.demux.audio_track) lets ffmpeg run before killing it.

### mixing.demux.audio_track(media, `*`, output=None, codec='pcm_s16le', ffmpeg=None, timeout=120.0)

The first audio stream of `media` as PCM WAV, at its own rate and channels.

No resample and no downmix; the samples are quantized to `codec` (16-bit
by default: a 24-bit or float source loses precision there, `"pcm_f32le"`
keeps it). A stream with no samples gives a header-only WAV. ffmpeg writes a file, not a pipe, so the WAV header carries the
final size (a plain RIFF WAV, so a track is limited to 4 GB).

* **Parameters:**
  * **media** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`bytearray`](https://docs.python.org/3/builtins/stdtypes.html#bytearray), [`memoryview`](https://docs.python.org/3/builtins/stdtypes.html#memoryview), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – the container, as bytes or a path, or a URL ffmpeg opens.
  * **output** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`None`](https://docs.python.org/3/builtins/constants.html#None), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`PathLike`](https://docs.python.org/3/library/os.html#os.PathLike)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – the `output` protocol ([`mixing.egress`](_autosummary/mixing.egress.html.md#module-mixing.egress)): `None`
    (default) returns the WAV bytes; a file path writes them there, a
    directory writes `<input stem>.wav` (`audio.wav` for bytes or a
    URL) in it, both returning the `Path`; a callable gets the bytes.
  * **codec** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – the WAV sample format, an ffmpeg PCM encoder
    ([`DEFAULT_AUDIO_TRACK_CODEC`](_autosummary/mixing.demux.html.md#mixing.demux.DEFAULT_AUDIO_TRACK_CODEC)).
  * **ffmpeg** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – the executable (default [`mixing.util.ffmpeg_exe()`](_autosummary/mixing.util.html.md#mixing.util.ffmpeg_exe)).
  * **timeout** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]) – seconds ffmpeg may run before it is killed
    ([`DEFAULT_AUDIO_TRACK_TIMEOUT`](_autosummary/mixing.demux.html.md#mixing.demux.DEFAULT_AUDIO_TRACK_TIMEOUT); `None` for no bound).
* **Raises:**
  * [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – `timeout` is not `None` or a number of seconds > 0
        (checked before anything runs).
  * [**MediaNotFoundError**](_autosummary/mixing.errors.html.md#mixing.errors.MediaNotFoundError) – `media` is a path to no file.
  * [**FfmpegTimeout**](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegTimeout) – ffmpeg ran past `timeout` (a `RuntimeError`).
  * [**RuntimeError**](https://docs.python.org/3/builtins/exceptions.html#RuntimeError) – ffmpeg cannot read it, it has no audio stream, or ffmpeg
        wrote no WAV.


# _autosummary/mixing.ffmpeg.html.md

# mixing.ffmpeg

Run one ffmpeg process with a watchdog: the runner `mixing.decode` and
[`mixing.probe`](_autosummary/mixing.probe.html.md#module-mixing.probe) share.

[`run_ffmpeg()`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.run_ffmpeg) is a context manager around `subprocess.Popen`: ffmpeg’s
stderr goes to a temporary file (a pipe nobody reads fills up and blocks it),
`timeout=` arms a watchdog that kills ffmpeg **and what it started** (a
wrapper script or a Windows shim would otherwise leave the real ffmpeg running,
holding the pipes open) and raises [`FfmpegTimeout`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegTimeout), and any exception in
the block kills it. Pure stdlib, so importing it pulls no media library.

```pycon
>>> from mixing.ffmpeg import run_ffmpeg
>>> with run_ffmpeg([exe, "-i", "talk.mp4"], what="read", timeout=5, check=False) as p:
...     pass
>>> "Duration:" in p.message
True
```

### Functions

| [`run_ffmpeg`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.run_ffmpeg)(cmd, \*, what[, stdin, stdout, ...])   | Run the ffmpeg `cmd` for the block; yield the process.                                                                                     |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|
| [`check_timeout`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.check_timeout)(timeout)                            | `timeout` checked: `None` (or `inf`) for no bound, else seconds > 0.                                                                       |
| [`ignore_closed_stdin`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.ignore_closed_stdin)()                             | Ignore writing to (or closing) the stdin of an ffmpeg that stopped reading: a broken pipe, or `EINVAL` on Windows; its exit code says why. |

### Exceptions

| [`FfmpegError`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegError)(message, \*, returncode, cmd[, ...])   | ffmpeg exited with an error (`run_ffmpeg(check=True)`).   |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------|
| [`FfmpegTimeout`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegTimeout)                                      | ffmpeg ran past its `timeout` and was killed.             |

### *exception* mixing.ffmpeg.FfmpegError(message, `*`, returncode, cmd, stderr=b'')

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError), [`CalledProcessError`](https://docs.python.org/3/library/subprocess.html#subprocess.CalledProcessError)

ffmpeg exited with an error (`run_ffmpeg(check=True)`).

A `RuntimeError` like every ffmpeg failure here, and a
`subprocess.CalledProcessError` (`returncode`, `cmd`, `stderr` as
bytes) for callers written against `subprocess.run(check=True)`.

### *exception* mixing.ffmpeg.FfmpegTimeout

Bases: [`TimeoutError`](https://docs.python.org/3/builtins/exceptions.html#TimeoutError), [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

ffmpeg ran past its `timeout` and was killed.

A `TimeoutError`, and a `RuntimeError` like every other ffmpeg failure
here, so a caller catching either sees it.

### mixing.ffmpeg.check_timeout(timeout)

`timeout` checked: `None` (or `inf`) for no bound, else seconds > 0.

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]

### mixing.ffmpeg.ignore_closed_stdin()

Ignore writing to (or closing) the stdin of an ffmpeg that stopped
reading: a broken pipe, or `EINVAL` on Windows; its exit code says why.

### mixing.ffmpeg.run_ffmpeg(cmd, `*`, what, stdin=-3, stdout=-3, timeout=None, check=True)

Run the ffmpeg `cmd` for the block; yield the process.

Its stderr goes to a temporary file (a pipe nobody reads fills up and
blocks ffmpeg); once it is done the text is `proc.message`. Any
exception in the block (a generator closed early included) kills it. On
the way out its pipes are closed, a broken stdin pipe ignored (ffmpeg
stopped reading: its exit code says why), and it is waited for. With
`check` a non-zero exit raises `RuntimeError("ffmpeg could not {what}:
...")` with the tail of its message. With `timeout` (seconds, see
[`check_timeout()`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.check_timeout)) a watchdog kills it, and what it started, that long
after it started, waiting included, and [`FfmpegTimeout`](_autosummary/mixing.ffmpeg.html.md#mixing.ffmpeg.FfmpegTimeout) is raised
(the block sees an ordinary end of stream or broken pipe); an ffmpeg that
finished in time is never reported as timed out.


# _autosummary/mixing.filtergraph.html.md

# mixing.filtergraph

Pure ffmpeg filter-string builders: no media dependency, no I/O.

The stock-ffmpeg pitch shift (`asetrate` -> `aresample` -> `atempo`) and
the `atempo` staging rule, spelled once for every package that runs them.
`mixing.audio.shift_pitch()` (`method="resample"`) runs the chain with
its measured delay removed; `an` keys its voice effects on the exact string
(an#611), so a change to a string built here moves every such key.

```pycon
>>> resample_pitch_filter(12, 44100)
'asetrate=88200,aresample=44100,atempo=0.5000000000'
>>> resample_pitch_filter(0, 44100, tempo=3.0, flush_s=0.25)
'apad=pad_dur=0.25,atempo=2.0000000000,atempo=1.5000000000'
>>> atempo_chain(0.3)
[0.5, 0.6]
```

### Module Attributes

| [`ATEMPO_RANGE`](_autosummary/mixing.filtergraph.html.md#mixing.filtergraph.ATEMPO_RANGE)    | `atempo` accepts a factor in this range per stage (older ffmpeg builds).   |
|------------------------------------------------------------------|----------------------------------------------------------------------------|
| [`ATEMPO_DECIMALS`](_autosummary/mixing.filtergraph.html.md#mixing.filtergraph.ATEMPO_DECIMALS) | Decimals each `atempo` factor is written with.                             |
| [`PAD_DECIMALS`](_autosummary/mixing.filtergraph.html.md#mixing.filtergraph.PAD_DECIMALS)    | ffmpeg refuses an exponent there).                                         |

### Functions

| [`atempo_chain`](_autosummary/mixing.filtergraph.html.md#mixing.filtergraph.atempo_chain)(factor, \*[, limits])              | `atempo` stages whose product is `factor`, each within `limits`.      |
|--------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------|
| [`resample_pitch_filter`](_autosummary/mixing.filtergraph.html.md#mixing.filtergraph.resample_pitch_filter)(semitones, fs, \*[, ...]) | The `-af` chain shifting audio at `fs` by `semitones`; `""` for none. |

### mixing.filtergraph.ATEMPO_DECIMALS *= 10*

Decimals each `atempo` factor is written with.

### mixing.filtergraph.ATEMPO_RANGE *= (0.5, 2.0)*

`atempo` accepts a factor in this range per stage (older ffmpeg builds).

### mixing.filtergraph.PAD_DECIMALS *= 6*

ffmpeg refuses an
exponent there).

* **Type:**
  Most decimals a `pad_dur` is written with (fixed point

### mixing.filtergraph.atempo_chain(factor, `*`, limits=(0.5, 2.0))

`atempo` stages whose product is `factor`, each within `limits`.

```pycon
>>> atempo_chain(1.5), atempo_chain(3.0)
([1.5], [2.0, 1.5])
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]

### mixing.filtergraph.resample_pitch_filter(semitones, fs, `*`, tempo=1.0, flush_s=0.0)

The `-af` chain shifting audio at `fs` by `semitones`; `""` for none.

`asetrate` relabels the rate (pitch and speed both move; ffmpeg takes an
integer rate, so the ratio is rounded there), `aresample` returns to
`fs`, and `atempo` stages undo the speed change of the rounded rate
exactly, times `tempo` (`1.5`: half again as fast, pitch kept).
`flush_s` seconds of silence are appended before the `atempo` stages
(`apad`) so their window never drops the tail. With `semitones == 0`
only the tempo stages remain.

```pycon
>>> resample_pitch_filter(0, 44100)
''
>>> resample_pitch_filter(-12, 16000, tempo=1.5)
'asetrate=8000,aresample=16000,atempo=2.0000000000,atempo=1.5000000000'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# ai-agents.html.md

# For AI agents

`mixing` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `mixing`

Use the `mixing` Python package for video and audio editing tasks: slicing audio/video, fades, cropping, looping, changing speed, replacing or mixing a video’s audio, laying a looping ambient bed under a cut, normalizing levels, Ken Burns pan/zoom, concatenating clips, thumbnails, burning in subtitles, speech-to-text + filler removal, chapter detection, and TTS dubbing/translation. Trigger whenever someone wants to edit, transform, transcribe, dub, or assemble audio/video files with Python — e.g. “trim this clip”, “add music to a video”, “remove the ums”, “make a thumbnail”, “turn this audio into a podcast”, “dub this in French”, “add room tone under the whole cut”. Start here to pick the right tool and the right sub-skill (mixing-audio / mixing-video / mixing-transcript / mixing-dubbing).

Source: [`.claude/skills/mixing`](https://github.com/reeleehq/mixing/tree/HEAD/.claude/skills/mixing).

### `mixing-audio`

Use for AUDIO editing with the `mixing` package: trim/crop a clip, fade in or fade out, join/concatenate clips (with optional crossfade), mix music under a voice or overlay one track on another, loop a short bed to a target length, duck a bed under dialogue, normalize loudness, convert to mono, resample, peek at raw samples, align two recordings of the same performance, or split a long recording (concert, DJ mix, radio show, podcast) into segments. Trigger on phrasings like “trim audio”, “fade out the end”, “join these audio clips”, “add background music under the narration”, “make it louder / normalize”, “convert to mono”, “align two recordings”, “find the offset between these takes”, “does this clip contain the song”, “is the song in this video at all”, “split a concert into songs”, “separate speech from music”, “find the songs in this radio show / tape”, “songs vs jingles vs DJ talk”, “what did the host say before each song”, “trim the DJ talk off the start/end of each song”, “where does the host stop talking”, “loop this ambient clip to N seconds”, “duck the music under the dialogue”, “level the speakers”, “one speaker is too quiet”, “match loudness per speaker / LUFS”, “this voice sounds too low”, “measure the pitch / f0 of each speaker”, “shift the pitch up two semitones”. For video audio (replace/normalize a video’s track) use mixing-video; this skill is audio-file → audio-file.

Source: [`.claude/skills/mixing-audio`](https://github.com/reeleehq/mixing/tree/HEAD/.claude/skills/mixing-audio).

### `mixing-dubbing`

Use when re-voicing or translating audio/video with text-to-speech via the `mixing` package: turning text into spoken audio, synthesizing narration, translating subtitles, or producing a foreign-language dub of a video from its SRT. Trigger on requests like “dub this video”, “re-voice this in another language”, “text to speech / TTS this”, “synthesize narration”, “translate these subtitles”, “make a French version of this clip”, or “read this script in voice X”. For transcribing speech → SRT in the first place, see mixing-transcript; for the `output` protocol and ffmpeg, see the mixing router skill.

Source: [`.claude/skills/mixing-dubbing`](https://github.com/reeleehq/mixing/tree/HEAD/.claude/skills/mixing-dubbing).

### `mixing-transcript`

Transcribe speech to text, remove filler words (ums/uhs), build SRT subtitles or clean prose, and detect chapter markers — using the `mixing` package’s `transcript` and `chapters` modules (ElevenLabs Scribe under the hood). Trigger whenever someone wants to “transcribe this audio/video”, “get an SRT/captions”, “remove the ums and uhs”, “clean up the fillers”, “make chapters/timestamps”, “detect topic shifts”, or “get word-level timestamps” from a media file. For re-voicing/translation use mixing-dubbing; for plain audio/video edits use mixing-audio / mixing-video. Read the `mixing` router skill first for the `output` egress protocol and ffmpeg/key setup.

Source: [`.claude/skills/mixing-transcript`](https://github.com/reeleehq/mixing/tree/HEAD/.claude/skills/mixing-transcript).

### `mixing-video`

Use for VIDEO editing with the `mixing` Python package: trim/crop a clip, loop it, speed it up or down, replace or mix in a new audio track, normalize audio levels, pan/zoom a still image (Ken Burns), build a film from panels, concatenate clips, re-edit a finished video from a sound edit list (punch-ins, held stills with moves, dissolves, overlays, frame-exact), grab/extract frames, make a YouTube-style thumbnail, burn in subtitles, or resize for shorts/tiktok/square. Trigger on phrasings like “trim this video”, “loop the intro”, “speed up / slow down this clip”, “replace the audio with this music”, “lay room tone / ambience under the cut”, “add a pan-zoom over this photo”, “make a thumbnail”, “burn the subtitles in”, “resize for YouTube Shorts”, or “stitch these clips together”. For audio-only work use mixing-audio; for transcription / filler removal use mixing-transcript; for TTS re-voicing use mixing-dubbing.

Source: [`.claude/skills/mixing-video`](https://github.com/reeleehq/mixing/tree/HEAD/.claude/skills/mixing-video).

## Subagents

Subagents are Markdown files with a frontmatter (`name`, `description`, `tools`) and a system prompt as the body. Copy one into your project’s `.claude/agents/` (or your agent host’s equivalent) to delegate the task it describes.

### `mixing-dev`

Works ON the `mixing` codebase itself — adding or changing functions, refactoring, fixing bugs, extending a subpackage, or reviewing a change in the mixing repo. Knows the architecture (lazy facade, subpackage dependency tiers), the `output` egress protocol, the naming/keyword-only conventions, and the characterization-test guardrails. Use for any code change inside the mixing package (not for merely *using* mixing — that’s the mixing-editor agent and the mixing-\* skills).

Source: [`.claude/agents/mixing-dev.md`](https://github.com/reeleehq/mixing/tree/HEAD/.claude/agents/mixing-dev.md); tools: `Bash, Read, Edit, Write, Glob, Grep`.

### `mixing-editor`

Performs an audio/video editing task end-to-end with the `mixing` Python package — trim, concat, fade, crop, loop, change speed, replace/mix audio, Ken Burns pan/zoom, thumbnails, burn-in subtitles, transcribe, remove fillers, detect chapters, and TTS dub/translate. Use when the user hands over one or more media files and an editing goal (“trim this to the chorus”, “add this music under the narration”, “make a thumbnail”, “burn in subtitles”, “dub this in French”, “cut the ums”). The agent writes a short Python script, runs it, verifies the produced file, and reports the exact output path(s).

Source: [`.claude/agents/mixing-editor.md`](https://github.com/reeleehq/mixing/tree/HEAD/.claude/agents/mixing-editor.md); tools: `Bash, Read, Write, Edit, Glob, Grep`.

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/reeleehq/mixing/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://reeleehq.github.io/mixing/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`mixing.md`](https://reeleehq.github.io/mixing/mixing.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://reeleehq.github.io/mixing/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 03:22 UTC** from commit d59109a on branch main, for **mixing 0.0.148** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.148) is behind the latest release on PyPI (0.0.149): `pip install mixing` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | d59109a2d7fda6e7a599f924c5d5eaddc974ebce |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/reeleehq/mixing       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | reeleehq/mixing                                                               |
| Run          | 51235249323                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | d59109a2d7fda6e7a599f924c5d5eaddc974ebce (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #8d325a                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.149, newer than the documented version (0.0.148).

## Reproduce

```bash
git clone https://github.com/reeleehq/mixing && cd mixing
git checkout d59109a2d7fda6e7a599f924c5d5eaddc974ebce
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).



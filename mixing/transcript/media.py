"""ffmpeg-backed audio extraction and timeline-cut application.

These functions run one ffmpeg each, through :func:`mixing.ffmpeg.run_ffmpeg`;
they have no Python dependencies beyond the stdlib. Both take ``ffmpeg=`` (the
executable; default :func:`mixing.util.ffmpeg_exe`, which prefers the ffmpeg on
``PATH``, then a pip-bundled build) and ``timeout=`` (seconds the
run may take; it is killed, with what it started, and
:class:`~mixing.ffmpeg.FfmpegTimeout` raised). A failed run raises
:class:`~mixing.ffmpeg.FfmpegError`: a ``RuntimeError`` carrying the tail of
ffmpeg's message, and a ``subprocess.CalledProcessError`` (``returncode``,
``stderr``) as before this used the shared runner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

from mixing.ffmpeg import run_ffmpeg
from mixing.util import ffmpeg_exe

PathLike = Union[str, Path]


def _refuse_existing(output_path: PathLike, overwrite: bool) -> None:
    """With ``overwrite=False``, an existing output is a ``FileExistsError``:
    ffmpeg's ``-n`` exits 0 without writing, and the stale file would be
    returned as if it had just been made."""
    if not overwrite and Path(output_path).exists():
        raise FileExistsError(
            f"{output_path} exists and overwrite=False: remove it, or pass overwrite=True"
        )


def extract_audio(
    input_path: PathLike,
    output_path: PathLike,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    bitrate: str = "96k",
    overwrite: bool = True,
    ffmpeg: Optional[str] = None,
    timeout: Optional[float] = None,
) -> Path:
    """Extract a mono mp3 from ``input_path`` (suitable for STT).

    Returns the output path. ``ffmpeg`` and ``timeout`` as in the module docstring.
    """
    _refuse_existing(output_path, overwrite)
    cmd = [
        ffmpeg or ffmpeg_exe(),
        "-hide_banner",
        "-y" if overwrite else "-n",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(output_path),
    ]
    with run_ffmpeg(cmd, what=f"extract the audio of {input_path!s}", timeout=timeout):
        pass
    return Path(output_path)


def _keeps_graph(keeps: Sequence[dict]) -> str:
    """One ``trim`` + ``atrim`` pair per range (sorted, overlaps merged), joined by
    ``concat``: frame-exact on every ffmpeg tried, where ``select``/``aselect`` left
    the whole audio in on ffmpeg 8.0.1 (#145)."""
    spans = sorted((float(k["start"]), float(k["end"])) for k in keeps)
    merged: list[list[float]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    parts = []
    for i, (start, end) in enumerate(merged):
        window = f"start={start:.3f}:end={end:.3f}"
        parts.append(f"[0:v]trim={window},setpts=PTS-STARTPTS[v{i}]")
        parts.append(f"[0:a]atrim={window},asetpts=PTS-STARTPTS[a{i}]")
    joined = "".join(f"[v{i}][a{i}]" for i in range(len(merged)))
    parts.append(f"{joined}concat=n={len(merged)}:v=1:a=1[v][a]")
    return ";".join(parts)


def apply_keeps(
    input_path: PathLike,
    output_path: PathLike,
    keeps: Sequence[dict],
    *,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 20,
    preset: str = "medium",
    audio_bitrate: str = "160k",
    faststart: bool = True,
    overwrite: bool = True,
    ffmpeg: Optional[str] = None,
    timeout: Optional[float] = None,
) -> Path:
    """Re-encode ``input_path`` keeping only the listed time ranges.

    Args:
        input_path: Input audio/video file.
        output_path: Output file (extension picks the container).
        keeps: ``[{"start": float, "end": float}, ...]`` time ranges in seconds.
        video_codec / audio_codec / crf / preset / audio_bitrate: Re-encode
            knobs forwarded to ffmpeg.
        faststart: Add ``-movflags +faststart`` (mp4 web-streaming).
        overwrite: Replace an existing output; ``False`` refuses one with a
            ``FileExistsError``.
        ffmpeg, timeout: As in the module docstring.

    Returns:
        The output path.
    """
    if not keeps:
        raise ValueError("keeps must contain at least one range")
    _refuse_existing(output_path, overwrite)
    graph = _keeps_graph(keeps)
    cmd = [
        ffmpeg or ffmpeg_exe(),
        "-hide_banner",
        "-y" if overwrite else "-n",
        "-i",
        str(input_path),
        "-filter_complex",
        graph,
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        video_codec,
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-c:a",
        audio_codec,
        "-b:a",
        audio_bitrate,
    ]
    if faststart:
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(output_path))
    with run_ffmpeg(cmd, what=f"cut {input_path!s} to its keeps", timeout=timeout):
        pass
    return Path(output_path)

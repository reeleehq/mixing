"""replace_audio: refuses non-finite times, and ends with the picture, not the container."""

import math
import shutil
import subprocess

import pytest

from mixing.video import replace_audio

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _lavfi(out, *inputs, extra=()):
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for src in inputs:
        cmd += ["-f", "lavfi", "-i", src]
    subprocess.run([*cmd, *extra, str(out)], check=True)


@needs_ffmpeg
def test_the_output_ends_with_the_video_stream_not_a_longer_original_audio(tmp_path):
    from mixing.probe import probe

    video = tmp_path / "v.mp4"  # 2 s of picture, 4 s of sound
    _lavfi(video, "color=c=red:s=64x48:d=2:r=24", "sine=f=220:d=4", extra=["-c:v", "libx264", "-c:a", "aac"])
    sound = tmp_path / "s.m4a"
    _lavfi(sound, "sine=f=440:d=6", extra=["-c:a", "aac"])
    out = replace_audio(str(video), str(sound), fade_out=0.5, output=str(tmp_path / "o.mp4"))
    assert probe(out).duration == pytest.approx(2.0, abs=0.15)


@needs_ffmpeg
@pytest.mark.parametrize("kw", [{"audio_start": math.nan}, {"fade_out": math.nan}, {"fade_out": math.inf}])
def test_non_finite_times_are_refused(tmp_path, kw):
    """``nan < 0`` is False: NaN used to pass the check (silently no fade, or a late RuntimeError)."""
    video, sound = tmp_path / "v.mp4", tmp_path / "s.m4a"
    _lavfi(video, "color=c=red:s=64x48:d=1:r=24", extra=["-c:v", "libx264"])
    _lavfi(sound, "sine=f=440:d=1", extra=["-c:a", "aac"])
    with pytest.raises(ValueError, match="finite"):
        replace_audio(str(video), str(sound), output=str(tmp_path / "o.mp4"), **kw)


@needs_ffmpeg
def test_a_picture_that_starts_late_keeps_its_last_frames(tmp_path):
    from mixing.probe import probe

    video = tmp_path / "v.mp4"  # picture from 1 s to 4 s, sound for 4 s
    _lavfi(video, "color=c=red:s=64x48:d=3:r=24", "sine=f=220:d=4",
           extra=["-c:v", "libx264", "-c:a", "aac"])  # fmt: skip
    shifted = tmp_path / "late.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-itsoffset", "1", "-i", str(video), "-i", str(video),
                    "-map", "0:v", "-map", "1:a", "-c", "copy", str(shifted)], check=True)  # fmt: skip
    p = probe(shifted)
    sound = tmp_path / "s.m4a"
    _lavfi(sound, "sine=f=440:d=6", extra=["-c:a", "aac"])
    out = replace_audio(str(shifted), str(sound), fade_out=0.5, output=str(tmp_path / "o.mp4"))
    assert probe(out).duration == pytest.approx((p.video_start or 0) + p.video_duration, abs=0.15)


@needs_ffmpeg
def test_the_re_encode_path_keeps_sound_to_the_end_of_its_output(tmp_path):
    """moviepy writes the container's length: the shaped soundtrack must cover it, fade included."""
    from mixing.probe import probe

    video = tmp_path / "v.mp4"  # 2 s of picture, 4 s of sound
    _lavfi(video, "color=c=red:s=64x48:d=2:r=24", "sine=f=220:d=4", extra=["-c:v", "libx264", "-c:a", "aac"])
    sound = tmp_path / "s.m4a"
    _lavfi(sound, "sine=f=440:d=6", extra=["-c:a", "aac"])
    out = replace_audio(str(video), str(sound), fade_out=0.5, copy_video=False, output=str(tmp_path / "o.mp4"))
    audio = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    assert float(audio) == pytest.approx(probe(out).duration, abs=0.15)

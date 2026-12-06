"""``replace_audio`` shaping (#235): offset, tempo, fade, and the stream-copy path.

Built on tiny synthetic media made by ffmpeg inside the test; skipped without it.
"""

import shutil
from pathlib import Path
import subprocess

import numpy as np
import pytest

from mixing.util import ffmpeg_exe
from mixing.video import replace_audio

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="needs the ffmpeg command"
)

SR = 8000


def _ff(*args):
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", *args], check=True)


@pytest.fixture
def media(tmp_path):
    video = tmp_path / "v.mp4"  # 2 s, with a tone of its own
    _ff("-f", "lavfi", "-t", "2", "-i", "testsrc=size=128x96:rate=24:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
        "-t", "2", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(video))  # fmt: skip
    music = tmp_path / "m.wav"  # 1 s of silence, then 3 s of tone
    # every source is bounded (-t BEFORE its -i), and so is the output
    _ff("-f", "lavfi", "-t", "1", "-i", "anullsrc=r=8000:cl=mono",
        "-f", "lavfi", "-t", "3", "-i", "sine=frequency=800:sample_rate=8000:duration=3",
        "-filter_complex", "[0][1]concat=n=2:v=0:a=1", "-t", "4", str(music))  # fmt: skip
    short = tmp_path / "short.wav"  # 0.5 s tone: shorter than the video
    _ff("-f", "lavfi", "-t", "0.5", "-i", "sine=frequency=800:sample_rate=8000", "-t", "0.5", str(short))
    return video, music, short


def _pcm(path) -> np.ndarray:
    out = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", str(SR), "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(out, dtype="<i2").astype(float)


def _rms(x) -> float:
    return float(np.sqrt(np.mean(x**2))) if len(x) else 0.0


def _video_md5(path) -> str:
    out = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(path), "-map", "0:v", "-c", "copy",
         "-f", "md5", "-"],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return out.strip()


def test_the_video_stream_is_copied_untouched(media, tmp_path):
    video, music, _ = media
    out = replace_audio(str(video), str(music), output=str(tmp_path / "o.mp4"))
    assert _video_md5(out) == _video_md5(video)
    assert abs(len(_pcm(out)) / SR - 2.0) < 0.1  # the video's length
    assert Path(out).stat().st_size < 200_000  # a tiny clip, never a runaway


def test_audio_start_skips_into_the_new_audio(media, tmp_path):
    video, music, _ = media
    plain = replace_audio(str(video), str(music), output=str(tmp_path / "a.mp4"))
    skipped = replace_audio(
        str(video), str(music), audio_start=1.0, output=str(tmp_path / "b.mp4")
    )
    assert _rms(_pcm(plain)[: SR // 2]) < 300  # the music's first second is silent
    assert _rms(_pcm(skipped)[: SR // 2]) > 2000  # skipped past it: tone from the start


def test_fade_out_lands_at_the_video_end(media, tmp_path):
    video, music, _ = media
    out = replace_audio(
        str(video), str(music), audio_start=1.0, fade_out=0.5, output=str(tmp_path / "f.mp4")
    )
    x = _pcm(out)
    assert _rms(x[SR // 4 : SR // 2]) > 2000  # full level mid-way
    assert _rms(x[-SR // 20 :]) < _rms(x[SR // 4 : SR // 2]) / 4  # nearly gone at the end


def test_tempo_changes_the_speed_not_the_pitch(media, tmp_path):
    video, music, _ = media  # music: 1 s of silence, then a 800 Hz tone
    out = replace_audio(str(video), str(music), tempo=2.0, output=str(tmp_path / "t.mp4"))
    x = _pcm(out)
    assert _rms(x[int(0.2 * SR) : int(0.4 * SR)]) < 300  # silence now ends at 0.5 s...
    assert _rms(x[int(0.6 * SR) : int(0.8 * SR)]) > 2000  # ...and the tone is already on
    tone = x[int(0.6 * SR) : int(1.4 * SR)]
    freq = np.argmax(np.abs(np.fft.rfft(tone))) * SR / len(tone)
    assert abs(freq - 800) < 30  # pitch kept


def test_shaping_also_works_on_the_re_encode_path(media, tmp_path):
    video, music, _ = media
    out = replace_audio(
        str(video), str(music), audio_start=1.0, fade_out=0.5, preset="ultrafast",
        output=str(tmp_path / "r.mp4"),
    )  # fmt: skip  (an encoder setting: the video is re-encoded through moviepy)
    x = _pcm(out)
    assert abs(len(x) / SR - 2.0) < 0.2
    assert _rms(x[: SR // 2]) > 1000  # the skipped-into tone
    assert _rms(x[-SR // 20 :]) < _rms(x[: SR // 2]) / 3  # faded at the end


def test_a_failed_stream_copy_falls_back_unless_asked_for(media, tmp_path, monkeypatch):
    import mixing.video.video_ops as ops

    def broken(*args, **kwargs):
        raise RuntimeError("ffmpeg could not replace the audio: codec not allowed")

    monkeypatch.setattr(ops, "_replace_audio_copy_video", broken)
    video, music, _ = media
    out = replace_audio(str(video), str(music), output=str(tmp_path / "fb.mp4"))
    assert Path(out).stat().st_size > 0  # re-encoded instead
    with pytest.raises(RuntimeError, match="codec not allowed"):
        replace_audio(
            str(video), str(music), copy_video=True, output=str(tmp_path / "no.mp4")
        )
    assert not (tmp_path / "no.mp4").exists()


def test_a_failed_ffmpeg_leaves_no_broken_file(media, tmp_path):
    from mixing.video.video_ops import _run_ffmpeg_into
    from mixing.util import ffmpeg_exe

    target = tmp_path / "x.mp4"
    with pytest.raises(RuntimeError):
        _run_ffmpeg_into([ffmpeg_exe(), "-y", "-v", "error", "-i", "nope.mp4"], target, what="x")
    assert list(tmp_path.glob("x*")) == [] and not list(tmp_path.glob(".x*"))


def test_audio_start_past_the_end_is_refused(media, tmp_path):
    video, _, short = media
    with pytest.raises(ValueError, match="audio_start"):
        replace_audio(str(video), str(short), audio_start=5.0, output=str(tmp_path / "p.mp4"))


def test_audio_shorter_than_the_video_loops_when_matching(media, tmp_path):
    video, _, short = media
    out = replace_audio(str(video), str(short), output=str(tmp_path / "l.mp4"))
    assert _rms(_pcm(out)[-SR // 2 :]) > 2000  # still sounding in the last half second
    quiet = replace_audio(
        str(video), str(short), match_duration=False, output=str(tmp_path / "n.mp4")
    )
    assert _rms(_pcm(quiet)[-SR // 2 :]) < 300  # played once, then silence: not looped


def test_a_mix_or_encoder_setting_re_encodes_and_copy_video_true_refuses_it(media, tmp_path):
    video, music, _ = media
    with pytest.raises(ValueError, match="copy_video=True"):
        replace_audio(str(video), str(music), mix_ratio=0.5, copy_video=True)
    with pytest.raises(ValueError, match="copy_video=True"):
        replace_audio(str(video), str(music), copy_video=True, preset="fast")


@pytest.mark.parametrize(
    "bad", [{"tempo": 0}, {"tempo": 1e-9}, {"tempo": 100}, {"tempo": float("nan")}, {"audio_start": -1}, {"fade_out": -1}]
)
def test_bad_values_are_refused_before_any_work(media, bad):
    video, music, _ = media
    with pytest.raises(ValueError):
        replace_audio(str(video), str(music), **bad)

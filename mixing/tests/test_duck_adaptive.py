"""duck_audio: a threshold relative to the sidechain's floor, and a loudness-difference duck (#224)."""

import numpy as np
import pytest

pytest.importorskip("pydub")

from mixing.audio import Audio
from mixing.audio.audio_ops import (
    _active_runs,
    _MIX_SILENCE_FLOOR_DB,
    _floor_threshold_db,
    duck_audio,
)
from mixing.audio.samples import audio_samples

FS = 16000


def _audio(x):
    from pydub import AudioSegment

    pcm = np.clip(np.rint(x * 32767), -32768, 32767).astype("<i2")
    return Audio(
        AudioSegment(data=pcm.tobytes(), sample_width=2, frame_rate=FS, channels=1)
    )


def _tone(seconds, db, freq=440):
    t = np.arange(int(seconds * FS)) / FS
    return np.sin(2 * np.pi * freq * t) * 10 ** (db / 20) * np.sqrt(2)


def _rms_db(audio, a, b):
    x, fs = audio_samples(audio)
    x = x[int(a * fs) : int(b * fs), 0]
    return 20 * np.log10(np.sqrt(np.mean(x**2)))


def _voice_over_room_tone():
    """4 s of room tone at -50 dB, a voice at -20 dB from 2 s to 3 s."""
    side = _tone(4, -50, 100)
    side[2 * FS : 3 * FS] += _tone(1, -20, 300)
    return _audio(side)


def test_floor_threshold_and_runs():
    assert _active_runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert _floor_threshold_db(
        np.full(10, float(_MIX_SILENCE_FLOOR_DB)), margin_db=10
    ) == float("inf")


def test_fixed_threshold_is_held_down_by_room_tone_and_auto_is_not():
    bed, side = _audio(_tone(4, -20)), _voice_over_room_tone()
    fixed = duck_audio(bed, side, threshold_db=-60, duck_db=-12)
    auto = duck_audio(bed, side, threshold_db="auto", duck_db=-12)
    assert _rms_db(fixed, 0.5, 1.0) < -30  # ducked by room tone alone
    assert _rms_db(auto, 0.5, 1.0) == pytest.approx(-20, abs=0.5)  # untouched
    assert _rms_db(auto, 2.4, 2.9) == pytest.approx(-32, abs=1.0)  # ducked 12 dB


def test_target_lu_diff_ducks_to_the_difference_only_as_needed():
    side = _voice_over_room_tone()
    loud = duck_audio(
        _audio(_tone(4, -10)), side, threshold_db="auto", target_lu_diff=12
    )
    quiet = duck_audio(
        _audio(_tone(4, -45)), side, threshold_db="auto", target_lu_diff=12
    )
    # voice ~ -20: a -10 bed must come down to about -32; a -45 bed is left alone
    assert _rms_db(loud, 2.4, 2.9) == pytest.approx(-32, abs=2.5)
    assert _rms_db(quiet, 2.4, 2.9) == pytest.approx(-45, abs=0.5)


def test_max_duck_db_bounds_the_duck():
    side = _voice_over_room_tone()
    got = duck_audio(
        _audio(_tone(4, -10)),
        side,
        threshold_db="auto",
        target_lu_diff=40,
        max_duck_db=6,
    )
    assert _rms_db(got, 2.4, 2.9) == pytest.approx(-16, abs=1.0)


def test_bad_arguments():
    bed, side = _audio(_tone(1, -20)), _audio(_tone(1, -20))
    with pytest.raises(ValueError, match="auto"):
        duck_audio(bed, side, threshold_db="loud")
    with pytest.raises(ValueError, match="max_duck_db"):
        duck_audio(bed, side, target_lu_diff=10, max_duck_db=0)

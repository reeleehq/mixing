"""``mono_at`` on a file (#127): decoded and resampled in chunks, the whole decode's result."""

import os
import threading
import tracemalloc

import numpy as np
import pytest
from scipy.io import wavfile

from mixing.audio import samples
from mixing.audio.samples import mono_at
from mixing.resample import _resample_chunks, resample


def _stereo_int16(seconds, rate, seed=0):
    noise = np.random.default_rng(seed).standard_normal((round(seconds * rate), 2))
    return np.clip(noise * 6000, -32768, 32767).astype(np.int16)


@pytest.mark.parametrize("target", [8000, 11025, 16000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize("fs", [8000, 11025, 44100, 48000])
def test_resampling_in_chunks_is_resampling_the_whole(fs, target):
    rng = np.random.default_rng(fs + target)
    for n in (0, 1, 37, 5000, 20011):
        x = rng.standard_normal(n)
        whole = resample(x, fs, target)
        for sizes in ([n], [1, 1, 700], [640], [4999, 1, 0]):
            cuts = np.cumsum(np.resize(sizes, n // max(1, min(sizes) or 1) + 1))
            pieces = np.split(x, cuts[cuts < n][:50])
            got = np.concatenate(list(_resample_chunks(pieces, fs, target)))
            assert got.shape == whole.shape
            assert np.allclose(got, whole, rtol=0, atol=1e-12)


@pytest.mark.parametrize("target", [11025, 44100])
def test_a_file_gives_what_its_samples_give(tmp_path, target):
    pcm = _stereo_int16(12.3, 44100)  # longer than two decoded chunks
    path = tmp_path / "take.wav"
    wavfile.write(path, 44100, pcm)
    from_array = mono_at(pcm, sr=44100, target=target)
    for given in (path, str(path)):
        y = mono_at(given, target=target)
        assert y.dtype == np.float64 and y.shape == from_array.shape
        assert np.allclose(y, from_array, rtol=0, atol=1e-12)


def test_a_long_file_is_never_held_whole(tmp_path):
    pcm = _stereo_int16(60, 48000)
    path = tmp_path / "long.wav"
    wavfile.write(path, 48000, pcm)
    whole_decode = pcm.size * np.dtype(np.float64).itemsize
    resample(np.zeros(8), 48000, 11025)  # scipy.signal's import is not the file's cost
    tracemalloc.start()
    try:
        y = mono_at(path, target=11025)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(y) == 60 * 11025
    assert peak < whole_decode / 2


def test_a_missing_file_is_a_file_not_found_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        mono_at(tmp_path / "nowhere.wav", target=11025)


def test_a_directory_is_an_os_error(tmp_path):
    with pytest.raises(OSError):
        mono_at(tmp_path, target=11025)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_named_pipe_is_opened_once(tmp_path):
    pcm = _stereo_int16(1, 8000)
    wavfile.write(tmp_path / "take.wav", 8000, pcm)
    pipe = tmp_path / "pipe.wav"
    os.mkfifo(pipe)
    data = (tmp_path / "take.wav").read_bytes()
    writer = threading.Thread(target=pipe.write_bytes, args=(data,), daemon=True)
    writer.start()
    got = []
    reader = threading.Thread(
        target=lambda: got.append(mono_at(pipe, target=8000)), daemon=True
    )
    reader.start()
    reader.join(timeout=30)
    assert got, "the pipe was opened before ffmpeg read it"
    assert np.allclose(got[0], pcm.mean(axis=1) / 32768)


def test_what_a_float_file_holds_above_full_scale_is_kept(tmp_path):
    path = tmp_path / "hot.wav"
    wavfile.write(path, 8000, np.full(800, 1.5, np.float32))
    assert np.allclose(mono_at(path, target=8000), 1.5)


def test_a_relative_name_reaches_ffmpeg_as_an_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # relative, "a:b.wav" would be a URL to ffmpeg
    seen = []

    def fake_decode(path):
        seen.append(str(path))
        return 8000, iter([np.zeros((80, 1), np.float32)])

    monkeypatch.setattr(samples, "decode_float_chunks", fake_decode)
    (tmp_path / "take.wav").write_bytes(b"")
    assert len(mono_at("take.wav", target=8000)) == 80
    assert seen == [str(tmp_path / "take.wav")]

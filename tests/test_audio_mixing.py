import numpy as np
import pytest
import soundfile as sf

from denoise_lab import SAMPLE_RATE, active_mask, mix_at_snr, read_audio, write_audio


@pytest.mark.parametrize("snr_db", [-5, 0, 10, 20])
def test_mixture_has_requested_snr_without_clipping(snr_db):
    rng = np.random.default_rng(4)
    clean = (rng.normal(size=32000) * 0.8).astype(np.float32)
    clean[1000:2000] = 0
    noise = rng.normal(size=len(clean)).astype(np.float32)
    noisy, target, meta = mix_at_snr(clean, noise, snr_db)
    mask = active_mask(clean)
    actual = 10 * np.log10(np.mean(target[mask] ** 2) / np.mean((noisy - target)[mask] ** 2))
    assert actual == pytest.approx(snr_db, abs=1e-4)
    np.testing.assert_allclose(target, clean * meta["joint_gain"], atol=1e-7)
    assert np.max(np.abs(noisy)) <= 0.980001


@pytest.mark.parametrize("bad", [np.zeros(10), np.full(10, np.nan)])
def test_rejects_empty_power_or_nan_noise(bad):
    with pytest.raises(ValueError):
        mix_at_snr(np.ones(10, dtype=np.float32) * 0.2, bad, 5)


def test_strict_io_and_explicit_conversion(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.ones((8000, 2)) * 0.1, 8000)
    with pytest.raises(ValueError, match="mono WAV"):
        read_audio(path)
    converted = read_audio(path, convert=True)
    assert converted.shape == (SAMPLE_RATE,)
    out = tmp_path / "mono.wav"
    write_audio(out, converted)
    np.testing.assert_array_equal(converted, read_audio(out))
    with pytest.raises(ValueError, match="clipping"):
        write_audio(out, np.array([2.0], dtype=np.float32))


def test_mixing_does_not_mutate_inputs():
    clean = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    noise = np.ones(1000, dtype=np.float32)
    before = clean.copy(), noise.copy()
    mix_at_snr(clean, noise, 0)
    np.testing.assert_array_equal(clean, before[0])
    np.testing.assert_array_equal(noise, before[1])

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "voice-denoiser-matplotlib"))

import numpy as np
import pytest

from denoise_lab import SAMPLE_RATE, mix_at_snr, write_audio, write_manifest


def technical_signal(seconds=2, frequency=170):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2.1 * t) ** 2
    return (
        envelope
        * (
            0.15 * np.sin(2 * np.pi * frequency * t)
            + 0.06 * np.sin(2 * np.pi * 2.3 * frequency * t)
        )
    ).astype(np.float32)


class FixtureNoise:
    def generate(self, num_samples, sample_rate, rng):
        return rng.normal(size=num_samples).astype(np.float32)


@pytest.fixture
def paired_manifest(tmp_path):
    clean = technical_signal()
    noise = FixtureNoise().generate(len(clean), SAMPLE_RATE, np.random.default_rng(42))
    noisy, target, _ = mix_at_snr(clean, noise, 5)
    write_audio(tmp_path / "source" / "clean.wav", target)
    write_audio(tmp_path / "source" / "noisy.wav", noisy)
    manifest = tmp_path / "paired.jsonl"
    write_manifest(
        manifest, [{"id": "example", "noisy": "source/noisy.wav", "clean": "source/clean.wav"}]
    )
    return manifest

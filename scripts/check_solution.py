import argparse
import json
from pathlib import Path

import numpy as np

from denoise_lab import SAMPLE_RATE, mix_at_snr, read_audio, validate_audio
from model import Model
from noise import NoiseGenerator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--clean-wav", type=Path, required=True, help="Любая clean запись из validation"
    )
    args = parser.parse_args()
    clean = read_audio(args.clean_wav)
    noise_config = (
        json.loads(args.config.read_text(encoding="utf-8")).get("noise", {}) if args.config else {}
    )
    generator = NoiseGenerator(noise_config)
    a = generator.generate(len(clean), SAMPLE_RATE, np.random.default_rng(19))
    b = generator.generate(len(clean), SAMPLE_RATE, np.random.default_rng(19))
    if not np.array_equal(a, b):
        raise ValueError("Генератор не воспроизводится по переданному rng")
    noisy, _, _ = mix_at_snr(clean, a, 5)
    model = Model.load(args.checkpoint)
    original = noisy.copy()
    first = validate_audio(model.denoise(noisy, SAMPLE_RATE))
    second = validate_audio(model.denoise(noisy, SAMPLE_RATE))
    if not np.array_equal(original, noisy):
        raise ValueError("Вход изменён")
    if (
        first.shape != clean.shape
        or not np.isfinite(first).all()
        or np.max(np.abs(first)) > 1.00001
    ):
        raise ValueError("Неверный выход denoise")
    np.testing.assert_allclose(
        first,
        second,
        atol=1e-6,
        rtol=1e-5,
        err_msg="Инференс недетерминирован: проверьте eval(), dropout и состояние",
    )
    print("OK: noise rng, load, denoise, finite output, shape, range, repeatability")


if __name__ == "__main__":
    main()

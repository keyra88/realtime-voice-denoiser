import argparse
import json
from pathlib import Path

import numpy as np

from denoise_lab import (
    SAMPLE_RATE,
    mix_at_snr,
    read_audio,
    read_manifest,
    resolve_audio,
    write_audio,
    write_manifest,
)
from noise import NoiseGenerator


def make_pairs(manifest: Path, output: Path, generator, *, seed: int, snrs: list[float]) -> Path:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"{output} должен быть пустым: фиксированная validation не перезаписывается"
        )
    if not snrs or not np.isfinite(snrs).all():
        raise ValueError("Нужен непустой конечный список SNR")
    rows = read_manifest(manifest)
    if any("noisy" in r for r in rows):
        raise ValueError("Ожидается clean manifest train/val, а не test/готовые пары")
    result = []
    seeds = np.random.SeedSequence(seed).spawn(len(rows) * len(snrs))
    for i, row in enumerate(rows):
        clean = read_audio(resolve_audio(manifest, row, "clean"))
        for j, snr in enumerate(snrs):
            rng = np.random.default_rng(seeds[i * len(snrs) + j])
            noise = generator.generate(len(clean), SAMPLE_RATE, rng)
            noisy, target, meta = mix_at_snr(clean, noise, snr)
            ident = f"{row['id']}_s{j:02d}"
            write_audio(output / "noisy" / f"{ident}.wav", noisy)
            write_audio(output / "clean" / f"{ident}.wav", target)
            result.append(
                {
                    "id": ident,
                    "noisy": f"noisy/{ident}.wav",
                    "clean": f"clean/{ident}.wav",
                    "source_id": row["id"],
                    "speaker_id": row.get("speaker_id", "personal"),
                    "group": f"snr_{snr:g}",
                    "seed": seed,
                    **meta,
                }
            )
    target_manifest = output / "manifest.jsonl"
    write_manifest(target_manifest, result)
    return target_manifest


def main():
    parser = argparse.ArgumentParser(description="Создать фиксированные пары своим NoiseGenerator")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--config", type=Path, help="JSON эксперимента: поле noise")
    parser.add_argument("--snr", nargs="+", type=float, default=[0, 5, 10, 15])
    args = parser.parse_args()
    noise_config = (
        json.loads(args.config.read_text(encoding="utf-8")).get("noise", {}) if args.config else {}
    )
    print(
        make_pairs(
            args.manifest, args.output, NoiseGenerator(noise_config), seed=args.seed, snrs=args.snr
        )
    )


if __name__ == "__main__":
    main()

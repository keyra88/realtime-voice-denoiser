import argparse
from pathlib import Path

import numpy as np

from denoise_lab import (
    SAMPLE_RATE,
    IdentityModel,
    evaluate,
    make_listening_report,
    mix_at_snr,
    predict_manifest,
    write_audio,
    write_manifest,
)


def main():
    parser = argparse.ArgumentParser(
        description="Технический smoke на синтетических сигналах (не речь)"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Нужен новый --output")
    rng = np.random.default_rng(42)
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    clean = (0.15 * np.sin(2 * np.pi * 180 * t) + 0.07 * np.sin(2 * np.pi * 360 * t)).astype(
        np.float32
    )
    noisy, target, _ = mix_at_snr(clean, rng.normal(size=len(clean)).astype(np.float32), 5)
    write_audio(args.output / "inputs" / "clean.wav", target)
    write_audio(args.output / "inputs" / "noisy.wav", noisy)
    manifest = args.output / "manifest.jsonl"
    write_manifest(
        manifest,
        [{"id": "technical_demo", "clean": "inputs/clean.wav", "noisy": "inputs/noisy.wav"}],
    )
    predict_manifest(IdentityModel(), manifest, args.output / "identity")
    summary = evaluate(manifest, args.output / "identity", args.output / "metrics")
    if abs(summary["overall"]["mean"]["si_sdr_improvement_db"]) > 1e-6:
        raise AssertionError("Identity должен иметь нулевое улучшение")
    make_listening_report(manifest, args.output / "identity", args.output / "listening.html")
    print(f"OK: WAV, inference, evaluation, HTML. {args.output / 'listening.html'}")
    print("Это технические сигналы, не речь; качество шумоподавления этим запуском не оценивалось.")


if __name__ == "__main__":
    main()

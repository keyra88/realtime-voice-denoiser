import argparse
import json
from pathlib import Path

from denoise_lab import (
    SAMPLE_RATE,
    audio_stats,
    evaluate,
    load_model,
    make_listening_report,
    predict_manifest,
    read_audio,
    read_manifest,
    resolve_audio,
    write_audio,
    write_manifest,
)
from noise import NoiseGenerator
from scripts.make_pairs import make_pairs


def run_personal(
    model, generator, clean_manifest: Path, real_manifest: Path, output: Path, *, seed=7341
) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Для личного теста нужен новый output")
    clean_rows, real_rows = read_manifest(clean_manifest), read_manifest(real_manifest)
    clean_stats = [
        audio_stats(read_audio(resolve_audio(clean_manifest, r, "clean"))) for r in clean_rows
    ]
    real_stats = [
        audio_stats(read_audio(resolve_audio(real_manifest, r, "noisy"))) for r in real_rows
    ]
    if len(clean_rows) < 3 or sum(r["duration_s"] for r in clean_stats) < 30:
        raise ValueError("Нужно >=3 собственных чистых фраз, суммарно >=30 секунд")
    if len(real_rows) < 2 or sum(r["duration_s"] for r in real_stats) < 10:
        raise ValueError("Нужно >=2 собственных записей с реальным шумом, суммарно >=10 секунд")
    if any(r["samples"] < SAMPLE_RATE for r in clean_stats + real_stats):
        raise ValueError("Каждая запись должна длиться >=1 секунды")
    paired = make_pairs(clean_manifest, output / "synthetic", generator, seed=seed, snrs=[0, 5, 10])
    predict_manifest(model, paired, output / "synthetic_enhanced")
    synthetic_metrics = evaluate(
        paired, output / "synthetic_enhanced", output / "synthetic_metrics"
    )
    make_listening_report(paired, output / "synthetic_enhanced", output / "synthetic.html", limit=9)
    predict_manifest(model, real_manifest, output / "real_enhanced")
    make_listening_report(
        real_manifest, output / "real_enhanced", output / "real.html", limit=len(real_rows)
    )
    preservation_rows = []
    for row in clean_rows:
        audio = read_audio(resolve_audio(clean_manifest, row, "clean"))
        ident = row["id"]
        write_audio(output / "preservation" / "audio" / f"{ident}.wav", audio)
        preservation_rows.append(
            {
                "id": ident,
                "clean": f"audio/{ident}.wav",
                "noisy": f"audio/{ident}.wav",
                "group": "clean_control",
            }
        )
    preservation = output / "preservation" / "manifest.jsonl"
    write_manifest(preservation, preservation_rows)
    predict_manifest(model, preservation, output / "preservation_enhanced")
    preservation_metrics = evaluate(
        preservation, output / "preservation_enhanced", output / "preservation_metrics"
    )
    make_listening_report(
        preservation, output / "preservation_enhanced", output / "preservation.html"
    )
    summary = {
        "clean_recordings": clean_stats,
        "real_noisy_recordings": real_stats,
        "synthetic_metrics": synthetic_metrics["overall"],
        "preservation_metrics": preservation_metrics["overall"],
        "real_noisy_metrics": None,
        "note": "У реальных noisy записей нет синхронного clean эталона; сравните прослушиванием. Авторство голоса проверяется при защите, не скриптом.",
    }
    (output / "personal_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Обязательная проверка на самостоятельно записанной речи"
    )
    parser.add_argument("--clean-manifest", type=Path, required=True)
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--identity", action="store_true")
    parser.add_argument("--seed", type=int, default=7341)
    parser.add_argument("--config", type=Path, help="JSON финального эксперимента: поле noise")
    args = parser.parse_args()
    noise_config = (
        json.loads(args.config.read_text(encoding="utf-8")).get("noise", {}) if args.config else {}
    )
    result = run_personal(
        load_model(args.checkpoint, args.identity),
        NoiseGenerator(noise_config),
        args.clean_manifest,
        args.real_manifest,
        args.output,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

import numpy as np

from denoise_lab import audio_stats, read_audio, write_audio, write_manifest


def import_directory(source: Path, output: Path, kind: str) -> Path:
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in {".wav", ".flac", ".ogg"})
    if not files:
        raise ValueError("Нет WAV/FLAC/OGG. Для M4A экспортируйте запись в WAV в приложении записи")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Нужен новый пустой output: {output}")
    rows = []
    for index, path in enumerate(files):
        audio = read_audio(path, convert=True)
        if np.max(np.abs(audio)) > 1:
            raise ValueError(f"{path}: амплитуда вне [-1,1]; проверьте источник")
        ident = f"{kind}_{index:03d}"
        write_audio(output / "audio" / f"{ident}.wav", audio)
        rows.append(
            {
                "id": ident,
                kind: f"audio/{ident}.wav",
                "speaker_id": "personal",
                "source_filename": path.name,
                **audio_stats(audio),
            }
        )
    manifest = output / "manifest.jsonl"
    write_manifest(manifest, rows)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Импорт собственных записей в mono WAV 16 kHz")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=["clean", "noisy"], required=True)
    args = parser.parse_args()
    print(import_directory(args.input, args.output, args.kind))


if __name__ == "__main__":
    main()

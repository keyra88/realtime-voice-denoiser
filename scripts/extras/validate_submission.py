import argparse
from pathlib import Path

from denoise_lab import validate_predictions


def main():
    parser = argparse.ArgumentParser(description="Проверить формат test-ответов без clean-эталонов")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    rows = validate_predictions(args.manifest, args.predictions)
    print(f"OK: {len(rows)} WAV, mono 16 kHz, длины и диапазоны корректны")


if __name__ == "__main__":
    main()

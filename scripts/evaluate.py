import argparse
import json
from pathlib import Path

from denoise_lab import evaluate


def main():
    parser = argparse.ArgumentParser(
        description="Оценка записей по manifest с зашумлённым входом и чистым эталоном"
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Manifest с noisy и clean")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--no-stoi", action="store_true", help="Для коротких технических smoke fixtures"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.manifest, args.predictions, args.output, compute_stoi=not args.no_stoi),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

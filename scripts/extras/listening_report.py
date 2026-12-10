import argparse
from pathlib import Path

from denoise_lab import make_listening_report


def main():
    parser = argparse.ArgumentParser(description="Создать HTML с аудио до/после и спектрограммами")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    make_listening_report(args.manifest, args.predictions, args.output, limit=args.limit)
    print(args.output)


if __name__ == "__main__":
    main()

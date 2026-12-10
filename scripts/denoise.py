import argparse
import json
from pathlib import Path

from denoise_lab import load_model, predict_manifest


def main():
    parser = argparse.ArgumentParser(description="Обработать все noisy WAV из manifest")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--identity", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = predict_manifest(
        load_model(args.checkpoint, args.identity),
        args.manifest,
        args.output,
        overwrite=args.overwrite,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "per_file"}, indent=2))


if __name__ == "__main__":
    main()

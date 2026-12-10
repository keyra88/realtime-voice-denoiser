import argparse
import zipfile
from pathlib import Path

from denoise_lab import validate_predictions


def main():
    parser = argparse.ArgumentParser(
        description="Упаковать проверенные WAV-ответы без исходных данных"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = validate_predictions(args.manifest, args.predictions)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for row in rows:
            name = f"{row['id']}.wav"
            archive.write(args.predictions / name, arcname=name)
        if (args.predictions / "timing.json").is_file():
            archive.write(args.predictions / "timing.json", arcname="timing.json")
    print(args.output)


if __name__ == "__main__":
    main()

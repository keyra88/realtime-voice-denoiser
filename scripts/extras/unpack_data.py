import argparse
import json
import zipfile
from pathlib import Path

from denoise_lab import read_manifest, resolve_audio, safe_extract


def main():
    parser = argparse.ArgumentParser(description="Распаковать архив с данными")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    data = args.output / "data"
    if data.exists() and any(data.iterdir()):
        raise FileExistsError("data уже существует; выберите другой --output")
    with zipfile.ZipFile(args.archive) as archive:
        if any(not name.startswith("data/") for name in archive.namelist()):
            raise ValueError("Student ZIP может содержать только каталог data/")
    safe_extract(args.archive, args.output)
    for split in ("train", "val", "test"):
        manifest = data / f"{split}.jsonl"
        for row in read_manifest(manifest):
            resolve_audio(manifest, row, "noisy" if split == "test" else "clean")
            if split == "test" and "clean" in row:
                raise ValueError("Студенческий test не должен содержать clean")
    print(json.dumps(json.loads((data / "dataset_info.json").read_text()), indent=2))


if __name__ == "__main__":
    main()

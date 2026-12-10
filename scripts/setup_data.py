"""Скачивание и распаковка данных в одном скрипте."""

import argparse
import json
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from denoise_lab import read_manifest, resolve_audio, safe_extract

PUBLIC_URL = "https://disk.yandex.ru/d/CJThAf7zgYS4qw"
API_URL = "https://cloud-api.yandex.net/v1/disk/public/resources/download"


def get_download_url(public_url: str) -> str:
    params = urlencode({"public_key": public_url})
    with urlopen(f"{API_URL}?{params}") as response:
        data = json.loads(response.read())
        return data["href"]


def download_file(url: str, output: Path) -> None:
    print(f"Скачивание...")
    output.parent.mkdir(parents=True, exist_ok=True)
    
    with urlopen(url) as response:
        total = int(response.headers.get('content-length', 0))
        downloaded = 0
        chunk_size = 8192
        
        with output.open('wb') as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = downloaded * 100 / total
                    mb = downloaded // 1024 // 1024
                    total_mb = total // 1024 // 1024
                    print(f"\rПрогресс: {percent:.1f}% ({mb}/{total_mb} МБ)", end='')
    
    print(f"\n✓ Скачано: {output}")


def main():
    parser = argparse.ArgumentParser(description="Скачать и распаковать данные")
    parser.add_argument("--archive", type=Path, help="Путь к существующему архиву (пропустить скачивание)")
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--keep-archive", action="store_true", help="Не удалять архив после распаковки")
    args = parser.parse_args()
    
    # Определяем путь к архиву
    if args.archive:
        archive_path = args.archive
        if not archive_path.exists():
            print(f"✗ Архив не найден: {archive_path}")
            sys.exit(1)
        downloaded = False
    else:
        archive_path = Path("hw08-data.zip")
        if archive_path.exists():
            print(f"Архив {archive_path} уже существует, используем его")
            downloaded = False
        else:
            try:
                print(f"Получение ссылки на скачивание...")
                download_url = get_download_url(PUBLIC_URL)
                download_file(download_url, archive_path)
                downloaded = True
            except Exception as e:
                print(f"\n✗ Ошибка скачивания: {e}")
                print()
                print("Скачайте архив вручную:")
                print(f"  {PUBLIC_URL}")
                print(f"Сохраните как: {archive_path}")
                print(f"Затем запустите: python -m scripts.setup_data --archive {archive_path}")
                sys.exit(1)
    
    # Проверяем, что data/ не существует
    data = args.output / "data"
    if data.exists() and any(data.iterdir()):
        print(f"✗ Каталог data/ уже существует и не пуст")
        print(f"Удалите его или выберите другой --output")
        sys.exit(1)
    
    # Проверяем содержимое архива
    print("\nПроверка архива...")
    with zipfile.ZipFile(archive_path) as archive:
        if any(not name.startswith("data/") for name in archive.namelist()):
            print("✗ Архив может содержать только каталог data/")
            sys.exit(1)
    
    # Распаковываем
    print("Распаковка...")
    safe_extract(archive_path, args.output)
    
    # Проверяем манифесты
    print("Проверка манифестов...")
    for split in ("train", "val", "test"):
        manifest = data / f"{split}.jsonl"
        for row in read_manifest(manifest):
            resolve_audio(manifest, row, "noisy" if split == "test" else "clean")
            if split == "test" and "clean" in row:
                print(f"✗ Студенческий test не должен содержать clean")
                sys.exit(1)
    
    # Показываем информацию о датасете
    print("\n" + "="*60)
    info = json.loads((data / "dataset_info.json").read_text())
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print("="*60)
    
    # Удаляем архив если нужно
    if downloaded and not args.keep_archive:
        archive_path.unlink()
        print(f"\n✓ Архив удалён: {archive_path}")
    
    print(f"\n✓ Данные готовы в {data}")
    print("\nСледующий шаг — создайте фиксированную validation:")
    print("  python -m scripts.make_pairs --manifest data/val.jsonl \\")
    print("    --output artifacts/val_fixed --config configs/experiment.json \\")
    print("    --seed 2026 --snr -5 0 5 10 15")


if __name__ == "__main__":
    main()

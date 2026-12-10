import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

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
    parser = argparse.ArgumentParser(description="Скачать архив с данными")
    parser.add_argument("--output", type=Path, default=Path("hw08-data.zip"))
    args = parser.parse_args()
    
    if args.output.exists():
        print(f"Файл {args.output} уже существует")
        return
    
    try:
        print(f"Получение ссылки на скачивание...")
        download_url = get_download_url(PUBLIC_URL)
        download_file(download_url, args.output)
    except Exception as e:
        print(f"\n✗ Ошибка: {e}")
        print()
        print("Скачайте архив вручную:")
        print(f"  {PUBLIC_URL}")
        print(f"Сохраните как: {args.output}")
        sys.exit(1)


if __name__ == "__main__":
    main()

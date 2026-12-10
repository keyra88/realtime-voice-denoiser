"""Опциональный локальный recorder; микрофон включается только при явном запуске."""

import argparse
from pathlib import Path

from denoise_lab import SAMPLE_RATE, write_audio


def main():
    parser = argparse.ArgumentParser(
        description="Записать mono WAV с микрофона; нужен sounddevice"
    )
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", type=int)
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(
            "Установите python -m pip install sounddevice либо запишите звук на телефон"
        ) from exc
    if args.list_devices:
        print(sd.query_devices())
        return
    if args.output is None or not 1 <= args.seconds <= 300:
        parser.error("Нужны --output и --seconds от 1 до 300")
    if args.output.exists():
        raise FileExistsError(args.output)
    print(f"Запись {args.seconds:g} секунд. Говорите сейчас.")
    recording = sd.rec(
        int(args.seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=args.device,
    )
    sd.wait()
    write_audio(args.output, recording[:, 0])
    print(args.output)


if __name__ == "__main__":
    main()

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from denoise_lab import predict_manifest, read_manifest, resolve_audio
from model import Model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model.pt"))
    parser.add_argument("--train-only", action="store_true", help="Только обучение, без test")
    args = parser.parse_args()
    
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config.get("torch_threads", 2)))
    
    train_manifest = args.data / "train.jsonl"
    val_manifest = args.data / "val.jsonl"
    train_rows = read_manifest(train_manifest)
    val_rows = read_manifest(val_manifest)
    
    train_speakers = {r["speaker_id"] for r in train_rows}
    val_speakers = {r["speaker_id"] for r in val_rows}
    if train_speakers & val_speakers:
        raise ValueError("Обнаружено пересечение train/validation по дикторам")
    
    train = [resolve_audio(train_manifest, row, "clean") for row in train_rows]
    val = [resolve_audio(val_manifest, row, "clean") for row in val_rows]
    
    print("Обучение модели...")
    model = Model()
    model.fit(train, val, config)
    
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.checkpoint)
    print(f"✓ Модель сохранена: {args.checkpoint}")
    
    if args.train_only:
        print("\n⚠ Режим --train-only: test не обрабатывается")
        print("Для финального теста используйте:")
        print(f"  python -m scripts.denoise --manifest data/test.jsonl --checkpoint {args.checkpoint} --output results/test")
    else:
        print("\n⚠ ВНИМАНИЕ: Обработка test после обучения!")
        print("Для экспериментов используйте --train-only")
        restored = Model.load(args.checkpoint)
        result = predict_manifest(restored, args.data / "test.jsonl", Path("results/test"))
        print(json.dumps({k: v for k, v in result.items() if k != "per_file"}, indent=2))


if __name__ == "__main__":
    main()

"""Утилиты для работы с манифестами, инференсом, оценкой и визуализацией."""

import base64
import csv
import html
import io
import json
import stat
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from denoise_lab import SAMPLE_RATE
from denoise_lab.core import read_audio, validate_audio, write_audio
from denoise_lab.metrics import score_pair


# ============================================================================
# Manifests
# ============================================================================


def read_manifest(path: Path) -> list[dict]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if not rows:
        raise ValueError(f"Пустой manifest: {path}")
    seen = set()
    for row in rows:
        ident = row.get("id")
        if (
            not isinstance(ident, str)
            or not ident
            or Path(ident).name != ident
            or ident in {".", ".."}
            or "\\" in ident
        ):
            raise ValueError(f"Некорректный id: {ident!r}")
        if ident in seen:
            raise ValueError(f"Дублирующийся id: {ident}")
        seen.add(ident)
    return rows


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def resolve_audio(manifest: Path, row: dict, field: str) -> Path:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"{row.get('id')}: нет поля {field}; для оценки нужен manifest с полями noisy и clean"
        )
    relative = Path(value)
    root = manifest.resolve().parent
    target = (root / relative).resolve()
    if relative.is_absolute() or not target.is_relative_to(root):
        raise ValueError(
            f"Путь {field} должен быть относительным и находиться внутри каталога manifest"
        )
    if not target.is_file():
        raise FileNotFoundError(target)
    return target


# ============================================================================
# Inference
# ============================================================================


class IdentityModel:
    """Технический baseline: вернуть вход без обработки. Это не решение лабы."""

    def denoise(self, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        return waveform.copy()


def load_model(checkpoint: Path | None, identity: bool = False):
    if identity:
        if checkpoint is not None:
            raise ValueError("Укажите либо --identity, либо --checkpoint")
        return IdentityModel()
    if checkpoint is None:
        raise ValueError("Нужен --checkpoint; для проверки инфраструктуры есть --identity")
    from model import Model

    return Model.load(checkpoint)


def predict_manifest(model, manifest: Path, output: Path, *, overwrite: bool = False) -> dict:
    rows = read_manifest(manifest)
    if output.exists() and list(output.glob("*.wav")) and not overwrite:
        raise FileExistsError(f"{output}: уже содержит WAV. Выберите новый каталог или --overwrite")
    inputs = [resolve_audio(manifest, row, "noisy") for row in rows]
    for row, source in zip(rows, inputs, strict=True):
        if (output / f"{row['id']}.wav").resolve() == source:
            raise ValueError("Результат не может перезаписывать исходный noisy WAV")
    output.mkdir(parents=True, exist_ok=True)
    timings = []
    for row, source in zip(rows, inputs, strict=True):
        noisy = read_audio(source)
        original = noisy.copy()
        started = time.perf_counter()
        enhanced = validate_audio(model.denoise(noisy, SAMPLE_RATE), name=row["id"])
        elapsed = time.perf_counter() - started
        if not np.array_equal(noisy, original):
            raise ValueError("Model.denoise изменил входной массив")
        if enhanced.shape != original.shape:
            raise ValueError(f"{row['id']}: нарушена длина выходной записи")
        write_audio(output / f"{row['id']}.wav", enhanced)
        timings.append(
            {"id": row["id"], "seconds": elapsed, "audio_seconds": len(noisy) / SAMPLE_RATE}
        )
    compute_seconds = sum(t["seconds"] for t in timings)
    audio_seconds = sum(t["audio_seconds"] for t in timings)
    summary = {
        "files": len(rows),
        "compute_seconds": compute_seconds,
        "audio_seconds": audio_seconds,
        "real_time_factor": compute_seconds / audio_seconds,
        "timing_scope": "Model.denoise only; excludes disk I/O, includes model preprocessing",
        "per_file": timings,
    }
    (output / "timing.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def validate_predictions(manifest: Path, predictions: Path) -> list[dict]:
    rows = read_manifest(manifest)
    expected = {f"{row['id']}.wav" for row in rows}
    actual = {p.name for p in predictions.glob("*.wav")}
    if expected != actual:
        raise ValueError(
            f"Набор WAV не совпадает: missing={sorted(expected - actual)[:5]}, extra={sorted(actual - expected)[:5]}"
        )
    for row in rows:
        source = read_audio(resolve_audio(manifest, row, "noisy"))
        result = read_audio(predictions / f"{row['id']}.wav")
        if source.shape != result.shape or np.max(np.abs(result)) > 1.00001:
            raise ValueError(f"{row['id']}: неверная длина или диапазон amplitudes")
    return rows


# ============================================================================
# Evaluation
# ============================================================================


def evaluate(manifest: Path, predictions: Path, output: Path, *, compute_stoi: bool = True) -> dict:
    rows = validate_predictions(manifest, predictions)
    records = []
    for row in rows:
        metrics = score_pair(
            read_audio(resolve_audio(manifest, row, "clean")),
            read_audio(resolve_audio(manifest, row, "noisy")),
            read_audio(predictions / f"{row['id']}.wav"),
            compute_stoi=compute_stoi,
        )
        records.append({"id": row["id"], "group": row.get("group", "all"), **metrics})
    names = [name for name in records[0] if name not in {"id", "group"}]

    def summarize(part):
        return {
            "files": len(part),
            "mean": {n: float(np.mean([r[n] for r in part])) for n in names},
            "median": {n: float(np.median([r[n] for r in part])) for n in names},
        }

    summary = {
        "aggregation": "unweighted mean/median over utterances; dB values averaged in dB",
        "overall": summarize(records),
        "groups": {
            g: summarize([r for r in records if r["group"] == g])
            for g in sorted({r["group"] for r in records})
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_file.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


# ============================================================================
# Listening reports (HTML with audio players and spectrograms)
# ============================================================================


def _player(path):
    audio = read_audio(path)
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<audio controls preload="none" src="data:audio/wav;base64,{payload}"></audio>'


def make_listening_report(manifest: Path, predictions: Path, output: Path, *, limit=6) -> None:
    if limit <= 0:
        raise ValueError("limit должен быть положительным")
    validate_predictions(manifest, predictions)
    sections = []
    for row in read_manifest(manifest)[:limit]:
        tracks = [
            ("Вход", resolve_audio(manifest, row, "noisy")),
            ("После обработки", predictions / f"{row['id']}.wav"),
        ]
        if row.get("clean"):
            tracks.insert(0, ("Эталон", resolve_audio(manifest, row, "clean")))
        fig, axes = plt.subplots(len(tracks), 1, figsize=(10, 2 * len(tracks)), squeeze=False)
        players = []
        for axis, (label, path) in zip(axes[:, 0], tracks, strict=True):
            audio = read_audio(path)
            axis.specgram(audio, NFFT=512, Fs=SAMPLE_RATE, noverlap=384, vmin=-100, vmax=-20)
            axis.set_ylabel(f"{label}\nГц")
            players.append(f"<p>{html.escape(label)}</p>{_player(path)}")
        axes[-1, 0].set_xlabel("Время, с")
        fig.tight_layout()
        picture = io.BytesIO()
        fig.savefig(picture, format="png", dpi=100)
        plt.close(fig)
        png = base64.b64encode(picture.getvalue()).decode("ascii")
        sections.append(
            f"<section><h2>{html.escape(row['id'])}</h2>{''.join(players)}<br><img alt='Спектрограммы' src='data:image/png;base64,{png}'></section>"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "<!doctype html><html lang='ru'><meta charset='utf-8'><title>Проверка шумоподавления</title>"
        "<style>body{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 20px}section{border-top:1px solid #bbb;padding:20px 0}img{max-width:100%}audio{width:100%}</style>"
        "<h1>Проверка шумоподавления</h1><p>При сравнении не меняйте громкость между входом и результатом. Метрики считаются отдельно; спектрограммы имеют общую шкалу.</p>"
        + "".join(sections)
        + "</html>",
        encoding="utf-8",
    )


# ============================================================================
# Archives
# ============================================================================


def safe_extract(archive: Path, output: Path, *, max_bytes: int = 20_000_000_000) -> None:
    root = output.resolve()
    with zipfile.ZipFile(archive) as handle:
        if sum(info.file_size for info in handle.infolist()) > max_bytes:
            raise ValueError("Слишком большой распакованный архив")
        for info in handle.infolist():
            target = (root / info.filename).resolve()
            if Path(info.filename).is_absolute() or not target.is_relative_to(root):
                raise ValueError(f"Небезопасный путь в ZIP: {info.filename}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Символические ссылки в ZIP не поддерживаются")
        handle.extractall(root)

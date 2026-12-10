"""Основные утилиты для работы с аудио: чтение/запись, STFT, смешивание с SNR."""

from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from denoise_lab import SAMPLE_RATE


# ============================================================================
# Audio I/O and validation
# ============================================================================


def validate_audio(audio: np.ndarray, *, name: str = "audio") -> np.ndarray:
    audio = np.asarray(audio)
    if audio.ndim != 1 or not len(audio):
        raise ValueError(f"{name}: ожидается непустой mono-массив (N,), получено {audio.shape}")
    if not np.issubdtype(audio.dtype, np.number) or np.iscomplexobj(audio):
        raise ValueError(f"{name}: ожидаются вещественные числа")
    if not np.isfinite(audio).all():
        raise ValueError(f"{name}: NaN/Inf недопустимы")
    return audio.astype(np.float32, copy=False)


def read_audio(path: Path, *, convert: bool = False) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if not convert and (sr != SAMPLE_RATE or audio.shape[1] != 1):
        raise ValueError(
            f"{path}: нужен mono WAV {SAMPLE_RATE} Hz; получено {sr} Hz, {audio.shape[1]} каналов. Используйте scripts/import_audio.py"
        )
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        factor = gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // factor, sr // factor)
    return validate_audio(audio, name=str(path))


def write_audio(path: Path, audio: np.ndarray) -> None:
    audio = validate_audio(audio)
    if np.max(np.abs(audio)) > 1.00001:
        raise ValueError(
            f"{path}: выход за [-1, 1]; clipping/нормализация не выполняются автоматически"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SAMPLE_RATE, subtype="FLOAT")


def audio_stats(audio: np.ndarray) -> dict:
    audio = validate_audio(audio)
    return {
        "samples": len(audio),
        "duration_s": len(audio) / SAMPLE_RATE,
        "peak": float(np.max(np.abs(audio))),
        "rms": float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))),
        "near_clipping_fraction": float(np.mean(np.abs(audio) >= 0.999)),
    }


# ============================================================================
# Mixing with SNR
# ============================================================================


def active_mask(clean: np.ndarray, threshold_db: float = -40.0) -> np.ndarray:
    clean = validate_audio(clean)
    peak = float(np.max(np.abs(clean)))
    if peak < 1e-7:
        raise ValueError("Чистая запись пуста или практически тиха")
    return np.abs(clean) >= peak * 10.0 ** (threshold_db / 20.0)


def mix_at_snr(
    clean: np.ndarray, noise: np.ndarray, snr_db: float
) -> tuple[np.ndarray, np.ndarray, dict]:
    clean = validate_audio(clean, name="clean")
    noise = validate_audio(noise, name="noise")
    if clean.shape != noise.shape or not np.isfinite(snr_db):
        raise ValueError("Нужны одинаковая длина clean/noise и конечный SNR")
    mask = active_mask(clean)
    speech_power = float(np.mean(clean[mask].astype(np.float64) ** 2))
    noise_power = float(np.mean(noise[mask].astype(np.float64) ** 2))
    if noise_power < 1e-16:
        raise ValueError("Шум имеет нулевую мощность на активной речи")
    alpha = np.sqrt(speech_power / (noise_power * 10.0 ** (snr_db / 10.0)))
    noisy = clean.astype(np.float64) + alpha * noise
    gain = min(1.0, 0.98 / max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean))), 1e-12))
    return (
        (noisy * gain).astype(np.float32),
        (clean * gain).astype(np.float32),
        {
            "snr_db": float(snr_db),
            "noise_scale": float(alpha),
            "joint_gain": float(gain),
            "snr_definition": "power on clean samples within 40 dB of clean peak",
        },
    )


# ============================================================================
# Spectral transforms (STFT/ISTFT)
# ============================================================================


@dataclass(frozen=True)
class STFTConfig:
    n_fft: int = 512
    hop_length: int = 128

    def __post_init__(self):
        if self.n_fft < 4 or not 0 < self.hop_length <= self.n_fft // 2:
            raise ValueError("Нужно n_fft >= 4 и 0 < hop_length <= n_fft/2")

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_STFT = STFTConfig()


def stft(waveform: torch.Tensor, config: STFTConfig = DEFAULT_STFT) -> torch.Tensor:
    """(samples,) -> complex (frames, frequencies). Поддерживает короткие WAV."""
    if waveform.ndim != 1 or waveform.numel() == 0 or not waveform.is_floating_point():
        raise ValueError("Ожидается непустой floating-point tensor (samples,)")
    window = torch.hann_window(config.n_fft, device=waveform.device, dtype=waveform.dtype)
    return torch.stft(
        waveform,
        config.n_fft,
        config.hop_length,
        window=window,
        center=True,
        pad_mode="constant",
        return_complex=True,
    ).transpose(0, 1)


def istft(spectrum: torch.Tensor, length: int, config: STFTConfig = DEFAULT_STFT) -> torch.Tensor:
    """complex (frames, frequencies) -> (samples,) с исходной длиной."""
    if spectrum.ndim != 2 or not spectrum.is_complex() or length <= 0:
        raise ValueError("Нужны комплексный спектр (frames, frequencies) и length > 0")
    if spectrum.shape[1] != config.n_fft // 2 + 1:
        raise ValueError("Число частот не соответствует n_fft")
    window = torch.hann_window(config.n_fft, device=spectrum.device, dtype=spectrum.real.dtype)
    return torch.istft(
        spectrum.transpose(0, 1),
        config.n_fft,
        config.hop_length,
        window=window,
        center=True,
        length=length,
    )


def frame_context(features: torch.Tensor, left: int = 0, right: int = 0) -> torch.Tensor:
    if features.ndim != 2 or features.shape[0] == 0 or left < 0 or right < 0:
        raise ValueError("Нужен непустой (T,F), left/right >= 0")
    padded = F.pad(features.T.unsqueeze(0), (left, right), mode="replicate").squeeze(0).T
    return torch.cat([padded[i : i + len(features)] for i in range(left + right + 1)], dim=1)

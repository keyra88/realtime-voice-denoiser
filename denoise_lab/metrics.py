import numpy as np
from pystoi import stoi

from denoise_lab import SAMPLE_RATE
from denoise_lab.core import validate_audio


def _pair(reference, estimate):
    reference = validate_audio(reference, name="reference").astype(np.float64)
    estimate = validate_audio(estimate, name="estimate").astype(np.float64)
    if reference.shape != estimate.shape:
        raise ValueError(f"Несовпадение длины: {reference.shape} и {estimate.shape}")
    if np.mean(reference**2) < 1e-12:
        raise ValueError("Референс почти тихий: речевые метрики не определены")
    return reference, estimate


def snr(reference, estimate) -> float:
    reference, estimate = _pair(reference, estimate)
    ratio = np.sum(reference**2) / max(float(np.sum((reference - estimate) ** 2)), 1e-20)
    return float(np.clip(10 * np.log10(max(ratio, 1e-20)), -80, 80))


def si_sdr(reference, estimate) -> float:
    reference, estimate = _pair(reference, estimate)
    reference = reference - reference.mean()
    estimate = estimate - estimate.mean()
    reference_power = float(reference @ reference)
    if reference_power < 1e-12:
        raise ValueError("Референс не содержит переменной составляющей")
    if float(estimate @ estimate) < 1e-12:
        return -80.0  # Тишина на выходе не считается качественным восстановлением.
    target = (float(estimate @ reference) / reference_power) * reference
    error = estimate - target
    ratio = float(target @ target) / max(float(error @ error), 1e-20)
    return float(np.clip(10 * np.log10(max(ratio, 1e-20)), -80, 80))


def score_pair(clean, noisy, enhanced, *, compute_stoi: bool = True) -> dict:
    clean, noisy = _pair(clean, noisy)
    _, enhanced = _pair(clean, enhanced)
    result = {
        "snr_input_db": snr(clean, noisy),
        "snr_output_db": snr(clean, enhanced),
        "si_sdr_input_db": si_sdr(clean, noisy),
        "si_sdr_output_db": si_sdr(clean, enhanced),
        "mse": float(np.mean((clean - enhanced) ** 2)),
        "rms_gain": float(np.sqrt(np.mean(enhanced**2) / np.mean(clean**2))),
    }
    result["snr_improvement_db"] = result["snr_output_db"] - result["snr_input_db"]
    result["si_sdr_improvement_db"] = result["si_sdr_output_db"] - result["si_sdr_input_db"]
    if compute_stoi:
        if len(clean) < SAMPLE_RATE:
            raise ValueError("Для оценки STOI используйте записи длительностью не менее 1 секунды")
        result["stoi_input"] = float(stoi(clean, noisy, SAMPLE_RATE, extended=False))
        result["stoi_output"] = float(stoi(clean, enhanced, SAMPLE_RATE, extended=False))
        result["stoi_improvement"] = result["stoi_output"] - result["stoi_input"]
    if not all(np.isfinite(x) for x in result.values()):
        raise ValueError("Метрика не является конечным числом")
    return result

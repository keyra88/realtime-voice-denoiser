import json

import pytest
from conftest import FixtureNoise, technical_signal

from denoise_lab import IdentityModel, write_audio
from scripts.extras.import_audio import import_directory
from scripts.personal_test import run_personal


def test_personal_requires_actual_recording_budget(tmp_path):
    write_audio(tmp_path / "clean_raw" / "one.wav", technical_signal(2))
    write_audio(tmp_path / "real_raw" / "one.wav", technical_signal(2))
    clean = import_directory(tmp_path / "clean_raw", tmp_path / "clean", "clean")
    real = import_directory(tmp_path / "real_raw", tmp_path / "real", "noisy")
    with pytest.raises(ValueError, match="30 секунд"):
        run_personal(IdentityModel(), FixtureNoise(), clean, real, tmp_path / "out")


def test_personal_three_modes_and_no_reference_metrics_for_real(tmp_path, monkeypatch):
    for i in range(3):
        write_audio(tmp_path / "clean_raw" / f"{i}.wav", technical_signal(10.1, 150 + i * 20))
    for i in range(2):
        write_audio(tmp_path / "real_raw" / f"{i}.wav", technical_signal(5.1, 180 + i * 20))
    clean = import_directory(tmp_path / "clean_raw", tmp_path / "clean", "clean")
    real = import_directory(tmp_path / "real_raw", tmp_path / "real", "noisy")
    # Встроенный HTML отдельно проверяется в test_pipeline; не рисуем 14 графиков здесь.
    monkeypatch.setattr("scripts.personal_test.make_listening_report", lambda *a, **k: None)
    summary = run_personal(IdentityModel(), FixtureNoise(), clean, real, tmp_path / "out")
    assert summary["real_noisy_metrics"] is None
    assert summary["synthetic_metrics"]["mean"]["si_sdr_improvement_db"] == 0
    assert summary["preservation_metrics"]["mean"]["mse"] == 0
    assert len(list((tmp_path / "out" / "real_enhanced").glob("*.wav"))) == 2
    assert not (tmp_path / "out" / "real_metrics").exists()
    saved = json.loads((tmp_path / "out" / "personal_summary.json").read_text())
    assert len(saved["clean_recordings"]) == 3

import json
import zipfile

import numpy as np
import pytest
from conftest import FixtureNoise

from denoise_lab import (
    IdentityModel,
    evaluate,
    make_listening_report,
    predict_manifest,
    read_audio,
    read_manifest,
    resolve_audio,
    safe_extract,
    validate_predictions,
    write_audio,
    write_manifest,
)
from denoise_lab.metrics import si_sdr
from scripts.make_pairs import make_pairs


def test_identity_end_to_end_has_zero_improvement(paired_manifest, tmp_path):
    predictions = tmp_path / "predictions"
    timing = predict_manifest(IdentityModel(), paired_manifest, predictions)
    assert timing["files"] == 1 and timing["real_time_factor"] >= 0
    result = evaluate(paired_manifest, predictions, tmp_path / "metrics")
    means = result["overall"]["mean"]
    assert means["snr_improvement_db"] == pytest.approx(0, abs=1e-8)
    assert means["si_sdr_improvement_db"] == pytest.approx(0, abs=1e-8)
    assert means["stoi_improvement"] == pytest.approx(0, abs=1e-8)
    assert (tmp_path / "metrics" / "per_file.csv").is_file()


def test_rejects_wrong_length_and_extra_files(paired_manifest, tmp_path):
    predictions = tmp_path / "predictions"
    predict_manifest(IdentityModel(), paired_manifest, predictions)
    audio = read_audio(predictions / "example.wav")
    write_audio(predictions / "example.wav", audio[:-1])
    with pytest.raises(ValueError, match="длина"):
        validate_predictions(paired_manifest, predictions)
    write_audio(predictions / "example.wav", audio)
    write_audio(predictions / "extra.wav", audio)
    with pytest.raises(ValueError, match="extra"):
        validate_predictions(paired_manifest, predictions)


def test_evaluation_cannot_score_noisy_only_test(paired_manifest, tmp_path):
    rows = read_manifest(paired_manifest)
    del rows[0]["clean"]
    public = tmp_path / "test.jsonl"
    write_manifest(public, rows)
    predict_manifest(IdentityModel(), public, tmp_path / "out")
    with pytest.raises(ValueError, match="нет поля clean"):
        evaluate(public, tmp_path / "out", tmp_path / "metrics")


def test_mutating_model_is_rejected(paired_manifest, tmp_path):
    class Mutating:
        def denoise(self, waveform, sample_rate):
            waveform[:] = 0
            return waveform

    with pytest.raises(ValueError, match="изменил"):
        predict_manifest(Mutating(), paired_manifest, tmp_path / "out")


def test_silence_is_not_a_successful_si_sdr_estimate():
    clean = np.sin(np.arange(32000) * 0.1).astype(np.float32)
    assert si_sdr(clean, np.zeros_like(clean)) == -80
    assert si_sdr(clean, clean) == 80
    assert si_sdr(clean, clean * 0.3) > 75


def test_html_embeds_audio_without_external_requests(paired_manifest, tmp_path):
    predict_manifest(IdentityModel(), paired_manifest, tmp_path / "out")
    target = tmp_path / "listening.html"
    make_listening_report(paired_manifest, tmp_path / "out", target)
    text = target.read_text()
    assert text.count("data:audio/wav;base64,") == 3
    assert "data:image/png;base64," in text
    assert "http://" not in text and "https://" not in text


def test_fixed_pairs_repeat_exactly(paired_manifest, tmp_path):
    clean_manifest = tmp_path / "clean.jsonl"
    write_manifest(
        clean_manifest, [{"id": "one", "clean": "source/clean.wav", "speaker_id": "p001"}]
    )
    manifests = [
        make_pairs(clean_manifest, tmp_path / name, FixtureNoise(), seed=9, snrs=[0, 10])
        for name in ["first", "second"]
    ]
    for a, b in zip(read_manifest(manifests[0]), read_manifest(manifests[1]), strict=True):
        np.testing.assert_array_equal(
            read_audio(resolve_audio(manifests[0], a, "noisy")),
            read_audio(resolve_audio(manifests[1], b, "noisy")),
        )


def test_manifest_and_archive_path_traversal_are_rejected(tmp_path):
    (tmp_path / "bad.jsonl").write_text(json.dumps({"id": "../escape", "noisy": "a.wav"}))
    with pytest.raises(ValueError):
        read_manifest(tmp_path / "bad.jsonl")
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../escape.txt", "not allowed")
    with pytest.raises(ValueError, match="Небезопасный"):
        safe_extract(archive, tmp_path / "unpacked")
    assert not (tmp_path / "escape.txt").exists()

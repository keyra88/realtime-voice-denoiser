import pytest
import torch

from denoise_lab import STFTConfig, frame_context, istft, stft


@pytest.mark.parametrize("length", [1, 127, 511, 1000, 16000])
def test_stft_roundtrip_preserves_short_and_long_waveforms(length):
    waveform = torch.randn(length, generator=torch.Generator().manual_seed(3))
    reconstructed = istft(stft(waveform), length)
    assert reconstructed.shape == waveform.shape
    torch.testing.assert_close(waveform, reconstructed, atol=1e-5, rtol=1e-5)


def test_context_orders_frames_and_repeats_edges():
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    context = frame_context(features, left=1, right=1)
    torch.testing.assert_close(context[0], torch.tensor([1.0, 2.0, 1.0, 2.0, 3.0, 4.0]))
    torch.testing.assert_close(context[-1], torch.tensor([3.0, 4.0, 5.0, 6.0, 5.0, 6.0]))
    assert frame_context(features[:1], 2, 2).shape == (1, 10)


def test_spectral_operations_allow_backpropagation():
    waveform = torch.randn(1000, requires_grad=True)
    stft(waveform).abs().square().mean().backward()
    assert waveform.grad is not None and torch.isfinite(waveform.grad).all()


def test_invalid_hop_is_rejected():
    with pytest.raises(ValueError):
        STFTConfig(n_fft=512, hop_length=512)

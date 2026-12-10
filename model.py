import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from denoise_lab import (
    SAMPLE_RATE,
    STFTConfig,
    frame_context,
    istft,
    mix_at_snr,
    read_audio,
    read_manifest,
    resolve_audio,
    stft,
    validate_audio,
)
from noise import NoiseGenerator

class FFNBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_sizes: list[int],
        dropout: float = 0.0,
    ):
        super().__init__()
        layers = []
        prev_dim = in_features
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, out_features))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNBlock(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: list[int] | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if channels is None:
            channels = [32, 64, 32]

        layers = []
        prev_c = in_channels
        for c in channels:
            layers.append(
                nn.Conv2d(prev_c, c, kernel_size=(5, 5), padding=(2, 2))
            )
            layers.append(nn.BatchNorm2d(c))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout2d(p=dropout))
            prev_c = c

        layers.append(nn.Conv2d(prev_c, out_channels, kernel_size=(1, 1)))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class Model:
    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})
        self.architecture = self.config.get("architecture", "ffn").lower()
        self.stft_cfg = STFTConfig(
            n_fft=self.config.get("stft", {}).get("n_fft", 512),
            hop_length=self.config.get("stft", {}).get("hop_length", 128),
        )
        self.num_freqs = self.stft_cfg.n_fft // 2 + 1 

        ctx = self.config.get("context", {})
        self.ctx_left = int(ctx.get("left", 5))
        self.ctx_right = int(ctx.get("right", 5))
        self.ctx_len = self.ctx_left + self.ctx_right + 1
        self.ffn_in_dim = self.num_freqs * self.ctx_len

        self.net: nn.Module | None = None
        self.feat_mean: torch.Tensor | None = None
        self.feat_std: torch.Tensor | None = None
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

        if self.config:
            self._build_network()

    def _build_network(self) -> None:
        hidden_sizes = self.config.get("hidden_sizes", [256, 128])
        dropout = float(self.config.get("dropout", 0.0))

        if self.architecture == "ffn":
            self.net = FFNBlock(
                in_features=self.ffn_in_dim,
                out_features=self.num_freqs,
                hidden_sizes=hidden_sizes,
                dropout=dropout,
            )
        elif self.architecture == "cnn":
            cnn_channels = self.config.get("cnn_channels", [32, 64, 32])
            self.net = CNNBlock(
                in_channels=1,
                out_channels=1,
                channels=cnn_channels,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Неизвестная архитектура: {self.architecture}")

    def _extract_log_mag(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spec = stft(waveform, self.stft_cfg) 
        mag = spec.abs()
        log_mag = torch.log(mag + 1e-5)
        return spec, log_mag

    def _prepare_features(self, log_mag: torch.Tensor) -> torch.Tensor:
        if self.feat_mean is not None and self.feat_std is not None:
            norm_feat = (log_mag - self.feat_mean) / (self.feat_std + 1e-5)
        else:
            norm_feat = log_mag

        if self.architecture == "ffn":
            return frame_context(norm_feat, left=self.ctx_left, right=self.ctx_right)
        elif self.architecture == "cnn":
            return norm_feat.unsqueeze(0).unsqueeze(0)
        return norm_feat

    def _predict_mask(self, norm_feat: torch.Tensor) -> torch.Tensor:
        if self.net is None:
            raise RuntimeError("Сеть не инициализирована")

        if self.architecture == "ffn":
            mask = self.net(norm_feat)  
        elif self.architecture == "cnn":
            mask = self.net(norm_feat).squeeze(0).squeeze(0)  
        else:
            raise ValueError(self.architecture)
        return mask

    def fit(self, train_files: list[Path], val_files: list[Path], config: dict) -> None:
        self.config = dict(config)
        self.architecture = self.config.get("architecture", "ffn").lower()
        self._build_network()
        assert self.net is not None

        threads = int(self.config.get("torch_threads", 4))
        torch.set_num_threads(threads)

        seed = int(self.config.get("seed", 42))
        torch.manual_seed(seed)
        np_rng = np.random.default_rng(seed)

        epochs = int(self.config.get("epochs", 10))
        lr = float(self.config.get("learning_rate", 1e-3))
        weight_decay = float(self.config.get("weight_decay", 0.0))
        opt_name = self.config.get("optimizer", "adam").lower()

        if opt_name == "adam":
            optimizer = torch.optim.Adam(
                self.net.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif opt_name == "adamw":
            optimizer = torch.optim.AdamW(
                self.net.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif opt_name == "sgd":
            optimizer = torch.optim.SGD(
                self.net.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Неизвестный оптимизатор: {opt_name}")

        noise_gen = NoiseGenerator(self.config.get("noise"))

        print(f"Вычисление нормализационных статистик по выборке ({min(len(train_files), 100)} файлов)...")
        sample_log_mags = []
        for path in train_files[:100]:
            audio = read_audio(path)
            _, lm = self._extract_log_mag(torch.from_numpy(audio))
            sample_log_mags.append(lm)
        all_lm = torch.cat(sample_log_mags, dim=0)
        self.feat_mean = all_lm.mean(dim=0, keepdim=True) 
        self.feat_std = all_lm.std(dim=0, keepdim=True).clamp_min(1e-4)

        val_pairs = []
        val_manifest_path = self.config.get("val_manifest")
        if val_manifest_path and Path(val_manifest_path).exists():
            v_manifest = Path(val_manifest_path)
            rows = read_manifest(v_manifest)
            for r in rows[:30]:
                noisy_p = resolve_audio(v_manifest, r, "noisy")
                clean_p = resolve_audio(v_manifest, r, "clean")
                val_pairs.append((read_audio(noisy_p), read_audio(clean_p)))
        else:
            for p in val_files[:30]:
                clean = read_audio(p)
                noise = noise_gen.generate(len(clean), SAMPLE_RATE, np_rng)
                noisy, target, _ = mix_at_snr(clean, noise, 5.0)
                val_pairs.append((noisy, target))

        print(f"Старт обучения [{self.architecture.upper()}]: {epochs} эпох, {len(train_files)} аудио в train, {len(val_pairs)} пар в val")
        best_val_loss = float("inf")
        best_state = None

        snr_candidates = [-5.0, 0.0, 5.0, 10.0, 15.0]
        chunk_frames = 128 
        chunk_samples = (chunk_frames - 1) * self.stft_cfg.hop_length + self.stft_cfg.n_fft
        batch_size = int(self.config.get("batch_size", 32))
        steps_per_epoch = int(self.config.get("steps_per_epoch", 50))

        for epoch in range(1, epochs + 1):
            self.net.train()
            train_losses = []

            perm = np_rng.permutation(len(train_files))

            for step in range(steps_per_epoch):
                batch_feats = []
                batch_masks = []

                for _ in range(batch_size):
                    file_idx = int(perm[(step * batch_size + _) % len(train_files)])
                    clean_full = read_audio(train_files[file_idx])

                    if len(clean_full) > chunk_samples:
                        start_idx = int(np_rng.integers(0, len(clean_full) - chunk_samples))
                        clean_chunk = clean_full[start_idx : start_idx + chunk_samples]
                    else:
                        clean_chunk = clean_full

                    snr = float(np_rng.choice(snr_candidates))
                    noise = noise_gen.generate(len(clean_chunk), SAMPLE_RATE, np_rng)
                    try:
                        noisy, target, _ = mix_at_snr(clean_chunk, noise, snr)
                    except ValueError:
                        continue

                    with torch.no_grad():
                        t_noisy = torch.from_numpy(noisy)
                        t_target = torch.from_numpy(target)
                        spec_x, lm_x = self._extract_log_mag(t_noisy)
                        spec_s, _ = self._extract_log_mag(t_target)

                        target_mask = (spec_s.abs() / (spec_x.abs() + 1e-7)).clamp(0.0, 1.0)
                        norm_feat = (lm_x - self.feat_mean) / (self.feat_std + 1e-5)

                    if self.architecture == "ffn":
                        ctx_feat = frame_context(
                            norm_feat, left=self.ctx_left, right=self.ctx_right
                        )
                        batch_feats.append(ctx_feat)
                        batch_masks.append(target_mask)
                    elif self.architecture == "cnn":
                        if len(norm_feat) >= chunk_frames:
                            batch_feats.append(norm_feat[:chunk_frames])
                            batch_masks.append(target_mask[:chunk_frames])

                if not batch_feats:
                    continue

                if self.architecture == "ffn":
                    x_t = torch.cat(batch_feats, dim=0)  
                    y_t = torch.cat(batch_masks, dim=0)  
                    pred = self.net(x_t)
                elif self.architecture == "cnn":
                    x_t = torch.stack(batch_feats, dim=0).unsqueeze(1)  
                    y_t = torch.stack(batch_masks, dim=0).unsqueeze(1) 
                    pred = self.net(x_t)

                loss = F.mse_loss(pred, y_t)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())

            avg_train_loss = float(np.mean(train_losses)) if train_losses else 0.0

            self.net.eval()
            val_losses = []
            with torch.no_grad():
                for noisy_wav, target_wav in val_pairs:
                    t_noisy = torch.from_numpy(noisy_wav)
                    t_target = torch.from_numpy(target_wav)
                    spec_x, lm_x = self._extract_log_mag(t_noisy)
                    spec_s, _ = self._extract_log_mag(t_target)
                    ideal_mask = (spec_s.abs() / (spec_x.abs() + 1e-7)).clamp(0.0, 1.0)

                    feats = self._prepare_features(lm_x)
                    pred_mask = self._predict_mask(feats)
                    v_loss = F.mse_loss(pred_mask, ideal_mask)
                    val_losses.append(v_loss.item())

            avg_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
            self.history["train_loss"].append(avg_train_loss)
            self.history["val_loss"].append(avg_val_loss)

            print(f"Epoch {epoch:02d}/{epochs:02d} | Train MSE: {avg_train_loss:.5f} | Val MSE: {avg_val_loss:.5f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}

        if best_state is not None:
            self.net.load_state_dict(best_state)
            print(f"✓ Загружен лучший checkpoint (Val MSE: {best_val_loss:.5f})")

        self.net.eval()

    def denoise(self, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        clean_input = validate_audio(waveform, name="denoise_input")
        if len(clean_input) == 0:
            return np.zeros(0, dtype=np.float32)

        if self.net is None:
            raise RuntimeError("Модель не обучена и не загружена")

        self.net.eval()
        with torch.no_grad():
            t_wave = torch.from_numpy(clean_input)
            spec_x, lm_x = self._extract_log_mag(t_wave)
            feats = self._prepare_features(lm_x)
            mask = self._predict_mask(feats) 

            spec_hat = mask.to(spec_x.dtype) * spec_x
            out_wave = istft(spec_hat, length=len(clean_input), config=self.stft_cfg)

        out_np = out_wave.cpu().numpy()
        out_np = np.nan_to_num(out_np, nan=0.0, posinf=1.0, neginf=-1.0)
        out_np = np.clip(out_np, -1.0, 1.0)
        return out_np.astype(np.float32)

    def save(self, path: Path) -> None:
        if self.net is None:
            raise RuntimeError("Нечего сохранять: сеть не инициализирована")

        checkpoint = {
            "architecture": self.architecture,
            "config": self.config,
            "state_dict": self.net.state_dict(),
            "feat_mean": self.feat_mean,
            "feat_std": self.feat_std,
            "history": self.history,
            "stft_cfg": self.stft_cfg.to_dict(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: Path) -> "Model":
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(checkpoint["config"])
        model.architecture = checkpoint["architecture"]
        model.feat_mean = checkpoint["feat_mean"]
        model.feat_std = checkpoint["feat_std"]
        model.history = checkpoint.get("history", {"train_loss": [], "val_loss": []})
        stft_dict = checkpoint.get("stft_cfg", {})
        if stft_dict:
            model.stft_cfg = STFTConfig(**stft_dict)

        model._build_network()
        assert model.net is not None
        model.net.load_state_dict(checkpoint["state_dict"])
        model.net.eval()
        return model

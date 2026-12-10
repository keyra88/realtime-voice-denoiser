import numpy as np


class NoiseGenerator:
    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})
        self.families = self.config.get(
            "families", ["white", "colored", "hum", "impulse"]
        )
        weights = self.config.get("weights")
        if weights is not None:
            self.weights = np.array(weights, dtype=np.float64)
            self.weights /= self.weights.sum()
        else:
            self.weights = np.ones(len(self.families), dtype=np.float64) / len(self.families)

        self.mix_prob = float(self.config.get("mix_prob", 0.3))
        self.floor_level = float(self.config.get("floor_level", 1e-3))

    def _generate_white(
        self, num_samples: int, sample_rate: int, rng: np.random.Generator
    ) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=num_samples).astype(np.float32)

    def _generate_colored(
        self, num_samples: int, sample_rate: int, rng: np.random.Generator
    ) -> np.ndarray:
        beta = float(rng.uniform(0.5, 2.0))
        white = rng.normal(0.0, 1.0, size=num_samples).astype(np.float64)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate)
        freqs[0] = freqs[1] if len(freqs) > 1 else 1.0 

        scale = 1.0 / (freqs ** (beta / 2.0))
        scale /= np.sqrt(np.mean(scale**2) + 1e-12)
        colored = np.fft.irfft(spec * scale, n=num_samples)

        colored += self.floor_level * rng.normal(0.0, 1.0, size=num_samples)
        std = np.std(colored)
        if std > 1e-8:
            colored /= std
        return colored.astype(np.float32)

    def _generate_hum(
        self, num_samples: int, sample_rate: int, rng: np.random.Generator
    ) -> np.ndarray:
        base_f0 = float(rng.choice([50.0, 60.0]))
        f0 = base_f0 + float(rng.uniform(-0.5, 0.5))
        t = np.arange(num_samples, dtype=np.float64) / sample_rate

        hum = np.zeros(num_samples, dtype=np.float64)
        num_harmonics = int(rng.integers(3, 7))
        for k in range(1, num_harmonics + 1):
            phase = float(rng.uniform(0.0, 2 * np.pi))
            amp = (1.0 / k) * float(rng.uniform(0.7, 1.3))
            hum += amp * np.sin(2.0 * np.pi * (k * f0) * t + phase)

        tremolo_f = float(rng.uniform(0.5, 2.0))
        tremolo_depth = float(rng.uniform(0.1, 0.3))
        hum *= 1.0 + tremolo_depth * np.sin(2.0 * np.pi * tremolo_f * t)

        hum += self.floor_level * rng.normal(0.0, 1.0, size=num_samples)
        std = np.std(hum)
        if std > 1e-8:
            hum /= std
        return hum.astype(np.float32)

    def _generate_impulse(
        self, num_samples: int, sample_rate: int, rng: np.random.Generator
    ) -> np.ndarray:
        t = np.arange(num_samples, dtype=np.float64) / sample_rate
        duration_s = max(num_samples / sample_rate, 0.1)

        rate = float(rng.uniform(3.0, 15.0))
        expected_clicks = max(1, int(round(rate * duration_s)))
        num_clicks = int(rng.poisson(expected_clicks))
        num_clicks = max(1, min(num_clicks, int(duration_s * 50)))

        impulse = np.zeros(num_samples, dtype=np.float64)
        click_indices = rng.integers(0, num_samples, size=num_clicks)

        for idx in click_indices:
            len_ms = float(rng.uniform(1.0, 10.0))
            click_len = max(4, int(len_ms * 1e-3 * sample_rate))
            end_idx = min(idx + click_len, num_samples)
            actual_len = end_idx - idx
            if actual_len <= 0:
                continue

            tau = float(rng.uniform(0.0005, 0.003)) * sample_rate
            dt = np.arange(actual_len, dtype=np.float64)
            decay = np.exp(-dt / tau)
            osc_freq = float(rng.uniform(500.0, 3000.0))
            osc = np.sin(2.0 * np.pi * osc_freq * dt / sample_rate)
            amplitude = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.5, 2.0))
            impulse[idx:end_idx] += amplitude * decay * osc

        bg = self.floor_level * rng.normal(0.0, 1.0, size=num_samples)
        impulse += bg
        std = np.std(impulse)
        if std > 1e-8:
            impulse /= std
        return impulse.astype(np.float32)

    def _generate_single_family(
        self, family: str, num_samples: int, sample_rate: int, rng: np.random.Generator
    ) -> np.ndarray:
        if family == "white":
            return self._generate_white(num_samples, sample_rate, rng)
        elif family == "colored":
            return self._generate_colored(num_samples, sample_rate, rng)
        elif family == "hum":
            return self._generate_hum(num_samples, sample_rate, rng)
        elif family == "impulse":
            return self._generate_impulse(num_samples, sample_rate, rng)
        else:
            raise ValueError(f"Неизвестное семейство шума: {family}")

    def generate(
        self, num_samples: int, sample_rate: int, rng: np.random.Generator
    ) -> np.ndarray:
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)

        fam_idx = int(rng.choice(len(self.families), p=self.weights))
        fam = self.families[fam_idx]
        noise = self._generate_single_family(fam, num_samples, sample_rate, rng)

        if len(self.families) > 1 and float(rng.uniform(0.0, 1.0)) < self.mix_prob:
            second_idx = int(rng.choice(len(self.families), p=self.weights))
            second_fam = self.families[second_idx]
            noise_sec = self._generate_single_family(second_fam, num_samples, sample_rate, rng)
            mix_alpha = float(rng.uniform(0.3, 0.7))
            noise = (1.0 - mix_alpha) * noise + mix_alpha * noise_sec

        std = float(np.std(noise))
        if std > 1e-8:
            noise = noise / std

        return noise.astype(np.float32)

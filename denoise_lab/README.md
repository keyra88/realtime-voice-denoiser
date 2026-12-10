# Аудиоутилиты

```python
from denoise_lab import read_audio, mix_at_snr, stft, istft, frame_context
```

| Задача | Функции | Реализация |
| --- | --- | --- |
| Читать и записывать WAV, проверить массив | `read_audio`, `write_audio`, `validate_audio`, `audio_stats` | [core.py](core.py) |
| Добавить шум с заданным SNR | `mix_at_snr` | [core.py](core.py) |
| Получить спектр и восстановить звук | `STFTConfig`, `stft`, `istft` | [core.py](core.py) |
| Объединить признаки соседних окон | `frame_context` | [core.py](core.py) |
| Работать со списками файлов | `read_manifest`, `resolve_audio`, `write_manifest` | [utils.py](utils.py) |
| Обработать записи, измерить время, проверить WAV | `predict_manifest`, `validate_predictions` | [utils.py](utils.py) |
| Посчитать и агрегировать метрики | `evaluate` | [utils.py](utils.py), [metrics.py](metrics.py) |
| Собрать HTML для прослушивания | `make_listening_report` | [utils.py](utils.py) |

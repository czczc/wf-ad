import subprocess
import sys
import os
import numpy as np
from autoencoder import train, get_windows
from config import WINDOW


def test_main_runs_without_error():
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, "main.py"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr


def test_anomalous_window_mse_exceeds_threshold():
    rng = np.random.default_rng(1)
    normal_waveforms = [rng.normal(0, 0.5, 300) for _ in range(4)]
    model, threshold = train(normal_waveforms)

    spike = rng.normal(0, 0.5, WINDOW)
    spike[WINDOW // 4 : WINDOW // 2] += 10.0

    import torch
    with torch.no_grad():
        x = torch.FloatTensor(spike).unsqueeze(0)
        pred = model(x).numpy()
    mse = float(np.mean((spike - pred) ** 2))

    assert mse > threshold

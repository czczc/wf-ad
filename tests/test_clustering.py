import subprocess
import sys
import os
import numpy as np


def test_clustering_runs_without_error():
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, "clustering.py"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr


def test_extract_features_returns_25dim_finite_vector():
    import torch
    from autoencoder import train
    from clustering import extract_features

    rng = np.random.default_rng(7)
    normal_waveforms = [rng.normal(0, 0.5, 300) for _ in range(4)]
    model, _ = train(normal_waveforms)

    window = rng.normal(0, 0.5, 64)
    window[16:32] += 8.0  # spike region

    device = torch.device("cpu")
    feat = extract_features(window, model, device)

    assert feat.shape == (25,)
    assert np.all(np.isfinite(feat))

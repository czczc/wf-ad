import numpy as np
import torch
import pytest
from autoencoder import train, WaveformAutoencoder


def _synthetic_normals(n=4, length=200):
    rng = np.random.default_rng(0)
    return [rng.normal(0, 0.5, length) for _ in range(n)]


def test_train_returns_positive_threshold():
    model, threshold = train(_synthetic_normals())
    assert threshold > 0


def test_get_windows_shape():
    from autoencoder import get_windows
    from config import WINDOW, STEP
    series = np.zeros(300)
    windows, starts = get_windows(series)
    expected_n = len(range(0, 300 - WINDOW + 1, STEP))
    assert windows.shape == (expected_n, WINDOW)
    assert len(starts) == expected_n


def test_config_exports():
    import config
    for name in ("WINDOW", "LATENT_DIM", "N", "N_NORMAL", "STEP"):
        assert hasattr(config, name), f"config missing {name}"
        assert getattr(config, name) > 0


def test_normal_reconstruction_below_threshold(trained_model):
    import torch
    model, threshold = trained_model
    rng = np.random.default_rng(2)
    windows = [rng.normal(0, 0.5, 64) for _ in range(20)]
    mses = []
    with torch.no_grad():
        for w in windows:
            pred = model(torch.FloatTensor(w).unsqueeze(0)).numpy()
            mses.append(float(np.mean((w - pred) ** 2)))
    assert np.mean(mses) < threshold


def test_autoencoder_forward_shape():
    window_size = 64
    batch = 8
    model = WaveformAutoencoder(window_size)
    x = torch.zeros(batch, window_size)
    out = model(x)
    assert out.shape == (batch, window_size)

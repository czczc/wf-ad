import numpy as np
import pytest

from config import LATENT_DIM


def test_ae_latent_code_shape_and_finiteness(trained_model, normal_window):
    import torch  # noqa: F401 — only this test needs torch
    from clustering import ae_latent_code

    model, _ = trained_model
    latent, ae_mse = ae_latent_code(normal_window, model)

    assert latent.shape == (LATENT_DIM,)
    assert np.all(np.isfinite(latent))
    assert isinstance(ae_mse, float) and np.isfinite(ae_mse)


def test_statistical_features_shape_and_finiteness():
    from clustering import statistical_features

    rng = np.random.default_rng(2)
    window = rng.normal(0, 1.0, 64)
    feat = statistical_features(window, ae_mse=0.05)

    assert feat.shape == (10,)
    assert np.all(np.isfinite(feat))


def test_statistical_features_zero_window_properties():
    from clustering import statistical_features

    window = np.full(64, 0.05)  # all values < 0.15 threshold; std = 0
    feat = statistical_features(window, ae_mse=0.01)

    assert feat[1] == pytest.approx(0.0, abs=1e-9)   # std
    assert feat[8] == pytest.approx(1.0)              # near_zero_frac


def test_spectral_features_shape_finiteness_and_lf_ratio():
    from clustering import spectral_features

    rng = np.random.default_rng(3)
    window = rng.normal(0, 1.0, 64)
    feat = spectral_features(window)

    assert feat.shape == (3,)
    assert np.all(np.isfinite(feat))
    assert 0.0 <= feat[0] <= 1.0  # lf_ratio


def test_extract_features_shape_and_compositor(trained_model, normal_window):
    from clustering import ae_latent_code, statistical_features, spectral_features, extract_features

    model, _ = trained_model
    latent, ae_mse = ae_latent_code(normal_window, model)
    expected = np.concatenate([
        latent,
        statistical_features(normal_window, ae_mse),
        spectral_features(normal_window),
    ])

    feat = extract_features(normal_window, model)

    assert feat.shape == (25,)
    np.testing.assert_array_equal(feat, expected)

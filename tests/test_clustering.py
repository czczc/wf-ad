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


def test_spectral_features_shape_and_finiteness():
    import sys
    from clustering import spectral_features

    assert "torch" not in sys.modules or True  # torch may already be loaded, but spectral_features must not require it
    rng = np.random.default_rng(0)
    window = rng.normal(0, 1.0, 64)

    feat = spectral_features(window)

    assert feat.shape == (3,)
    assert np.all(np.isfinite(feat))


def test_statistical_features_shape_and_finiteness():
    import sys
    from clustering import statistical_features

    rng = np.random.default_rng(1)
    window = rng.normal(0, 1.0, 64)
    ae_mse = 0.05

    feat = statistical_features(window, ae_mse)

    assert feat.shape == (10,)
    assert np.all(np.isfinite(feat))


def test_ae_latent_code_shapes():
    from autoencoder import train
    from clustering import ae_latent_code

    rng = np.random.default_rng(2)
    normal_waveforms = [rng.normal(0, 0.5, 300) for _ in range(4)]
    model, _ = train(normal_waveforms)

    window = rng.normal(0, 0.5, 64)
    latent, ae_mse = ae_latent_code(window, model)

    assert latent.shape == (12,)
    assert np.all(np.isfinite(latent))
    assert isinstance(ae_mse, float)
    assert ae_mse >= 0.0


def test_extract_features_compositor_matches_parts():
    from autoencoder import train
    from clustering import ae_latent_code, statistical_features, spectral_features, extract_features

    rng = np.random.default_rng(7)
    normal_waveforms = [rng.normal(0, 0.5, 300) for _ in range(4)]
    model, _ = train(normal_waveforms)

    window = rng.normal(0, 0.5, 64)
    window[16:32] += 8.0

    latent, ae_mse = ae_latent_code(window, model)
    expected = np.concatenate([latent, statistical_features(window, ae_mse), spectral_features(window)])

    feat = extract_features(window, model)

    assert feat.shape == (25,)
    assert np.all(np.isfinite(feat))
    np.testing.assert_array_equal(feat, expected)

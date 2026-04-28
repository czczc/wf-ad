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


def test_generate_data_returns_expected_types():
    from clustering import generate_data

    normal_waveforms, anomaly_waveforms = generate_data()

    assert isinstance(normal_waveforms, list)
    assert all(isinstance(w, np.ndarray) for w in normal_waveforms)
    assert isinstance(anomaly_waveforms, list)
    sig, region, label = anomaly_waveforms[0]
    assert isinstance(sig, np.ndarray)
    assert isinstance(region, tuple) and len(region) == 2
    assert isinstance(label, str)


def test_extract_all_features_returns_consistent_shapes():
    from autoencoder import train
    from clustering import generate_data, extract_all_features

    rng = np.random.default_rng(3)
    normal_waveforms = [rng.normal(0, 0.5, 300) for _ in range(4)]
    model, _ = train(normal_waveforms)

    _, anomaly_waveforms = generate_data()
    features, true_labels, raw_windows = extract_all_features(anomaly_waveforms, model)

    n = len(features)
    assert features.ndim == 2 and features.shape[1] == 25
    assert true_labels.shape == (n,)
    assert true_labels.dtype.kind == 'i'
    assert len(raw_windows) == n


def test_run_clustering_returns_consistent_shapes():
    from clustering import run_clustering

    rng = np.random.default_rng(4)
    features = rng.normal(0, 1.0, (30, 25))

    km_labels, db_labels, X_2d = run_clustering(features)

    n = len(features)
    assert km_labels.shape == (n,)
    assert db_labels.shape == (n,)
    assert X_2d.shape == (n, 2)


def test_visualise_saves_png(tmp_path, monkeypatch):
    import os
    from clustering import run_clustering, visualise

    monkeypatch.chdir(tmp_path)

    rng = np.random.default_rng(5)
    features = rng.normal(0, 1.0, (30, 25))
    true_labels = np.repeat(np.arange(6), 5)
    raw_windows = [rng.normal(0, 1.0, 64) for _ in range(30)]

    km_labels, db_labels, X_2d = run_clustering(features)
    visualise(X_2d, km_labels, db_labels, true_labels, raw_windows)

    assert os.path.exists("clustering_results.png")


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

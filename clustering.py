"""
Waveform anomaly categorization via unsupervised clustering.

Pipeline:
  1. Generate normal + 6 labelled anomaly types
  2. Train autoencoder on normal windows
  3. Extract feature vectors from anomalous windows
     (AE latent code + statistical + spectral)
  4. Run DBSCAN and KMeans, evaluate against ground-truth labels
  5. Visualise: PCA scatter, cluster purity, per-cluster example waveforms
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch

from scipy.signal import welch
from scipy.stats import kurtosis, skew

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

from config import WINDOW, LATENT_DIM, N, N_NORMAL, STEP
from autoencoder import WaveformAutoencoder, get_windows, train

np.random.seed(42)
torch.manual_seed(42)

N_EACH = 12       # number of waveform instances per anomaly type

ANOMALY_TYPES = [
    "baseline_jump",
    "high_noise",
    "dead_channel",
    "spike_burst",
    "oscillation_burst",
    "ramp_drift",
]


# ─────────────────────────────────────────────
# 1. DATA GENERATION
# ─────────────────────────────────────────────

def make_normal(n=N):
    """Gaussian noise, slightly randomised amplitude and mean."""
    amp = np.random.uniform(0.3, 0.7)
    mean = np.random.uniform(-0.2, 0.2)
    return np.random.normal(mean, amp, n)


def make_baseline_jump(n=N):
    """Sudden DC offset for a contiguous region."""
    sig = make_normal(n)
    start = np.random.randint(n // 4, 3 * n // 4)
    length = np.random.randint(80, 300)
    end = min(start + length, n)
    sig[start:end] += np.random.uniform(3.0, 7.0) * np.random.choice([-1, 1])
    return sig, (start, end)


def make_high_noise(n=N):
    """Elevated noise variance for a contiguous region."""
    sig = make_normal(n)
    start = np.random.randint(n // 4, 3 * n // 4)
    length = np.random.randint(80, 250)
    end = min(start + length, n)
    sig[start:end] = np.random.normal(0, np.random.uniform(2.5, 5.0), end - start)
    return sig, (start, end)


def make_dead_channel(n=N):
    """Signal flat-lines to near zero."""
    sig = make_normal(n)
    start = np.random.randint(n // 4, 3 * n // 4)
    length = np.random.randint(80, 250)
    end = min(start + length, n)
    sig[start:end] = np.random.normal(0, 0.02, end - start)  # near-zero
    return sig, (start, end)


def make_spike_burst(n=N):
    """Random sparse large-amplitude spikes."""
    sig = make_normal(n)
    start = np.random.randint(n // 4, 3 * n // 4)
    length = np.random.randint(80, 250)
    end = min(start + length, n)
    n_spikes = np.random.randint(5, 20)
    spike_locs = np.random.randint(start, end, n_spikes)
    sig[spike_locs] += np.random.uniform(5, 10, n_spikes) * np.random.choice([-1, 1], n_spikes)
    return sig, (start, end)


def make_oscillation_burst(n=N):
    """Sinusoidal burst at an unusual frequency."""
    sig = make_normal(n)
    start = np.random.randint(n // 4, 3 * n // 4)
    length = np.random.randint(80, 250)
    end = min(start + length, n)
    t = np.arange(end - start)
    freq = np.random.uniform(0.05, 0.25)   # cycles per sample
    amp = np.random.uniform(2.0, 4.0)
    sig[start:end] += amp * np.sin(2 * np.pi * freq * t)
    return sig, (start, end)


def make_ramp_drift(n=N):
    """Slow linear drift over the whole waveform."""
    sig = make_normal(n)
    slope = np.random.uniform(0.003, 0.008) * np.random.choice([-1, 1])
    drift = slope * np.arange(n)
    # inject into a broad central region so there is a clear anomalous segment
    start = np.random.randint(n // 6, n // 4)
    end = min(start + np.random.randint(300, 600), n)
    sig[start:end] += drift[start:end] - drift[start]
    return sig, (start, end)


GENERATORS = {
    "baseline_jump": make_baseline_jump,
    "high_noise": make_high_noise,
    "dead_channel": make_dead_channel,
    "spike_burst": make_spike_burst,
    "oscillation_burst": make_oscillation_burst,
    "ramp_drift": make_ramp_drift,
}


# ─────────────────────────────────────────────
# 2. SLIDING WINDOW HELPERS
# ─────────────────────────────────────────────

def windows_in_region(starts, w, region_start, region_end):
    """Bool mask: True if window overlaps with the anomaly region."""
    window_end = starts + w
    return (window_end > region_start) & (starts < region_end)


# ─────────────────────────────────────────────
# 3. FEATURE EXTRACTION
# ─────────────────────────────────────────────

def low_freq_power_ratio(window, cutoff_fraction=0.15):
    _, psd = welch(window, nperseg=len(window))
    cutoff = max(1, int(cutoff_fraction * len(psd)))
    return float(np.sum(psd[:cutoff]) / (np.sum(psd) + 1e-12))


def ae_latent_code(window, model):
    """Run one forward pass; return (latent (12,), ae_mse scalar)."""
    dev = next(model.parameters()).device
    t = torch.FloatTensor(window).unsqueeze(0).to(dev)
    with torch.no_grad():
        latent = model.encoder(t).cpu().numpy().flatten()
        recon  = model.decoder(model.encoder(t)).cpu().numpy().flatten()
    ae_mse = float(np.mean((window - recon) ** 2))
    return latent, ae_mse


def statistical_features(window, ae_mse) -> np.ndarray:
    """10-dim statistical feature vector."""
    half = len(window) // 2
    slope = float(np.polyfit(np.arange(len(window)), window, 1)[0])
    var_first  = float(np.var(window[:half]) + 1e-12)
    var_second = float(np.var(window[half:]) + 1e-12)
    local_var_ratio = float(np.log(var_second / var_first))
    abs_mean = float(np.mean(np.abs(window)))
    near_zero_frac = float(np.mean(np.abs(window) < 0.15))
    return np.array([
        float(np.mean(window)),
        float(np.std(window)),
        float(kurtosis(window)),
        float(skew(window)),
        float(np.ptp(window)),
        slope,
        local_var_ratio,
        abs_mean,
        near_zero_frac,
        float(np.log(ae_mse + 1e-8)),
    ])


def spectral_features(window) -> np.ndarray:
    """3-dim spectral feature vector: [lf_ratio, dom_freq, spectral_entropy]"""
    freqs, psd = welch(window, nperseg=len(window))
    lf_ratio = low_freq_power_ratio(window)
    dom_freq = float(freqs[np.argmax(psd)])
    spectral_entropy = float(-np.sum((psd / (psd.sum() + 1e-12)) *
                                      np.log(psd / (psd.sum() + 1e-12) + 1e-12)))
    return np.array([lf_ratio, dom_freq, spectral_entropy])


def extract_features(window, model) -> np.ndarray:
    """25-dim feature: [latent(12) | stats(10) | spectral(3)]"""
    latent, ae_mse = ae_latent_code(window, model)
    return np.concatenate([latent, statistical_features(window, ae_mse), spectral_features(window)])


def cluster_purity(true_labels, pred_labels):
    """Fraction of points in the majority true-class within each predicted cluster."""
    from collections import Counter
    total, correct = 0, 0
    for cl in set(pred_labels):
        if cl == -1:
            continue
        mask = pred_labels == cl
        most_common = Counter(true_labels[mask]).most_common(1)[0][1]
        correct += most_common
        total += mask.sum()
    return correct / total if total > 0 else 0.0


LABEL_TO_INT = {name: i for i, name in enumerate(ANOMALY_TYPES)}


def generate_data():
    """Generate normal waveforms and labelled anomaly waveforms."""
    normal_waveforms = [make_normal() for _ in range(N_NORMAL)]
    anomaly_waveforms = []
    for atype, gen in GENERATORS.items():
        for _ in range(N_EACH):
            sig, region = gen()
            anomaly_waveforms.append((sig, region, atype))
    return normal_waveforms, anomaly_waveforms


def visualise(X_2d, km_labels, db_labels, true_labels, raw_windows):
    """Render PCA scatter plots and per-cluster example waveforms; save clustering_results.png."""
    n_db_clusters = len(set(db_labels) - {-1})
    CMAP_TRUE = plt.colormaps["tab10"].resampled(len(ANOMALY_TYPES))
    CMAP_KM   = plt.colormaps["Set1"].resampled(len(ANOMALY_TYPES))
    CMAP_DB   = plt.colormaps["tab20"].resampled(n_db_clusters + 1)

    fig = plt.figure(figsize=(20, 18))
    fig.suptitle("Waveform Anomaly Clustering", fontsize=16, fontweight="bold")
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    for col, (labels, cmap, title) in enumerate([
        (true_labels, CMAP_TRUE, "Ground Truth"),
        (km_labels,   CMAP_KM,   "KMeans"),
        (db_labels,   CMAP_DB,   "DBSCAN  (−1 = noise)"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        unique = sorted(set(labels))
        for uid in unique:
            mask = labels == uid
            label = ANOMALY_TYPES[uid] if (col == 0 and uid >= 0) else str(uid)
            c = "grey" if uid == -1 else cmap(uid % cmap.N)
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=[c] * mask.sum(),
                       s=18, alpha=0.7, label=label)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
        if col == 0:
            ax.legend(fontsize=7, loc="best", markerscale=1.5)

    for col, cluster_id in enumerate(range(min(3, len(ANOMALY_TYPES)))):
        ax = fig.add_subplot(gs[1, col])
        idx = np.where(km_labels == cluster_id)[0]
        if len(idx) == 0:
            ax.set_visible(False)
            continue
        sample_idx = np.random.choice(idx, size=min(6, len(idx)), replace=False)
        for si in sample_idx:
            ax.plot(raw_windows[si], alpha=0.5, linewidth=0.8)
        ax.set_title(f"KMeans cluster {cluster_id} — example windows", fontsize=10)
        ax.set_xlabel("Sample"); ax.set_ylabel("Amplitude")

    for col, cluster_id in enumerate(range(3, min(6, len(ANOMALY_TYPES)))):
        ax = fig.add_subplot(gs[2, col])
        idx = np.where(km_labels == cluster_id)[0]
        if len(idx) == 0:
            ax.set_visible(False)
            continue
        sample_idx = np.random.choice(idx, size=min(6, len(idx)), replace=False)
        for si in sample_idx:
            ax.plot(raw_windows[si], alpha=0.5, linewidth=0.8)
        ax.set_title(f"KMeans cluster {cluster_id} — example windows", fontsize=10)
        ax.set_xlabel("Sample"); ax.set_ylabel("Amplitude")

    plt.savefig("clustering_results.png", dpi=150, bbox_inches="tight")
    print("\nFigure saved → clustering_results.png")
    plt.close(fig)


def run_clustering(features):
    """Scale features, run KMeans + DBSCAN, compute PCA projection.

    Returns (km_labels, db_labels, X_2d).
    """
    X_scaled = StandardScaler().fit_transform(features)
    X_2d = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    km_labels = KMeans(n_clusters=len(ANOMALY_TYPES), random_state=42, n_init=20).fit_predict(X_scaled)
    nn_model = NearestNeighbors(n_neighbors=5)
    nn_model.fit(X_scaled)
    nn_dists, _ = nn_model.kneighbors(X_scaled)
    eps_guess = float(np.percentile(nn_dists[:, -1], 50))
    db_labels = DBSCAN(eps=eps_guess, min_samples=5).fit_predict(X_scaled)
    return km_labels, db_labels, X_2d


def extract_all_features(anomaly_waveforms, model):
    """Extract feature vectors from all anomalous windows.

    Returns (features, true_labels, raw_windows).
    """
    all_features, all_true_labels, all_windows_raw = [], [], []
    for sig, (r_start, r_end), atype in anomaly_waveforms:
        windows, starts = get_windows(sig)
        mask = windows_in_region(starts, WINDOW, r_start, r_end)
        for w in windows[mask]:
            all_features.append(extract_features(w, model))
            all_true_labels.append(LABEL_TO_INT[atype])
            all_windows_raw.append(w)
    return np.array(all_features), np.array(all_true_labels), all_windows_raw


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ─────────────────────────────────────────────
    # 1. GENERATE DATA
    # ─────────────────────────────────────────────
    print("Generating waveforms …")
    normal_waveforms, anomaly_waveforms = generate_data()
    print(f"  {len(normal_waveforms)} normal waveforms")
    print(f"  {len(anomaly_waveforms)} anomaly waveforms  ({N_EACH} × {len(ANOMALY_TYPES)} types)")

    # ─────────────────────────────────────────────
    # 2. TRAIN AUTOENCODER
    # ─────────────────────────────────────────────
    print("\nTraining autoencoder on normal waveforms …")
    model, ae_threshold = train(normal_waveforms)
    print(f"  AE threshold (mean + 3σ): {ae_threshold:.4f}")

    # ─────────────────────────────────────────────
    # 3. EXTRACT FEATURES
    # ─────────────────────────────────────────────
    print("\nExtracting features from anomalous windows …")
    all_features, all_true_labels, all_windows_raw = extract_all_features(anomaly_waveforms, model)
    print(f"  Total anomalous windows: {len(all_features)}")
    for i, name in enumerate(ANOMALY_TYPES):
        print(f"    {name}: {(all_true_labels == i).sum()}")

    # ─────────────────────────────────────────────
    # 4. CLUSTERING
    # ─────────────────────────────────────────────
    km_labels, db_labels, X_2d = run_clustering(all_features)
    n_db_clusters = len(set(db_labels) - {-1})
    n_db_noise = (db_labels == -1).sum()
    print(f"\nDBSCAN: {n_db_clusters} clusters, {n_db_noise} noise points")

    km_purity = cluster_purity(all_true_labels, km_labels)
    db_purity = cluster_purity(all_true_labels, db_labels)
    km_ari = adjusted_rand_score(all_true_labels, km_labels)
    db_ari = adjusted_rand_score(all_true_labels[db_labels != -1], db_labels[db_labels != -1])
    km_nmi = normalized_mutual_info_score(all_true_labels, km_labels)
    db_nmi = normalized_mutual_info_score(all_true_labels[db_labels != -1],
                                           db_labels[db_labels != -1])

    print(f"\n{'Metric':<25} {'KMeans':>10} {'DBSCAN':>10}")
    print("-" * 47)
    print(f"{'Purity':<25} {km_purity:>10.3f} {db_purity:>10.3f}")
    print(f"{'Adjusted Rand Index':<25} {km_ari:>10.3f} {db_ari:>10.3f}")
    print(f"{'NMI':<25} {km_nmi:>10.3f} {db_nmi:>10.3f}")

    # ─────────────────────────────────────────────
    # 5. VISUALISATION
    # ─────────────────────────────────────────────
    visualise(X_2d, km_labels, db_labels, all_true_labels, all_windows_raw)

    # ─────────────────────────────────────────────
    # 6. CLUSTER COMPOSITION TABLE
    # ─────────────────────────────────────────────
    print("\n── KMeans cluster composition (rows=cluster, cols=true type) ──")
    header = f"{'Cluster':>8}" + "".join(f"{n[:10]:>14}" for n in ANOMALY_TYPES)
    print(header)
    for cl in sorted(set(km_labels)):
        mask = km_labels == cl
        row = f"{cl:>8}"
        for i in range(len(ANOMALY_TYPES)):
            row += f"{(all_true_labels[mask] == i).sum():>14}"
        print(row)

    print("\n── DBSCAN cluster composition ──")
    header = f"{'Cluster':>8}" + "".join(f"{n[:10]:>14}" for n in ANOMALY_TYPES)
    print(header)
    for cl in sorted(set(db_labels)):
        mask = db_labels == cl
        row = f"{cl:>8}" if cl != -1 else f"{'noise':>8}"
        for i in range(len(ANOMALY_TYPES)):
            row += f"{(all_true_labels[mask] == i).sum():>14}"
        print(row)

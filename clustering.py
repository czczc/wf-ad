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
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from scipy.signal import welch
from scipy.stats import kurtosis, skew

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

np.random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
N = 2000          # samples per waveform
WINDOW = 64       # sliding window size
STEP = 16         # hop between windows (controls how many windows we extract)
N_NORMAL = 8      # number of normal training waveforms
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

print("Generating waveforms …")
normal_waveforms = [make_normal() for _ in range(N_NORMAL)]

# Each entry: (waveform, anomaly_region, label_str)
anomaly_waveforms = []
for atype, gen in GENERATORS.items():
    for _ in range(N_EACH):
        sig, region = gen()
        anomaly_waveforms.append((sig, region, atype))

print(f"  {len(normal_waveforms)} normal waveforms")
print(f"  {len(anomaly_waveforms)} anomaly waveforms  ({N_EACH} × {len(ANOMALY_TYPES)} types)")


# ─────────────────────────────────────────────
# 2. SLIDING WINDOW HELPERS
# ─────────────────────────────────────────────

def get_windows(series, w=WINDOW, step=STEP):
    """Return (windows, start_indices)."""
    starts = np.arange(0, len(series) - w + 1, step)
    return np.array([series[s:s + w] for s in starts]), starts


def windows_in_region(starts, w, region_start, region_end):
    """Bool mask: True if window overlaps with the anomaly region."""
    window_end = starts + w
    return (window_end > region_start) & (starts < region_end)


# ─────────────────────────────────────────────
# 3. AUTOENCODER
# ─────────────────────────────────────────────

class WaveformAutoencoder(nn.Module):
    def __init__(self, window_size, latent_dim=12):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(window_size, 64), nn.ReLU(),
            nn.Linear(64, 32),          nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, 64),          nn.ReLU(),
            nn.Linear(64, window_size),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


print("\nTraining autoencoder on normal waveforms …")
X_train_np = np.vstack([get_windows(w)[0] for w in normal_waveforms])
X_train_t = torch.FloatTensor(X_train_np).to(device)
loader = DataLoader(TensorDataset(X_train_t, X_train_t), batch_size=64, shuffle=True)

LATENT_DIM = 12
model = WaveformAutoencoder(WINDOW, LATENT_DIM).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

for epoch in range(40):
    model.train()
    for bx, by in loader:
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

# Baseline reconstruction error on training data
model.eval()
with torch.no_grad():
    train_pred = model(X_train_t).cpu().numpy()
train_mse = np.mean((X_train_np - train_pred) ** 2, axis=1)
mse_mean, mse_std = train_mse.mean(), train_mse.std()
ae_threshold = mse_mean + 3 * mse_std
print(f"  AE threshold (mean + 3σ): {ae_threshold:.4f}")


# ─────────────────────────────────────────────
# 4. FEATURE EXTRACTION
# ─────────────────────────────────────────────

def low_freq_power_ratio(window, cutoff_fraction=0.15):
    _, psd = welch(window, nperseg=len(window))
    cutoff = max(1, int(cutoff_fraction * len(psd)))
    return float(np.sum(psd[:cutoff]) / (np.sum(psd) + 1e-12))


def extract_features(window, ae_model, dev):
    """25-dim feature: [latent(12) | stats(10) | spectral(3)]"""
    t = torch.FloatTensor(window).unsqueeze(0).to(dev)
    with torch.no_grad():
        latent = ae_model.encoder(t).cpu().numpy().flatten()      # (12,)
        recon  = ae_model.decoder(ae_model.encoder(t)).cpu().numpy().flatten()
    ae_mse = float(np.mean((window - recon) ** 2))

    half = len(window) // 2
    slope = float(np.polyfit(np.arange(len(window)), window, 1)[0])
    # local_var_ratio: variance of 2nd half vs 1st half — large for ramp, ~0 for dead
    var_first  = float(np.var(window[:half]) + 1e-12)
    var_second = float(np.var(window[half:]) + 1e-12)
    local_var_ratio = float(np.log(var_second / var_first))
    # abs_mean: near zero only for dead_channel, nonzero for ramp/jump/noise
    abs_mean = float(np.mean(np.abs(window)))
    # near_zero_frac: fraction of samples with |x| < 0.15 — high for dead channel
    near_zero_frac = float(np.mean(np.abs(window) < 0.15))

    stats = np.array([
        float(np.mean(window)),
        float(np.std(window)),
        float(kurtosis(window)),
        float(skew(window)),
        float(np.ptp(window)),     # peak-to-peak
        slope,
        local_var_ratio,
        abs_mean,
        near_zero_frac,
        float(np.log(ae_mse + 1e-8)),  # log-AE-MSE: captures how "abnormal" the shape is
    ])

    freqs, psd = welch(window, nperseg=len(window))
    lf_ratio = low_freq_power_ratio(window)
    dom_freq = float(freqs[np.argmax(psd)])
    spectral_entropy = float(-np.sum((psd / (psd.sum() + 1e-12)) *
                                      np.log(psd / (psd.sum() + 1e-12) + 1e-12)))
    spectral = np.array([lf_ratio, dom_freq, spectral_entropy])

    return np.concatenate([latent, stats, spectral])   # (25,)


print("\nExtracting features from anomalous windows …")

all_features = []
all_true_labels = []
all_windows_raw = []

LABEL_TO_INT = {name: i for i, name in enumerate(ANOMALY_TYPES)}

for sig, (r_start, r_end), atype in anomaly_waveforms:
    windows, starts = get_windows(sig)
    mask = windows_in_region(starts, WINDOW, r_start, r_end)
    anomalous_windows = windows[mask]
    for w in anomalous_windows:
        feat = extract_features(w, model, device)
        all_features.append(feat)
        all_true_labels.append(LABEL_TO_INT[atype])
        all_windows_raw.append(w)

all_features = np.array(all_features)
all_true_labels = np.array(all_true_labels)
print(f"  Total anomalous windows: {len(all_features)}")
for i, name in enumerate(ANOMALY_TYPES):
    print(f"    {name}: {(all_true_labels == i).sum()}")


# ─────────────────────────────────────────────
# 5. CLUSTERING
# ─────────────────────────────────────────────

scaler = StandardScaler()
X_scaled = scaler.fit_transform(all_features)

pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_scaled)

# --- KMeans ---
km = KMeans(n_clusters=len(ANOMALY_TYPES), random_state=42, n_init=20)
km_labels = km.fit_predict(X_scaled)

# --- DBSCAN (tune eps from data spread) ---
# Use the 5th-nearest-neighbour distance as a guide for eps
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=5)
nn.fit(X_scaled)
nn_dists, _ = nn.kneighbors(X_scaled)
eps_guess = float(np.percentile(nn_dists[:, -1], 50))
print(f"\nDBSCAN auto eps (50th pct of 5-NN dist): {eps_guess:.3f}")

db = DBSCAN(eps=eps_guess, min_samples=5)
db_labels = db.fit_predict(X_scaled)
n_db_clusters = len(set(db_labels) - {-1})
n_db_noise = (db_labels == -1).sum()
print(f"DBSCAN: {n_db_clusters} clusters, {n_db_noise} noise points")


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
# 6. VISUALISATION
# ─────────────────────────────────────────────

CMAP_TRUE = plt.colormaps["tab10"].resampled(len(ANOMALY_TYPES))
CMAP_KM   = plt.colormaps["Set1"].resampled(len(ANOMALY_TYPES))
CMAP_DB   = plt.colormaps["tab20"].resampled(n_db_clusters + 1)

fig = plt.figure(figsize=(20, 18))
fig.suptitle("Waveform Anomaly Clustering", fontsize=16, fontweight="bold")
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Row 0: PCA scatter (ground truth | KMeans | DBSCAN) ──
for col, (labels, cmap, title) in enumerate([
    (all_true_labels,  CMAP_TRUE, "Ground Truth"),
    (km_labels,        CMAP_KM,   "KMeans"),
    (db_labels,        CMAP_DB,   "DBSCAN  (−1 = noise)"),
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

# ── Row 1: Per-cluster example waveforms (KMeans) ──
for col, cluster_id in enumerate(range(min(3, len(ANOMALY_TYPES)))):
    ax = fig.add_subplot(gs[1, col])
    idx = np.where(km_labels == cluster_id)[0]
    if len(idx) == 0:
        ax.set_visible(False)
        continue
    sample_idx = np.random.choice(idx, size=min(6, len(idx)), replace=False)
    for si in sample_idx:
        ax.plot(all_windows_raw[si], alpha=0.5, linewidth=0.8)
    ax.set_title(f"KMeans cluster {cluster_id} — example windows", fontsize=10)
    ax.set_xlabel("Sample"); ax.set_ylabel("Amplitude")

# ── Row 2: Per-cluster example waveforms (KMeans, clusters 3-5) ──
for col, cluster_id in enumerate(range(3, min(6, len(ANOMALY_TYPES)))):
    ax = fig.add_subplot(gs[2, col])
    idx = np.where(km_labels == cluster_id)[0]
    if len(idx) == 0:
        ax.set_visible(False)
        continue
    sample_idx = np.random.choice(idx, size=min(6, len(idx)), replace=False)
    for si in sample_idx:
        ax.plot(all_windows_raw[si], alpha=0.5, linewidth=0.8)
    ax.set_title(f"KMeans cluster {cluster_id} — example windows", fontsize=10)
    ax.set_xlabel("Sample"); ax.set_ylabel("Amplitude")

plt.savefig("clustering_results.png", dpi=150, bbox_inches="tight")
print("\nFigure saved → clustering_results.png")
plt.show()


# ─────────────────────────────────────────────
# 7. CLUSTER COMPOSITION TABLE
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

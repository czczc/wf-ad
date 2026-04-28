# Waveform Anomaly Auto-Clustering: Technique Description

## Overview

The pipeline automatically categorises anomalous waveform windows into behavioural types
without any labels. It has three stages: **feature extraction**, **normalisation + dimensionality
reduction**, and **unsupervised clustering**.

---

## Stage 1 — Feature Extraction

Each waveform window (64 samples) is represented as a **25-dimensional feature vector**
built from three complementary groups.

### 1a. Autoencoder Latent Code (12 dims)

A fully-connected autoencoder is trained **only on normal waveforms**. Its encoder compresses
each 64-sample window down to a 12-dimensional latent vector.

```
Input (64) → Linear→ReLU → Linear→ReLU → Latent (12)
                 64→32          32→12
```

Because the AE was never shown anomalies, the latent space captures the *deviation from
normality in a non-linear, learned basis*. Different anomaly types deform the latent code
in characteristic directions — e.g. a dead channel collapses the variance of most latent
dimensions, while an oscillation burst activates frequency-sensitive directions.

### 1b. Statistical Features (10 dims)

Hand-crafted statistics that are fast, interpretable, and each target a specific anomaly type:

| Feature | Formula | Targets |
|---|---|---|
| Mean | `mean(x)` | baseline jump (DC shift) |
| Std dev | `std(x)` | high noise (elevated σ), dead channel (near-zero σ) |
| Kurtosis | 4th standardised moment | spike burst (heavy tails) |
| Skewness | 3rd standardised moment | asymmetric jumps |
| Peak-to-peak | `max(x) − min(x)` | jump, spike |
| Slope | linear fit coefficient | ramp drift |
| Local variance ratio | `log(var(2nd half) / var(1st half))` | ramp drift vs dead channel |
| Absolute mean | `mean(|x|)` | dead channel (≈ 0) vs ramp drift (> 0) |
| Near-zero fraction | `mean(|x| < 0.15)` | dead channel (high) vs all others (low) |
| log AE-MSE | `log(mean((x − x̂)²) + ε)` | overall shape anomaly severity |

The `local_var_ratio` and `abs_mean` pair is specifically designed to break the
`dead_channel` / `ramp_drift` ambiguity — both produce low-energy windows, but a dead
channel has near-zero absolute mean and a near-zero variance ratio, while a ramp drift
has a nonzero absolute mean and a changing variance across the window.

### 1c. Spectral Features (3 dims)

Computed via Welch's method (periodogram averaging):

| Feature | Description | Targets |
|---|---|---|
| Low-frequency power ratio | fraction of PSD below 15% of Nyquist | ramp drift (slow baseline) |
| Dominant frequency | frequency of peak PSD bin | oscillation burst (distinctive peak) |
| Spectral entropy | `−Σ p log p` over normalised PSD | high noise (flat spectrum, high entropy) vs oscillation (peaky, low entropy) |

---

## Stage 2 — Normalisation

All 25 features are standardised with **z-score normalisation** (`StandardScaler`) before
clustering. This is essential because raw feature magnitudes span very different scales
(e.g. kurtosis can be O(10²) while lf_ratio is in [0, 1]).

For visualisation only, the scaled features are further projected to 2D with **PCA**. The
PCA projection is **not** used for clustering — clustering runs in the full 25-dimensional
space.

---

## Stage 3 — Clustering Algorithms

Two algorithms are run and compared.

### KMeans

**How it works:** Partitions all windows into *k* clusters by minimising the within-cluster
sum of squared Euclidean distances to the cluster centroid. Iterates between:
1. Assigning each point to its nearest centroid
2. Recomputing centroids as the mean of assigned points

**Settings used:** `k = 6` (matching the number of known anomaly types), `n_init = 20`
(20 random restarts to avoid local minima).

**Strengths:** Every window gets a label; fast; works well when clusters are roughly
spherical and similar in size.

**Weaknesses:** Must pre-specify *k*; sensitive to outliers; merges clusters that are
close but distinct (e.g. ramp_drift and the mixed boundary-window group).

### DBSCAN (Density-Based Spatial Clustering of Applications with Noise)

**How it works:** Grows clusters from *core points* — points that have at least
`min_samples` neighbours within radius `eps`. Points reachable from a core point join
its cluster. Points with no nearby core point are labelled **noise (−1)**.

**Settings used:** `eps` is set to the **50th percentile of the 5-nearest-neighbour
distance** across all points (auto-tuned from data); `min_samples = 5`.

**Strengths:** Does not require specifying *k*; naturally identifies outliers/novel
anomalies as noise; finds arbitrarily shaped clusters.

**Weaknesses:** The noise label (−1) can absorb boundary windows that straddle two anomaly
types; sensitive to the eps parameter; struggles with clusters of varying density.

---

## Evaluation Metrics

Since ground-truth labels are available (from the synthetic data generator), three
cluster quality metrics are computed:

| Metric | What it measures |
|---|---|
| **Purity** | In each predicted cluster, what fraction of windows belong to the most common true type? Higher is better. |
| **Adjusted Rand Index (ARI)** | Measures agreement between predicted and true partitions, corrected for chance. Range [−1, 1]; 1 = perfect. |
| **Normalised Mutual Information (NMI)** | Information shared between predicted and true labels, normalised to [0, 1]. Robust to cluster count differences. |

---

## Results Summary

| Metric | KMeans | DBSCAN |
|---|---|---|
| Purity | 0.712 | 0.837 |
| ARI | 0.474 | 0.524 |
| NMI | 0.581 | 0.549 |

DBSCAN achieves higher purity because it only commits to high-confidence, dense cluster
cores — the lower-confidence boundary windows are pushed into noise. KMeans is forced to
assign every window to a cluster, which dilutes purity but ensures complete coverage.

### What each type clusters on

| Anomaly type | Primary discriminating features |
|---|---|
| `dead_channel` | `abs_mean ≈ 0`, `near_zero_frac` high, `std ≈ 0` |
| `baseline_jump` | `mean` large positive/negative, `peak-to-peak` high |
| `high_noise` | `std` high, `spectral_entropy` high (flat spectrum) |
| `spike_burst` | `kurtosis` high, `log_AE_MSE` very high |
| `oscillation_burst` | `dominant_frequency` distinct, `spectral_entropy` low |
| `ramp_drift` | `slope` nonzero, `lf_ratio` high, `local_var_ratio` nonzero |

---

## Known Limitations

1. **Boundary window contamination.** Windows that straddle the onset/offset of an anomaly
   region mix normal and anomalous samples, producing ambiguous feature vectors that fall
   between cluster centroids.

2. **ramp_drift / dead_channel confusion.** In KMeans, a fraction of ramp_drift windows
   land in the same cluster as dead_channel because both types produce low-energy windows
   when the drift amplitude is small.

3. **high_noise / spike_burst overlap.** Both types have elevated variance. Kurtosis is
   the key separator, but when spikes are sparse they do not dominate a full 64-sample
   window enough to push kurtosis beyond the high-noise range.

4. **k must be specified for KMeans.** In a real deployment the number of anomaly types
   is unknown. Using the silhouette score or elbow method to select *k* automatically
   would be needed.

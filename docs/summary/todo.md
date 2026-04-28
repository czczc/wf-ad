# TODO

## Problem 1: Low-Frequency Baseline Drift Detection

The current autoencoder + matrix profile pipeline has a blind spot for slow, gradual drift because:
- The AE evaluates local windows (50 samples) — slow trends look "normal" within any single window
- `stumpy.aamp` catches abrupt DC jumps but not gradual drift across many windows

### Plan

1. **Signal decomposition**: Use Savitzky-Golay filter to split each waveform into:
   - `trend` (low-freq baseline)
   - `residual` (high-freq content)

2. **Retrain AE on residual only**: Train the autoencoder on detrended windows so it focuses on shape/noise anomalies without being confused by baseline shifts.

3. **Separate trend anomaly monitor**: For each window of the trend signal, compute the local slope via `np.polyfit`. Flag windows whose slope deviates beyond `mean ± 3σ` of slopes seen during training.

4. **Spectral confirmation with `low_freq_power_ratio`**: Compute the fraction of PSD power below a cutoff frequency (e.g., bottom 10% of bands) using `scipy.signal.welch`. A ratio > ~0.65 in a window is a strong indicator of baseline drift.

5. **Add `lf_ratio` as a feature** in the clustering pipeline (Problem 2) so drift anomalies naturally separate into their own cluster.

### Key APIs
- `scipy.signal.savgol_filter(signal, window_length=101, polyorder=2)` — trend extraction
- `scipy.signal.welch(window, nperseg=len(window))` — PSD for spectral ratio
- `np.polyfit(np.arange(w), trend_window, 1)[0]` — local slope

### Expected outcome
- Baseline drift anomalies get a dedicated anomaly score from the trend monitor (independent of AE MSE)
- The `lf_ratio` feature cleanly separates drift from noise/jump/dead-channel in the clustering output

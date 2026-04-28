Status: needs-triage

# Wrap `clustering.py` pipeline in named stage functions

## Parent

`.scratch/architecture-refactor/PRD.md`

## What to build

Refactor `clustering.py` so each pipeline stage is a named function with explicit inputs and outputs, and the top-level execution is guarded by `if __name__ == "__main__"`.

The four stage functions:

- `generate_data() -> (normal_waveforms, anomaly_waveforms)` — generates all synthetic waveforms; returns normal waveforms (list of arrays) and anomaly waveforms (list of `(sig, region, label)` tuples)
- `extract_all_features(anomaly_waveforms, model) -> (features, true_labels, raw_windows)` — extracts feature vectors from all anomalous windows; returns the feature matrix, integer label array, and raw window arrays
- `run_clustering(features) -> (km_labels, db_labels, X_2d)` — scales features, runs KMeans and DBSCAN, computes PCA projection; returns cluster assignments and 2D coordinates. Takes no true labels.
- `visualise(X_2d, km_labels, db_labels, true_labels, raw_windows)` — renders and saves `clustering_results.png`

The `__main__` block calls `generate_data()`, then `autoencoder.train()` directly, then the remaining stage functions in sequence. Metric computation (purity, ARI, NMI) and the cluster composition table remain in `__main__`.

## Acceptance criteria

- [ ] All four stage functions are defined at module top level
- [ ] Each stage function takes its inputs as arguments and returns its outputs explicitly — no reliance on module-level mutable state
- [ ] `if __name__ == "__main__"` guard is present; no pipeline code executes at import time
- [ ] `autoencoder.train()` is called directly in `__main__`, not wrapped in a fifth function
- [ ] `uv run python clustering.py` produces the same results, plots, and printed output as before
- [ ] Each stage function can be imported and called independently in a Python REPL or notebook

## Blocked by

`.scratch/architecture-refactor/issues/04-split-extract-features.md`

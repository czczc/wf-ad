Status: needs-triage

# PRD: Waveform Anomaly Detection — Architecture Refactor

## Problem Statement

The detection pipeline (`main.py`) and the categorisation pipeline (`clustering.py`) are two disconnected scripts that cannot compose. They duplicate the autoencoder definition with inconsistent configurations (window size 50 vs 64, latent dimension 8 vs 12), meaning a waveform detected as anomalous by one pipeline cannot be fed into the other. Feature extraction in the categorisation pipeline bundles AE-dependent and pure computations into a single opaque function, making it impossible to test spectral or statistical features without standing up a trained PyTorch model. The entire categorisation pipeline runs at import time with no callable seams, so individual stages cannot be exercised in isolation. Any configuration change must be made in two places and may silently diverge.

## Solution

Introduce a shared `config.py` as the single source of truth for all pipeline constants, and a shared `autoencoder.py` module that encapsulates the model definition and training loop behind a simple callable interface. Refactor feature extraction into three pure sub-functions testable without a model. Wrap all categorisation pipeline stages in named functions so each stage is independently callable. Both scripts import from the shared modules, eliminating duplication and making the two pipelines composable.

## User Stories

1. As a developer, I want a single `config.py` to define window size and latent dimension, so that changing one value propagates to both detection and categorisation without manual synchronisation.
2. As a developer, I want to import `WaveformAutoencoder` from one place, so that architecture changes are made once and both pipelines immediately reflect them.
3. As a developer, I want a `train()` function in `autoencoder.py`, so that I can get a trained model and anomaly threshold with a single call and no repeated boilerplate.
4. As a developer, I want `statistical_features(window)` to be a pure function, so that I can test it with a NumPy array and no PyTorch dependency.
5. As a developer, I want `spectral_features(window)` to be a pure function, so that I can reproduce a spectral bug without constructing a trained model.
6. As a developer, I want `ae_latent_code(window, encoder)` to be a separate function, so that the AE-dependent part of feature extraction is clearly separated from the pure parts.
7. As a developer, I want `extract_features` to compose the three sub-functions, so that callers still have a single entry point when they need all features together.
8. As a developer, I want each categorisation pipeline stage wrapped in a named function (`generate_data`, `train_autoencoder`, `extract_all_features`, `run_clustering`, `visualise`), so that I can call and test each stage independently.
9. As a developer, I want `clustering.py` to only execute when run as `__main__`, so that importing it in a test or notebook does not trigger the full pipeline.
10. As a developer, I want all imports in `clustering.py` at the top of the file, so that dependencies are visible without reading into the middle of the script.
11. As a developer, I want `main.py` to import its autoencoder and config from the shared modules, so that it stays consistent with `clustering.py` without any manual reconciliation.
12. As a developer, I want a `detect(waveforms) -> anomalous_windows` function in `main.py`, so that detection results can be piped into the categorisation pipeline.
13. As a researcher, I want both pipelines to use the same window size, so that a window flagged by detection is a valid input to categorisation.
14. As a researcher, I want both pipelines to use the same latent dimension, so that AE latent codes from detection and categorisation are comparable.
15. As a researcher, I want to call `train()` once and pass the trained model to both detection scoring and feature extraction, so that the two stages share a single model rather than training independently.

## Implementation Decisions

- `config.py` exposes plain constants (`WINDOW`, `LATENT_DIM`, `N_NORMAL`, `STEP`, etc.). Both scripts import from it. No classes, no functions.
- `autoencoder.py` exports `WaveformAutoencoder` (the nn.Module) and `train(normal_waveforms, config) -> (model, threshold)`. Training loop, device selection, DataLoader construction, and threshold computation are all inside `train`. The caller receives a ready-to-use model.
- The three feature sub-functions in `clustering.py` take only NumPy arrays (and the encoder for `ae_latent_code`). They have no side effects and no global state.
- `extract_features` becomes a thin compositor calling the three sub-functions and concatenating their outputs — its signature and return shape are unchanged so callers are unaffected.
- Pipeline stage functions in `clustering.py` take their inputs as arguments and return their outputs explicitly — no reliance on module-level mutable state between stages.
- The `if __name__ == "__main__"` guard in `clustering.py` calls the stage functions in sequence, matching the current execution order.
- `main.py` retains its plotting behaviour. The optional `detect()` function returns the anomalous window arrays; plotting remains a separate concern.
- Device selection (`cuda` vs `cpu`) lives in `autoencoder.py` (or `config.py`) — not duplicated in both scripts.

## Testing Decisions

A good test exercises external behaviour through the module's public interface, not its implementation details. Tests should not assert on internal variable names, layer counts, or training-loop internals — only on the shape, type, and rough range of outputs.

**Modules to test:**

- **`autoencoder.py` — `train()`**: call with a small set of synthetic normal windows, assert the returned model is callable, the threshold is a positive scalar, and reconstruction error on normal windows is below the threshold.
- **`statistical_features(window)`**: assert output shape is `(10,)`, assert known inputs produce expected values (e.g. a zero array gives `std=0`, `abs_mean≈0`, `near_zero_frac=1`).
- **`spectral_features(window)`**: assert output shape is `(3,)`, assert values are finite and in plausible ranges (low-freq ratio in [0,1], spectral entropy > 0).
- **`ae_latent_code(window, encoder)`**: assert output shape matches `LATENT_DIM`, assert output is finite.
- **`extract_features`**: assert output shape is `(25,)` (12 + 10 + 3), assert it equals the concatenation of the three sub-function outputs for the same input.

There are no prior tests in the codebase. New tests should live in a `tests/` directory using `pytest`. Fixtures for a tiny trained model (few epochs, small data) can be shared across test files via `conftest.py`.

## Out of Scope

- Changing the anomaly detection algorithms (autoencoder MSE, matrix profile).
- Changing the clustering algorithms (KMeans, DBSCAN) or their hyperparameters.
- Adding new anomaly types beyond the six currently simulated.
- Building a CLI or configuration-file interface.
- Saving or loading trained model weights to disk.
- The pending baseline drift detection work described in `todo.md`.

## Further Notes

The two pipeline scripts currently use different random seeds and data generation parameters beyond window size and latent dim (`N=2300` vs `N=2000`, `num_train_waveforms=5` vs `N_NORMAL=8`). Reconciling these is a research decision (which parameters are correct?), not purely an architecture one. The refactor should expose the inconsistency clearly in `config.py` without silently picking one value — flag them with comments and let the researcher decide.

Status: needs-triage

# Write tests for shared modules and pure feature sub-functions

## Parent

`.scratch/architecture-refactor/PRD.md`

## What to build

Create a `tests/` directory with a `pytest` suite covering the modules and functions identified in the PRD's testing decisions. Tests exercise external behaviour through public interfaces only — no assertions on layer counts, internal variable names, or training-loop internals.

**`tests/conftest.py`** — shared fixtures:
- A tiny trained model: `WaveformAutoencoder` trained for a few epochs on a small batch of synthetic normal windows. Shared across test files to avoid redundant training.
- A synthetic normal window array (shape `(WINDOW,)`).

**`tests/test_autoencoder.py`**:
- `train()` with a small list of synthetic normal waveforms returns a model and a positive scalar threshold
- Reconstruction error of normal windows under the trained model is below the threshold (on average)

**`tests/test_features.py`**:
- `ae_latent_code(window, model)` returns `(latent, ae_mse)` where `latent.shape == (LATENT_DIM,)` and both values are finite
- `statistical_features(window, ae_mse)` returns shape `(10,)` with all finite values; a zero-filled window gives `std ≈ 0` and `near_zero_frac ≈ 1`
- `spectral_features(window)` returns shape `(3,)` with all finite values; low-freq ratio is in `[0, 1]`
- `extract_features(window, model)` returns shape `(25,)` and equals the concatenation of the three sub-function outputs for the same input

## Acceptance criteria

- [ ] `tests/` directory exists with `conftest.py` and at least two test files
- [ ] `uv run pytest` passes with no failures
- [ ] No test imports private symbols or asserts on implementation details (layer counts, optimizer state, etc.)
- [ ] The shared model fixture trains in under 10 seconds on CPU
- [ ] `statistical_features` and `spectral_features` tests have no PyTorch import

## Blocked by

- `.scratch/architecture-refactor/issues/01-shared-modules.md`
- `.scratch/architecture-refactor/issues/04-split-extract-features.md`
- `.scratch/architecture-refactor/issues/05-pipeline-stage-functions.md`

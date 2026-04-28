Status: needs-triage

# Split `extract_features` into pure sub-functions

## Parent

`.scratch/architecture-refactor/PRD.md`

## What to build

Refactor the monolithic `extract_features` function in `clustering.py` into three focused functions, then replace the body of `extract_features` with a thin compositor that calls all three.

- `ae_latent_code(window, model) -> (latent, ae_mse)` — runs one forward pass through the autoencoder; returns the 12-dimensional latent code and the scalar reconstruction error. Has a PyTorch dependency.
- `statistical_features(window, ae_mse) -> np.ndarray` — pure NumPy/SciPy function; returns the 10-dimensional statistical feature vector. No model dependency.
- `spectral_features(window) -> np.ndarray` — pure SciPy function; returns the 3-dimensional spectral feature vector. No model dependency.
- `extract_features(window, model) -> np.ndarray` — calls the three sub-functions, unpacks `(latent, ae_mse)` from `ae_latent_code`, threads `ae_mse` into `statistical_features`, and concatenates all three outputs into the 25-dimensional feature vector. Signature and output shape are unchanged from the current implementation.

## Acceptance criteria

- [ ] `ae_latent_code`, `statistical_features`, and `spectral_features` are defined as top-level functions
- [ ] `statistical_features` and `spectral_features` have no import or runtime dependency on PyTorch
- [ ] `extract_features` is a compositor: its body is the three sub-function calls plus a concatenation
- [ ] Output of `extract_features` is identical to the previous implementation for the same input
- [ ] `uv run python clustering.py` produces the same clustering results as before

## Blocked by

`.scratch/architecture-refactor/issues/03-wire-clustering.md`

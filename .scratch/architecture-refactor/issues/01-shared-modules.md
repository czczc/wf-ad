Status: needs-triage

# Create shared modules (`config.py` + `autoencoder.py`)

## Parent

`.scratch/architecture-refactor/PRD.md`

## What to build

Create two new modules that both detection and categorisation pipelines will import from.

`config.py` holds all pipeline constants using `clustering.py`'s values as the canonical set. Values that previously diverged between the two scripts (waveform length, number of training waveforms) should be annotated with comments so a future reader knows the choice was deliberate.

`autoencoder.py` encapsulates the `WaveformAutoencoder` model, the `get_windows` sliding-window helper, and a `train(normal_waveforms) -> (model, threshold)` function. `train` accepts a list of raw waveforms (full time-series arrays), handles windowing internally using constants from `config.py`, runs the training loop, and returns the trained model and the anomaly threshold (mean + 3σ of training MSE on normal windows). Device selection lives inside `autoencoder.py`.

## Acceptance criteria

- [ ] `config.py` exports `WINDOW`, `LATENT_DIM`, `N`, `N_NORMAL`, `STEP`, and any other constants needed by both scripts
- [ ] Formerly-divergent constants are annotated with a comment explaining the canonical value chosen
- [ ] `autoencoder.py` exports `WaveformAutoencoder`, `get_windows`, and `train`
- [ ] `train(normal_waveforms)` returns `(model, threshold)` where `threshold` is a positive scalar
- [ ] Calling `train` with a list of synthetic normal waveforms completes without error
- [ ] Neither file imports from `main.py` or `clustering.py`

## Blocked by

None — can start immediately.

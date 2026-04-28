Status: needs-triage

# Wire `main.py` to shared modules

## Parent

`.scratch/architecture-refactor/PRD.md`

## What to build

Update `main.py` to import `WaveformAutoencoder`, `get_windows`, and pipeline constants from the shared modules created in issue 01, removing the duplicate definitions that currently live in the file.

The detection pipeline behaviour — training the autoencoder, scoring test waveforms with AE MSE and Matrix Profile, producing the 3×3 plot — must remain identical after this change.

## Acceptance criteria

- [ ] `main.py` no longer defines `WaveformAutoencoder` or `get_windows`
- [ ] `main.py` imports constants (`window_size` / `WINDOW`, etc.) from `config.py` rather than defining them inline
- [ ] `uv run python main.py` completes and produces the same plots as before
- [ ] No behaviour change in detection scoring or thresholding

## Blocked by

`.scratch/architecture-refactor/issues/01-shared-modules.md`

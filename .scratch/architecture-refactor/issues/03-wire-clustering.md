Status: needs-triage

# Wire `clustering.py` to shared modules

## Parent

`.scratch/architecture-refactor/PRD.md`

## What to build

Update `clustering.py` to import `WaveformAutoencoder`, `get_windows`, and pipeline constants from the shared modules created in issue 01, removing the duplicate class definition and training loop that currently live in the file.

Move the `NearestNeighbors` import from its current mid-file location (inside the clustering section) to the top of the file with all other imports.

The categorisation pipeline behaviour — feature extraction, clustering, PCA scatter plots, cluster composition table, printed metrics — must remain identical after this change.

## Acceptance criteria

- [ ] `clustering.py` no longer defines `WaveformAutoencoder` or `get_windows`
- [ ] `clustering.py` imports constants from `config.py` rather than defining them inline
- [ ] `NearestNeighbors` is imported at the top of the file
- [ ] `uv run python clustering.py` completes and produces the same clustering results and plots as before
- [ ] No behaviour change in feature extraction, clustering, or metric values

## Blocked by

`.scratch/architecture-refactor/issues/01-shared-modules.md`

# Waveform Anomaly Detection

Quality-control pipeline for LArASIC chip testing. Each chip has 16 channels; each channel produces multiple waveforms per test run. The pipeline detects and categorises electronics artifacts in those waveforms.

## Language

**LArASIC**:
The application-specific integrated circuit under test. Has 16 channels per chip.
_Avoid_: chip (use only when informally referring to a LArASIC)

**Channel**:
A single readout line on a LArASIC. The unit of hardware under test.
_Avoid_: wire, signal line

**Waveform**:
A time-series ADC readout from one channel during one test run.
_Avoid_: signal, trace, time series

**Window**:
A fixed-length contiguous slice of a waveform, extracted by sliding with a fixed step. The unit of model input and anomaly scoring.
_Avoid_: sample, segment, frame

**Normal waveform**:
A waveform representing expected baseline behaviour for a healthy channel — Gaussian noise within calibrated amplitude and mean bounds. Used exclusively to define the training distribution.
_Avoid_: clean waveform, baseline waveform

**Anomalous window**:
A window that overlaps with a known or detected artifact region in a waveform.
_Avoid_: bad window, flagged window

**Anomaly type**:
One of six electronics artifact categories: `baseline_jump`, `high_noise`, `dead_channel`, `spike_burst`, `oscillation_burst`, `ramp_drift`. Each represents a distinct failure mode of a channel.
_Avoid_: fault type, defect class, cluster label

**Anomaly threshold**:
The reconstruction-error level (mean + 3σ of training MSE on normal windows) above which a window is classified as anomalous.
_Avoid_: cutoff, decision boundary

**Latent code**:
The 12-dimensional compressed representation of a window produced by the autoencoder encoder. Used as the shape-deviation component of the feature vector.
_Avoid_: embedding, encoding, bottleneck

**Feature vector**:
The 25-dimensional per-window representation used for clustering: latent code (12) + statistical features (10) + spectral features (3).
_Avoid_: descriptor, representation

## Relationships

- A **LArASIC** has exactly 16 **channels**
- A **channel** produces one or more **waveforms** per test run
- A **waveform** is divided into overlapping **windows** by sliding with a fixed step
- A **normal waveform** defines the training distribution for the autoencoder
- An **anomalous window** is scored by reconstruction error against the **anomaly threshold** and characterised by a **feature vector**
- A **feature vector** encodes one **anomalous window** and is assigned to one **anomaly type** by the clustering step

## Example dialogue

> **Dev:** "Should we score every window in a waveform, or only windows inside the anomaly region?"
> **Domain expert:** "During training we use all windows from normal waveforms. During categorisation we extract only anomalous windows — those that overlap the known artifact region — so the feature vectors we cluster are all genuinely abnormal."

## Flagged ambiguities

- "signal" was used loosely to mean both **waveform** (the full readout) and **window** (a slice) — resolved: these are distinct concepts.

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

from autoencoder import train
from config import WINDOW


@pytest.fixture(scope="session")
def trained_model():
    rng = np.random.default_rng(0)
    normal_waveforms = [rng.normal(0, 0.5, 300) for _ in range(10)]
    return train(normal_waveforms, epochs=10)


@pytest.fixture(scope="session")
def normal_window():
    rng = np.random.default_rng(1)
    return rng.normal(0, 0.5, WINDOW)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from config import WINDOW, LATENT_DIM, STEP

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class WaveformAutoencoder(nn.Module):
    def __init__(self, window_size, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(window_size, 64), nn.ReLU(),
            nn.Linear(64, 32),          nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, 64),          nn.ReLU(),
            nn.Linear(64, window_size),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def get_windows(series, w=WINDOW, step=STEP):
    """Return (windows, start_indices)."""
    starts = np.arange(0, len(series) - w + 1, step)
    return np.array([series[s:s + w] for s in starts]), starts


def train(normal_waveforms, epochs=40):
    """Train on normal waveforms; return (model, threshold) where threshold = mean + 3σ of training MSE."""
    X = np.vstack([get_windows(w)[0] for w in normal_waveforms])
    t = torch.FloatTensor(X).to(_device)
    loader = DataLoader(TensorDataset(t, t), batch_size=64, shuffle=True)

    model = WaveformAutoencoder(WINDOW).to(_device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            criterion(model(bx), by).backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(t).cpu().numpy()
    mse = np.mean((X - preds) ** 2, axis=1)
    threshold = float(mse.mean() + 3 * mse.std())
    return model, threshold

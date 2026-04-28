import numpy as np
import matplotlib.pyplot as plt
import stumpy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from config import WINDOW, N, N_NORMAL
from autoencoder import WaveformAutoencoder, get_windows

np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    # ==========================================
    # 1. GENERATE DATASETS
    # ==========================================
    train_waveforms = [np.random.normal(0, 0.5, N) for _ in range(N_NORMAL)]

    test_jump = np.random.normal(0, 0.5, N)
    test_jump[500:600] += 5.0

    test_noise = np.random.normal(0, 0.5, N)
    test_noise[1200:1300] = np.random.normal(0, 2.5, 100)

    test_dead = np.random.normal(0, 0.5, N)
    test_dead[1800:1900] = 0.0

    test_waveforms = {
        "Baseline Jump": test_jump,
        "High Noise": test_noise,
        "Dead Channel": test_dead,
    }

    # ==========================================
    # 2. TRAIN PYTORCH AUTOENCODER
    # ==========================================
    print("Preparing data and training PyTorch Autoencoder...")

    X_train_np = np.vstack([get_windows(w, step=1)[0] for w in train_waveforms])
    X_train_tensor = torch.FloatTensor(X_train_np).to(device)
    dataset = TensorDataset(X_train_tensor, X_train_tensor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = WaveformAutoencoder(WINDOW).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for _ in range(20):
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            criterion(model(batch_x), batch_y).backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        train_preds = model(X_train_tensor).cpu().numpy()

    train_mse = np.mean(np.power(X_train_np - train_preds, 2), axis=1)
    mse_mean, mse_std = np.mean(train_mse), np.std(train_mse)

    # ==========================================
    # 3. PREPARE MATRIX PROFILE (A-B Join Reference)
    # ==========================================
    T_normal_reference = np.concatenate(train_waveforms)

    # ==========================================
    # 4. EVALUATE TESTS & PLOT
    # ==========================================
    print("Evaluating anomalies and plotting...")

    fig, axs = plt.subplots(3, 3, figsize=(16, 10), sharex=True)
    fig.suptitle("PyTorch Autoencoder & Matrix Profile Anomaly Detection", fontsize=16)

    for col, (test_name, test_data) in enumerate(test_waveforms.items()):
        X_test_np = get_windows(test_data, step=1)[0]
        X_test_tensor = torch.FloatTensor(X_test_np).to(device)

        with torch.no_grad():
            X_pred_np = model(X_test_tensor).cpu().numpy()

        mse = np.mean(np.power(X_test_np - X_pred_np, 2), axis=1)
        mse_padded = np.pad(mse, (WINDOW - 1, 0), mode="constant", constant_values=np.nan)

        mp = stumpy.aamp(
            T_A=test_data, m=WINDOW, T_B=T_normal_reference, ignore_trivial=False
        )
        mp_padded = np.pad(mp[:, 0], (WINDOW - 1, 0), mode="constant", constant_values=np.nan)

        axs[0, col].plot(test_data, color="black", linewidth=1)
        axs[0, col].set_title(f"Test: {test_name}", fontsize=14)
        if col == 0:
            axs[0, col].axvspan(500, 600, color="red", alpha=0.2)
        if col == 1:
            axs[0, col].axvspan(1200, 1300, color="orange", alpha=0.2)
        if col == 2:
            axs[0, col].axvspan(1800, 1900, color="blue", alpha=0.2)

        axs[1, col].plot(mse_padded, color="purple", linewidth=1.5)
        axs[1, col].axhspan(
            max(0, mse_mean - 3 * mse_std),
            mse_mean + 3 * mse_std,
            color="green",
            alpha=0.2,
            label="Normal Band",
        )
        if col == 0:
            axs[1, col].set_ylabel("PyTorch AE MSE")
        axs[1, col].legend(loc="upper right")

        axs[2, col].plot(mp_padded, color="green", linewidth=1.5)
        if col == 0:
            axs[2, col].set_ylabel("MP Distance (A-B Join)")
        axs[2, col].set_xlabel("Sample Index")

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()

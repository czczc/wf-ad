import numpy as np
import matplotlib.pyplot as plt
import stumpy

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Select device (uses GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. GENERATE DATASETS
# ==========================================
n_samples = 2300
window_size = 50
num_train_waveforms = 5

# --- A. Generate Normal Training Data ---
train_waveforms = [
    np.random.normal(0, 0.5, n_samples) for _ in range(num_train_waveforms)
]

# --- B. Generate Abnormal Testing Data ---
# Test 1: Baseline Jump (samples 500 to 600)
test_jump = np.random.normal(0, 0.5, n_samples)
test_jump[500:600] += 5.0

# Test 2: High Noise (samples 1200 to 1300)
test_noise = np.random.normal(0, 0.5, n_samples)
test_noise[1200:1300] = np.random.normal(0, 2.5, 100)

# Test 3: Dead Channel (samples 1800 to 1900)
test_dead = np.random.normal(0, 0.5, n_samples)
test_dead[1800:1900] = 0.0

test_waveforms = {
    "Baseline Jump": test_jump,
    "High Noise": test_noise,
    "Dead Channel": test_dead,
}

# ==========================================
# 2. DEFINE & TRAIN PYTORCH AUTOENCODER
# ==========================================
print("Preparing data and training PyTorch Autoencoder...")


def get_windows(series, w_size):
    return np.array([series[i : i + w_size] for i in range(len(series) - w_size + 1)])


# Extract sliding windows from ALL training waveforms and stack them
X_train_np = np.vstack([get_windows(w, window_size) for w in train_waveforms])

# Convert NumPy arrays to PyTorch Tensors and create a DataLoader
X_train_tensor = torch.FloatTensor(X_train_np).to(device)
dataset = TensorDataset(X_train_tensor, X_train_tensor)  # Input and Target are the same
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)


# Define the PyTorch Model
class WaveformAutoencoder(nn.Module):
    def __init__(self, window_size):
        super(WaveformAutoencoder, self).__init__()
        # Compression
        self.encoder = nn.Sequential(
            nn.Linear(window_size, 32), nn.ReLU(), nn.Linear(32, 8), nn.ReLU()
        )
        # Reconstruction
        self.decoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, window_size),
            # No activation at the end (Linear) to output raw values
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# Initialize model, loss function (MSE), and optimizer
model = WaveformAutoencoder(window_size).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Loop
epochs = 20
model.train()
for epoch in range(epochs):
    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()  # Clear old gradients
        outputs = model(batch_x)  # Forward pass
        loss = criterion(outputs, batch_y)  # Calculate Loss
        loss.backward()  # Backward pass
        optimizer.step()  # Update weights

# Calculate the mean and std of training errors to establish normal thresholds
model.eval()  # Set model to evaluation mode
with torch.no_grad():
    train_preds_tensor = model(X_train_tensor)
    train_preds = train_preds_tensor.cpu().numpy()

# Calculate MSE per window
train_mse = np.mean(np.power(X_train_np - train_preds, 2), axis=1)
mse_mean, mse_std = np.mean(train_mse), np.std(train_mse)

# ==========================================
# 3. PREPARE MATRIX PROFILE (A-B Join Reference)
# ==========================================
# Concatenate all normal training waveforms into one single "reference" time series (Series B)
T_normal_reference = np.concatenate(train_waveforms)

# ==========================================
# 4. EVALUATE TESTS & PLOT
# ==========================================
print("Evaluating anomalies and plotting...")

fig, axs = plt.subplots(3, 3, figsize=(16, 10), sharex=True)
fig.suptitle("PyTorch Autoencoder & Matrix Profile Anomaly Detection", fontsize=16)

for col, (test_name, test_data) in enumerate(test_waveforms.items()):
    # --- Autoencoder Evaluation ---
    X_test_np = get_windows(test_data, window_size)
    X_test_tensor = torch.FloatTensor(X_test_np).to(device)

    # Predict using PyTorch model
    with torch.no_grad():
        X_pred_tensor = model(X_test_tensor)
        X_pred_np = X_pred_tensor.cpu().numpy()

    mse = np.mean(np.power(X_test_np - X_pred_np, 2), axis=1)
    mse_padded = np.pad(
        mse, (window_size - 1, 0), mode="constant", constant_values=np.nan
    )

    # --- Matrix Profile (A-B Join) Evaluation ---
    # stumpy.aamp evaluates unnormalized absolute distances
    mp = stumpy.aamp(
        T_A=test_data, m=window_size, T_B=T_normal_reference, ignore_trivial=False
    )
    mp_distances = mp[:, 0]
    mp_padded = np.pad(
        mp_distances, (window_size - 1, 0), mode="constant", constant_values=np.nan
    )

    # --- Plotting ---
    # 1. Raw Data
    axs[0, col].plot(test_data, color="black", linewidth=1)
    axs[0, col].set_title(f"Test: {test_name}", fontsize=14)
    if col == 0:
        axs[0, col].axvspan(500, 600, color="red", alpha=0.2)
    if col == 1:
        axs[0, col].axvspan(1200, 1300, color="orange", alpha=0.2)
    if col == 2:
        axs[0, col].axvspan(1800, 1900, color="blue", alpha=0.2)

    # 2. Autoencoder MSE
    axs[1, col].plot(mse_padded, color="purple", linewidth=1.5)
    # Draw normal behavior band (Mean +/- 3 Std)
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

    # 3. Matrix Profile Distance
    axs[2, col].plot(mp_padded, color="green", linewidth=1.5)
    if col == 0:
        axs[2, col].set_ylabel("MP Distance (A-B Join)")
    axs[2, col].set_xlabel("Sample Index")

plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.show()

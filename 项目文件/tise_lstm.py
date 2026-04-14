"""
TISE-LSTM: Time-aware Irregular Sampling Encoding with LSTM
for IoT Waste Bin Fill Level Prediction

TISE extends Time2Vec (Kazemi et al., 2019) with exponential decay gating
inspired by GRU-D (Che et al., 2018) to handle irregular sampling intervals.

Usage:
    source venv_mac/bin/activate && python tise_lstm.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from tise_module import TISE, DecayGating

# ============================================================
# 1. TISE-LSTM Model (TISE / DecayGating in tise_module.py)
# ============================================================

class TISE_LSTM(nn.Module):
    """
    Complete model: TISE encoding -> Decay Gating -> LSTM -> Prediction.

    The time_diff column is separated from other features and routed through
    TISE to produce both a time encoding vector and a decay-based gate that
    modulates the remaining input features based on observation staleness.
    """

    def __init__(self, n_features, d_periodic=16, d_decay=8, d_linear=8,
                 d_time=32, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()

        self.tise = TISE(d_periodic, d_decay, d_linear, d_time)
        self.decay_gating = DecayGating(d_decay, n_features)

        # Input to LSTM: gated features + time encoding
        lstm_input_dim = n_features + d_time
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # output fill rate in [0, 1]
        )

    def forward(self, x_features, delta_t, x_mean):
        """
        Args:
            x_features: (B, L, F) sensor features (excluding time_diff)
            delta_t:    (B, L)    normalized time intervals
            x_mean:     (F,)      population mean of features (for gating fallback)
        Returns:
            pred:       (B, 1)    predicted fill rate
        """
        # Step 1: TISE encoding
        time_enc, decay = self.tise(delta_t)          # (B,L,d_time), (B,L,d_decay)

        # Step 2: Gate input features using decay
        x_gated = self.decay_gating(x_features, decay, x_mean)  # (B,L,F)

        # Step 3: Concatenate gated features with time encoding
        lstm_input = torch.cat([x_gated, time_enc], dim=-1)      # (B,L,F+d_time)

        # Step 4: LSTM
        lstm_out, _ = self.lstm(lstm_input)
        last_hidden = lstm_out[:, -1, :]               # (B, hidden)

        # Step 5: Predict
        pred = self.fc(last_hidden)                    # (B, 1)
        return pred


# ============================================================
# 3. Dataset
# ============================================================

class BinFillDataset(Dataset):
    """Sliding-window dataset that separates time_diff from other features."""

    def __init__(self, features, time_diffs, targets, look_back):
        self.features = features
        self.time_diffs = time_diffs
        self.targets = targets
        self.look_back = look_back

    def __len__(self):
        return len(self.features) - self.look_back

    def __getitem__(self, idx):
        feat_window = self.features[idx: idx + self.look_back]
        td_window = self.time_diffs[idx: idx + self.look_back]
        target = self.targets[idx + self.look_back]
        return (
            torch.FloatTensor(feat_window),
            torch.FloatTensor(td_window),
            torch.FloatTensor([target]),
        )


# ============================================================
# 4. Training & Evaluation
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, x_mean_tensor, device):
    model.train()
    total_loss = 0
    for x_feat, delta_t, y in loader:
        x_feat, delta_t, y = x_feat.to(device), delta_t.to(device), y.to(device)

        pred = model(x_feat, delta_t, x_mean_tensor)
        loss = criterion(pred, y)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * x_feat.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, x_mean_tensor, device):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    for x_feat, delta_t, y in loader:
        x_feat, delta_t, y = x_feat.to(device), delta_t.to(device), y.to(device)

        pred = model(x_feat, delta_t, x_mean_tensor)
        loss = criterion(pred, y)

        total_loss += loss.item() * x_feat.size(0)
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    preds = np.concatenate(all_preds).flatten()
    targets = np.concatenate(all_targets).flatten()
    return avg_loss, preds, targets


# ============================================================
# 5. Main Pipeline
# ============================================================

def main():
    print("=" * 60)
    print("TISE-LSTM: Time-aware Irregular Sampling Encoding + LSTM")
    print("=" * 60)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Hyperparameters ----
    LOOK_BACK = 24          # same as lstm.py for fair comparison
    BATCH_SIZE = 64
    EPOCHS = 120
    LR = 5e-4
    HIDDEN_SIZE = 48
    NUM_LAYERS = 1
    D_PERIODIC = 8
    D_DECAY = 4
    D_LINEAR = 4
    D_TIME = 16
    DROPOUT = 0.25
    MAX_FULL_LEVEL = 950.0
    PATIENCE = 20

    # ---- 1. Load & engineer features (same pipeline as GBR.py / lstm.py) ----
    print("\n[1/6] Loading data...")
    df = pd.read_csv('new_data/split_by_description/AckWBB1_Pos_2_processed.csv')
    df['Time'] = pd.to_datetime(df['Time'], utc=True)
    df = df.sort_values('Time')

    df['Full Level'] = df['Full Level'].clip(lower=0, upper=MAX_FULL_LEVEL)
    df['fillrate'] = df['Full Level'] / MAX_FULL_LEVEL
    df['time_diff'] = df['Time'].diff().dt.total_seconds().fillna(0)
    df['prev_fillrate'] = df['fillrate'].shift(1)
    df['prev_battery'] = df['Battery'].shift(1)
    df['Hour'] = df['Time'].dt.hour
    df['DayOfWeek'] = df['Time'].dt.dayofweek
    df = df.dropna()

    # Sensor features (TISE gates these)
    sensor_features = ['prev_fillrate', 'prev_battery', 'Hour', 'DayOfWeek', 'Change in Volume']
    sensor_features = [f for f in sensor_features if f in df.columns]

    target = 'fillrate'
    print(f"  Sensor features: {sensor_features}")
    print(f"  Target: {target}")
    print(f"  Total samples: {len(df)}")

    # ---- 2. Normalize ----
    print("\n[2/6] Normalizing...")

    scaler_feat = MinMaxScaler()
    feat_values = scaler_feat.fit_transform(df[sensor_features].values)

    # Normalize time_diff: log-transform then MinMax (handles heavy tail)
    raw_td = df['time_diff'].values.copy()
    log_td = np.log1p(raw_td)  # log(1 + x) to handle 0
    td_min, td_max = log_td.min(), log_td.max()
    norm_td = (log_td - td_min) / (td_max - td_min + 1e-8)

    targets = df[target].values  # already 0-1

    # Compute feature means on training set (for decay gating fallback)
    train_size = int(len(feat_values) * 0.8)
    feat_mean_train = feat_values[:train_size].mean(axis=0)

    print(f"  Feature matrix shape: {feat_values.shape}")
    print(f"  time_diff (normalized) range: [{norm_td.min():.3f}, {norm_td.max():.3f}]")

    # ---- 3. Create datasets ----
    print("\n[3/6] Creating datasets...")

    dataset_full = BinFillDataset(feat_values, norm_td, targets, LOOK_BACK)
    n_total = len(dataset_full)
    n_train = int(n_total * 0.8)
    n_test = n_total - n_train

    train_dataset = BinFillDataset(
        feat_values[:n_train + LOOK_BACK],
        norm_td[:n_train + LOOK_BACK],
        targets[:n_train + LOOK_BACK],
        LOOK_BACK,
    )
    test_dataset = BinFillDataset(
        feat_values[n_train:],
        norm_td[n_train:],
        targets[n_train:],
        LOOK_BACK,
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Test:  {len(test_dataset)} samples")
    print(f"  Look-back window: {LOOK_BACK}")

    # ---- 4. Build model ----
    print("\n[4/6] Building TISE-LSTM model...")

    n_feat = len(sensor_features)
    model = TISE_LSTM(
        n_features=n_feat,
        d_periodic=D_PERIODIC,
        d_decay=D_DECAY,
        d_linear=D_LINEAR,
        d_time=D_TIME,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    x_mean_tensor = torch.FloatTensor(feat_mean_train).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    print(f"  Architecture:")
    print(f"    TISE: periodic={D_PERIODIC}, decay={D_DECAY}, linear={D_LINEAR} -> d_time={D_TIME}")
    print(f"    LSTM: input={n_feat + D_TIME}, hidden={HIDDEN_SIZE}, layers={NUM_LAYERS}")
    print(f"    Output: hidden -> 32 -> 1 (sigmoid)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = nn.MSELoss()

    # ---- 5. Train ----
    print("\n[5/6] Training...")
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion,
                                     x_mean_tensor, device)
        val_loss, _, _ = evaluate(model, test_loader, criterion,
                                  x_mean_tensor, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"Train Loss: {train_loss:.6f}  Val Loss: {val_loss:.6f}  "
                  f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        if patience_counter >= PATIENCE:
            print(f"  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    # Load best model
    model.load_state_dict(best_state)
    actual_epochs = len(train_losses)
    print(f"\n  Trained for {actual_epochs} epochs, best val loss: {best_val_loss:.6f}")

    # ---- 6. Evaluate ----
    print("\n[6/6] Final evaluation...")
    _, preds, y_true = evaluate(model, test_loader, criterion,
                                x_mean_tensor, device)

    preds = np.clip(preds, 0, 1)

    mae = mean_absolute_error(y_true, preds)
    mse = mean_squared_error(y_true, preds)
    rmse = np.sqrt(mse)
    ss_res = np.sum((y_true - preds) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    print("=" * 50)
    print("TISE-LSTM Results (Fill Rate, 0-1 Scale):")
    print(f"  MAE  : {mae:.4f}")
    print(f"  MSE  : {mse:.6f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"  MAE  (mm): {mae * MAX_FULL_LEVEL:.1f}")
    print(f"  RMSE (mm): {rmse * MAX_FULL_LEVEL:.1f}")
    print("=" * 50)

    # ---- 7. Visualizations ----
    print("\nGenerating plots...")

    # Plot 1: Prediction vs Ground Truth
    plt.figure(figsize=(15, 6))
    plt.plot(y_true, label='True Fill Rate', color='#1f77b4', alpha=0.8, linewidth=1)
    plt.plot(preds, label='TISE-LSTM Predicted', color='#ff7f0e', linestyle='--', alpha=0.9, linewidth=1)
    plt.title(f'TISE-LSTM Fill Rate Prediction (MAE={mae:.4f}, R²={r2:.4f})')
    plt.xlabel('Time Steps')
    plt.ylabel('Fill Rate (0-1)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('tise_lstm_prediction.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: tise_lstm_prediction.png")

    # Plot 2: Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, actual_epochs + 1), train_losses, label='Train Loss', color='#2ca02c', linewidth=1.5)
    plt.plot(range(1, actual_epochs + 1), val_losses, label='Val Loss', color='#d62728', linewidth=1.5)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('TISE-LSTM Training Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('tise_lstm_loss.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: tise_lstm_loss.png")

    # Plot 3: Learned Decay Rates Visualization
    with torch.no_grad():
        alpha_learned = nn.functional.softplus(model.tise.alpha_raw).cpu().numpy()

    dt_range = np.linspace(0, 1, 200)
    plt.figure(figsize=(10, 6))
    for i, a in enumerate(alpha_learned):
        decay_curve = np.exp(-a * dt_range)
        plt.plot(dt_range, decay_curve, label=f'α={a:.3f}', linewidth=1.5)
    plt.xlabel('Normalized Time Interval (Δt)')
    plt.ylabel('Decay Value (confidence)')
    plt.title('TISE Learned Multi-Scale Decay Functions')
    plt.legend(fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('tise_decay_functions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: tise_decay_functions.png")

    # Plot 4: Learned Frequencies Visualization
    with torch.no_grad():
        omega_learned = model.tise.omega.cpu().numpy()
        phi_learned = model.tise.phi.cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(range(len(omega_learned)), np.abs(omega_learned), color='#1f77b4', alpha=0.8)
    axes[0].set_xlabel('Dimension Index')
    axes[0].set_ylabel('|ω| (frequency magnitude)')
    axes[0].set_title('TISE Learned Periodic Frequencies')
    axes[0].grid(True, alpha=0.3, axis='y')

    axes[1].bar(range(len(phi_learned)), phi_learned, color='#ff7f0e', alpha=0.8)
    axes[1].set_xlabel('Dimension Index')
    axes[1].set_ylabel('φ (phase shift)')
    axes[1].set_title('TISE Learned Phase Shifts')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('tise_learned_periodic.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: tise_learned_periodic.png")

    # ---- 8. Save results for model comparison ----
    results = {
        'model': 'TISE-LSTM',
        'mae_normalized': mae,
        'mse_normalized': mse,
        'rmse_normalized': rmse,
        'r2': r2,
        'mae_mm': mae * MAX_FULL_LEVEL,
        'rmse_mm': rmse * MAX_FULL_LEVEL,
        'params': total_params,
        'epochs': EPOCHS,
        'best_val_loss': best_val_loss,
    }
    pd.DataFrame([results]).to_csv('tise_lstm_results.csv', index=False)
    print("\n  Saved: tise_lstm_results.csv")

    # Save model checkpoint
    torch.save({
        'model_state_dict': model.state_dict(),
        'hyperparams': {
            'n_features': n_feat,
            'd_periodic': D_PERIODIC,
            'd_decay': D_DECAY,
            'd_linear': D_LINEAR,
            'd_time': D_TIME,
            'hidden_size': HIDDEN_SIZE,
            'num_layers': NUM_LAYERS,
            'dropout': DROPOUT,
            'look_back': LOOK_BACK,
        },
        'scaler_feat_min': scaler_feat.data_min_,
        'scaler_feat_max': scaler_feat.data_max_,
        'td_min': td_min,
        'td_max': td_max,
        'feat_mean': feat_mean_train,
        'sensor_features': sensor_features,
    }, 'tise_lstm_checkpoint.pt')
    print("  Saved: tise_lstm_checkpoint.pt")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()

"""
TISE-Transformer: Time-aware Irregular Sampling Encoding with Transformer
for IoT Waste Bin Fill Level Prediction

Key insight: TISE replaces Transformer's fixed sinusoidal positional encoding
with a learnable, decay-aware time encoding designed for irregular time series.

Standard Transformer:  x + PositionalEncoding(position_index)
TISE-Transformer:      DecayGate(x, Δt) + TISE(Δt)

Usage:
    source venv_mac/bin/activate && python tise_transformer.py
"""

import math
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
# 1. TISE-Transformer Model
# ============================================================

class TISE_Transformer(nn.Module):
    """
    TISE + Transformer-LSTM Hybrid.

    TISE replaces standard positional encoding. A Transformer layer captures
    global cross-timestep attention, followed by a lightweight LSTM that
    captures local sequential dependencies. This hybrid design works well
    on small IoT datasets where pure Transformers tend to overfit.

    Data flow:
      raw features → DecayGating → FeatureProj → + TISE(Δt)
                                                    │
                                              TransformerEncoder  (global attention)
                                                    │
                                                  LSTM            (local sequential)
                                                    │
                                              Prediction Head
    """

    def __init__(self, n_features, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=128, dropout=0.2,
                 d_periodic=8, d_decay=4, d_linear=4,
                 lstm_hidden=32):
        super().__init__()

        self.d_model = d_model

        # TISE: produces d_model-dim time encoding + decay values
        self.tise = TISE(d_periodic, d_decay, d_linear, d_model)
        self.decay_gating = DecayGating(d_decay, n_features)

        # Project gated sensor features to d_model dimensions
        self.feature_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.enc_dropout = nn.Dropout(dropout)

        # Transformer Encoder (global cross-timestep attention)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Lightweight LSTM (local sequential dependencies after attention)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )

        # Prediction head
        self.prediction_head = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Linear(lstm_hidden, lstm_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_features, delta_t, x_mean):
        B, L, _ = x_features.shape

        # Step 1: TISE encoding (replaces positional encoding)
        time_enc, decay = self.tise(delta_t)

        # Step 2: Decay-gate the raw features
        x_gated = self.decay_gating(x_features, decay, x_mean)

        # Step 3: Project features + add TISE time encoding
        x_proj = self.feature_proj(x_gated)
        x_encoded = self.enc_dropout(x_proj + time_enc)

        # Step 4: Transformer for global attention
        attn_out = self.transformer_encoder(x_encoded)      # (B, L, d_model)

        # Step 5: LSTM for local sequential modeling
        lstm_out, _ = self.lstm(attn_out)
        last_hidden = lstm_out[:, -1, :]                    # (B, lstm_hidden)

        # Step 6: Predict
        pred = self.prediction_head(last_hidden)
        return pred


# ============================================================
# 3. Dataset (same as tise_lstm.py)
# ============================================================

class BinFillDataset(Dataset):
    def __init__(self, features, time_diffs, targets, look_back):
        self.features = features
        self.time_diffs = time_diffs
        self.targets = targets
        self.look_back = look_back

    def __len__(self):
        return len(self.features) - self.look_back

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.features[idx: idx + self.look_back]),
            torch.FloatTensor(self.time_diffs[idx: idx + self.look_back]),
            torch.FloatTensor([self.targets[idx + self.look_back]]),
        )


# ============================================================
# 4. Training & Evaluation (same interface as tise_lstm.py)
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
# 5. Attention Visualization Helper
# ============================================================

def extract_attention_weights(model, loader, x_mean_tensor, device):
    """Extract attention weights from the first Transformer layer for visualization."""
    model.eval()
    hooks = []
    attn_weights_list = []

    def hook_fn(module, input, output):
        # TransformerEncoderLayer uses nn.MultiheadAttention internally
        pass

    # Use a forward hook on the self-attention module
    first_layer = model.transformer_encoder.layers[0]
    attn_module = first_layer.self_attn

    stored = {}
    orig_forward = attn_module.forward

    def patched_forward(*args, **kwargs):
        kwargs['need_weights'] = True
        kwargs['average_attn_weights'] = True
        out, weights = orig_forward(*args, **kwargs)
        stored['weights'] = weights.detach().cpu()
        return out, weights

    attn_module.forward = patched_forward

    with torch.no_grad():
        for x_feat, delta_t, y in loader:
            x_feat = x_feat.to(device)
            delta_t = delta_t.to(device)
            _ = model(x_feat, delta_t, x_mean_tensor)
            if 'weights' in stored:
                attn_weights_list.append(stored['weights'])
            break  # only need one batch

    attn_module.forward = orig_forward

    if attn_weights_list:
        return attn_weights_list[0].numpy()  # (B, L+1, L+1)
    return None


# ============================================================
# 6. Main Pipeline
# ============================================================

def main():
    print("=" * 65)
    print("TISE-Transformer: Time-aware Irregular Sampling + Transformer")
    print("=" * 65)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Hyperparameters ----
    LOOK_BACK = 24
    BATCH_SIZE = 64
    EPOCHS = 150
    LR = 5e-4
    D_MODEL = 32
    NHEAD = 2
    NUM_LAYERS = 1           # single Transformer layer for global attention
    DIM_FF = 64
    DROPOUT = 0.25
    D_PERIODIC = 8
    D_DECAY = 4
    D_LINEAR = 4
    LSTM_HIDDEN = 32         # lightweight LSTM for local patterns
    MAX_FULL_LEVEL = 950.0
    PATIENCE = 25

    # ---- 1. Load data (same pipeline as tise_lstm.py) ----
    print("\n[1/7] Loading data...")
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

    sensor_features = ['prev_fillrate', 'prev_battery', 'Hour', 'DayOfWeek', 'Change in Volume']
    sensor_features = [f for f in sensor_features if f in df.columns]
    target = 'fillrate'

    print(f"  Sensor features: {sensor_features}")
    print(f"  Total samples: {len(df)}")

    # ---- 2. Normalize ----
    print("\n[2/7] Normalizing...")
    scaler_feat = MinMaxScaler()
    feat_values = scaler_feat.fit_transform(df[sensor_features].values)

    raw_td = df['time_diff'].values.copy()
    log_td = np.log1p(raw_td)
    td_min, td_max = log_td.min(), log_td.max()
    norm_td = (log_td - td_min) / (td_max - td_min + 1e-8)

    targets = df[target].values

    train_size = int(len(feat_values) * 0.8)
    feat_mean_train = feat_values[:train_size].mean(axis=0)

    # ---- 3. Create datasets ----
    print("\n[3/7] Creating datasets...")
    n_total = len(feat_values) - LOOK_BACK
    n_train = int(n_total * 0.8)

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

    print(f"  Train: {len(train_dataset)} | Test: {len(test_dataset)} | Window: {LOOK_BACK}")

    # ---- 4. Build model ----
    print("\n[4/7] Building TISE-Transformer model...")
    n_feat = len(sensor_features)

    model = TISE_Transformer(
        n_features=n_feat,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FF,
        dropout=DROPOUT,
        d_periodic=D_PERIODIC,
        d_decay=D_DECAY,
        d_linear=D_LINEAR,
        lstm_hidden=LSTM_HIDDEN,
    ).to(device)

    x_mean_tensor = torch.FloatTensor(feat_mean_train).to(device)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"  Total parameters: {total_params:,}")
    print(f"  Architecture:")
    print(f"    TISE:        periodic={D_PERIODIC}, decay={D_DECAY}, linear={D_LINEAR} -> d_model={D_MODEL}")
    print(f"    Feature proj: {n_feat} -> {D_MODEL}")
    print(f"    Transformer: d_model={D_MODEL}, heads={NHEAD}, layers={NUM_LAYERS}, ff={DIM_FF}")
    print(f"    LSTM tail:   {D_MODEL} -> {LSTM_HIDDEN}")
    print(f"    Prediction:  {LSTM_HIDDEN} -> {LSTM_HIDDEN//2} -> 1 (sigmoid)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6
    )
    criterion = nn.MSELoss()

    # ---- 5. Train ----
    print("\n[5/7] Training...")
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
                  f"Train: {train_loss:.6f}  Val: {val_loss:.6f}  "
                  f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        if patience_counter >= PATIENCE:
            print(f"  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    model.load_state_dict(best_state)
    actual_epochs = len(train_losses)
    print(f"\n  Trained {actual_epochs} epochs, best val loss: {best_val_loss:.6f}")

    # ---- 6. Evaluate ----
    print("\n[6/7] Final evaluation...")
    _, preds, y_true = evaluate(model, test_loader, criterion,
                                x_mean_tensor, device)
    preds = np.clip(preds, 0, 1)

    mae = mean_absolute_error(y_true, preds)
    mse = mean_squared_error(y_true, preds)
    rmse = np.sqrt(mse)
    ss_res = np.sum((y_true - preds) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    print("=" * 55)
    print("TISE-Transformer Results (Fill Rate, 0-1 Scale):")
    print(f"  MAE  : {mae:.4f}")
    print(f"  MSE  : {mse:.6f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"  MAE  (mm): {mae * MAX_FULL_LEVEL:.1f}")
    print(f"  RMSE (mm): {rmse * MAX_FULL_LEVEL:.1f}")
    print("=" * 55)

    # ---- 7. Visualizations ----
    print("\n[7/7] Generating plots...")

    # Plot 1: Prediction vs Ground Truth
    plt.figure(figsize=(15, 6))
    plt.plot(y_true, label='True Fill Rate', color='#1f77b4', alpha=0.8, linewidth=1)
    plt.plot(preds, label='TISE-Transformer Predicted', color='#e377c2',
             linestyle='--', alpha=0.9, linewidth=1)
    plt.title(f'TISE-Transformer Fill Rate Prediction (MAE={mae:.4f}, R²={r2:.4f})')
    plt.xlabel('Time Steps')
    plt.ylabel('Fill Rate (0-1)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('tise_transformer_prediction.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: tise_transformer_prediction.png")

    # Plot 2: Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, actual_epochs + 1), train_losses,
             label='Train Loss', color='#2ca02c', linewidth=1.5)
    plt.plot(range(1, actual_epochs + 1), val_losses,
             label='Val Loss', color='#d62728', linewidth=1.5)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('TISE-Transformer Training Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('tise_transformer_loss.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: tise_transformer_loss.png")

    # Plot 3: TISE Decay Functions
    with torch.no_grad():
        alpha_learned = nn.functional.softplus(model.tise.alpha_raw).cpu().numpy()
    dt_range = np.linspace(0, 1, 200)
    plt.figure(figsize=(10, 6))
    for i, a in enumerate(alpha_learned):
        plt.plot(dt_range, np.exp(-a * dt_range), label=f'α={a:.3f}', linewidth=1.5)
    plt.xlabel('Normalized Time Interval (Δt)')
    plt.ylabel('Decay Value (confidence)')
    plt.title('TISE-Transformer Learned Decay Functions')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('tise_transformer_decay.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: tise_transformer_decay.png")

    # Plot 4: Attention Heatmap (first batch, first sample)
    attn_weights = extract_attention_weights(model, test_loader, x_mean_tensor, device)
    if attn_weights is not None:
        sample_attn = attn_weights[0]  # (L, L), first sample
        plt.figure(figsize=(10, 8))
        plt.imshow(sample_attn, cmap='viridis', aspect='auto')
        plt.colorbar(label='Attention Weight')
        labels = [f't-{LOOK_BACK - i}' for i in range(LOOK_BACK)]
        tick_positions = list(range(0, len(labels), max(1, len(labels) // 8)))
        plt.xticks(tick_positions, [labels[i] for i in tick_positions], rotation=45, fontsize=8)
        plt.yticks(tick_positions, [labels[i] for i in tick_positions], fontsize=8)
        plt.xlabel('Key Position')
        plt.ylabel('Query Position')
        plt.title('TISE-Transformer Attention Map (Layer 1, Sample 1)')
        plt.tight_layout()
        plt.savefig('tise_transformer_attention.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: tise_transformer_attention.png")

    # Plot 5: Learned Periodic Frequencies
    with torch.no_grad():
        omega_learned = model.tise.omega.cpu().numpy()
        phi_learned = model.tise.phi.cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(range(len(omega_learned)), np.abs(omega_learned), color='#1f77b4', alpha=0.8)
    axes[0].set_xlabel('Dimension')
    axes[0].set_ylabel('|ω|')
    axes[0].set_title('Learned Frequencies')
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[1].bar(range(len(phi_learned)), phi_learned, color='#ff7f0e', alpha=0.8)
    axes[1].set_xlabel('Dimension')
    axes[1].set_ylabel('φ')
    axes[1].set_title('Learned Phase Shifts')
    axes[1].grid(True, alpha=0.3, axis='y')
    plt.suptitle('TISE-Transformer Periodic Encoding Parameters', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig('tise_transformer_periodic.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: tise_transformer_periodic.png")

    # ---- Save results ----
    results = {
        'model': 'TISE-Transformer',
        'mae_normalized': mae,
        'mse_normalized': mse,
        'rmse_normalized': rmse,
        'r2': r2,
        'mae_mm': mae * MAX_FULL_LEVEL,
        'rmse_mm': rmse * MAX_FULL_LEVEL,
        'params': total_params,
        'epochs': actual_epochs,
        'best_val_loss': best_val_loss,
    }
    pd.DataFrame([results]).to_csv('tise_transformer_results.csv', index=False)
    print("\n  Saved: tise_transformer_results.csv")

    torch.save({
        'model_state_dict': model.state_dict(),
        'hyperparams': {
            'n_features': n_feat, 'd_model': D_MODEL, 'nhead': NHEAD,
            'num_layers': NUM_LAYERS, 'dim_feedforward': DIM_FF,
            'd_periodic': D_PERIODIC, 'd_decay': D_DECAY, 'd_linear': D_LINEAR,
            'dropout': DROPOUT, 'look_back': LOOK_BACK,
            'lstm_hidden': LSTM_HIDDEN,
        },
        'scaler_feat_min': scaler_feat.data_min_,
        'scaler_feat_max': scaler_feat.data_max_,
        'td_min': td_min, 'td_max': td_max,
        'feat_mean': feat_mean_train,
        'sensor_features': sensor_features,
    }, 'tise_transformer_checkpoint.pt')
    print("  Saved: tise_transformer_checkpoint.pt")

    # ---- Print comparison with TISE-LSTM ----
    try:
        lstm_df = pd.read_csv('tise_lstm_results.csv')
        print("\n" + "=" * 55)
        print("Comparison: TISE-LSTM vs TISE-Transformer")
        print("=" * 55)
        print(f"{'Metric':<20} {'TISE-LSTM':>12} {'TISE-Trans':>12} {'Winner':>10}")
        print("-" * 55)
        for metric in ['mae_normalized', 'rmse_normalized', 'r2']:
            v_lstm = lstm_df[metric].values[0]
            v_trans = results[metric]
            if metric == 'r2':
                winner = 'Transformer' if v_trans > v_lstm else 'LSTM'
            else:
                winner = 'Transformer' if v_trans < v_lstm else 'LSTM'
            print(f"  {metric:<18} {v_lstm:>12.4f} {v_trans:>12.4f} {winner:>10}")
        print(f"  {'params':<18} {int(lstm_df['params'].values[0]):>12,} {total_params:>12,}")
        print("=" * 55)
    except FileNotFoundError:
        pass

    print("\nDone!")


if __name__ == '__main__':
    main()

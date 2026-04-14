import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# 1. Read the cleaned file
df = pd.read_csv('new_data/split_by_description/AckWBB1_Pos_2_processed.csv')
df['Time'] = pd.to_datetime(df['Time'], utc=True)
df = df.sort_values('Time')

# 2. Construct target variable: Fill Rate (normalized to 0-1)
MAX_FULL_LEVEL = 950.0 # Set maximum value according to your requirements

# For robustness, clip data range to prevent out-of-bounds, then normalize
df['Full Level'] = df['Full Level'].clip(lower=0, upper=MAX_FULL_LEVEL)
df['fillrate'] = df['Full Level'] / MAX_FULL_LEVEL

# 3. Feature engineering (use fillrate-related features)
# A. Physical features
df['time_diff'] = df['Time'].diff().dt.total_seconds().fillna(0)
df['prev_fillrate'] = df['fillrate'].shift(1)  # Core feature: previous fill rate
df['prev_battery'] = df['Battery'].shift(1)

# B. Temporal features
df['Hour'] = df['Time'].dt.hour
df['DayOfWeek'] = df['Time'].dt.dayofweek

# 4. Cleaning and feature selection
df = df.dropna()

features = ['prev_fillrate', 'prev_battery', 'time_diff', 'Hour', 'DayOfWeek', 'Change in Volume']
# Ensure Change in Volume exists
features = [f for f in features if f in df.columns]

target = 'fillrate' # Current target is fillrate

X = df[features]
y = df[target]

# 5. Split dataset (first 80% for training, last 20% for testing)
train_size = int(len(X) * 0.8)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# 6. Train model (using previously optimal parameters)
model = GradientBoostingRegressor(
    n_estimators=300, 
    learning_rate=0.05, 
    max_depth=4, 
    random_state=42,
    subsample=0.9
)

print(f"Starting model training (Target: {target})...")
model.fit(X_train, y_train)

# Extract training loss at each stage (each tree/estimator = one "epoch")
train_scores = model.train_score_  # Deviance (loss) at each stage

# Calculate validation loss at each stage using staged_predict
val_scores = []
for y_pred_staged in model.staged_predict(X_test):
    y_pred_staged = np.clip(y_pred_staged, 0, 1)  # Clip predictions to [0, 1]
    val_loss = mean_squared_error(y_test, y_pred_staged)
    val_scores.append(val_loss)

epochs = range(1, len(train_scores) + 1)

# 7. Predict
preds = model.predict(X_test)
# Physical constraint: predicted fillrate must be between 0-1
preds = np.clip(preds, 0, 1)

# 8. Calculate metrics (for Fill Rate)
mse = mean_squared_error(y_test, preds)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mse)

print("="*40)
print(f"Fill Rate  (0-1 Scale):")
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print("="*40)

# 9. Visualization
# Plot 1: Prediction vs Ground Truth
plt.figure(figsize=(15, 6))
plt.plot(y_test.values, label='True Fill Rate', color='#1f77b4', alpha=0.8)
plt.plot(preds, label='Predicted Fill Rate', color='#ff7f0e', linestyle='--', alpha=0.9)
plt.title(f'Fill Rate  (MAE={mae:.4f})')
plt.ylabel('Fill Rate (0-1)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('GBR_prediction_normalized.png', dpi=150, bbox_inches='tight')
plt.close()

# Plot 2: Training and Validation Loss Curve
plt.figure(figsize=(10, 6))
plt.plot(epochs, train_scores, label='Train Loss', color='#2ca02c', linewidth=1.5)
plt.plot(epochs, val_scores, label='Val Loss', color='#d62728', linewidth=1.5)
plt.xlabel('Number of Estimators ')
plt.ylabel('Loss (MSE)')
plt.title('GBR Loss Curve')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('GBR_loss.png', dpi=150, bbox_inches='tight')
plt.close()


import joblib

# Save model (assuming model is your trained GradientBoostingRegressor)
joblib.dump(model, 'bin_fill_model.pkl')

# Save scaler (if you previously used normalization, save it for safety)
# Your new model divides by maximum value directly (0-950), no scaler needed, but remember MAX_FULL_LEVEL
print("Model saved as bin_fill_model.pkl")
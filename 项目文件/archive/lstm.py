import os
import sys

# Force Python to use unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# Suppress TensorFlow warnings and mutex messages - MUST BE BEFORE ANY TF IMPORTS
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Only show errors
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Force single-threaded mode to avoid mutex issues
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')  # Suppress TensorFlow logs
    tf.config.set_visible_devices([], 'GPU')
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
except Exception as e:
    print(f"ERROR loading TensorFlow: {e}")
    sys.exit(1)


# 1. Read data
df = pd.read_csv('new_data/split_by_description/AckWBB1_Pos_2_processed.csv')
df['Time'] = pd.to_datetime(df['Time'], utc=True)
df = df.sort_values('Time')

# Define MAX_FULL_LEVEL for normalization (same as GBR.py)
MAX_FULL_LEVEL = 950.0

# 2. Construct target variable: Fill Rate (normalized to 0-1) - same as GBR.py
df['Full Level'] = df['Full Level'].clip(lower=0, upper=MAX_FULL_LEVEL)
df['fillrate'] = df['Full Level'] / MAX_FULL_LEVEL

# 3. Feature engineering (use fillrate-related features) - same as GBR.py
# A. Physical features
df['time_diff'] = df['Time'].diff().dt.total_seconds().fillna(0)
df['prev_fillrate'] = df['fillrate'].shift(1)  # Core feature: previous fill rate
df['prev_battery'] = df['Battery'].shift(1)

# B. Temporal features
df['Hour'] = df['Time'].dt.hour
df['DayOfWeek'] = df['Time'].dt.dayofweek

# 4. Cleaning and feature selection - same as GBR.py
df = df.dropna()

features = ['prev_fillrate', 'prev_battery', 'time_diff', 'Hour', 'DayOfWeek', 'Change in Volume']
# Ensure Change in Volume exists
features = [f for f in features if f in df.columns]

target = 'fillrate'  # Target is fillrate (same as GBR.py)

# Prepare feature matrix and target
df_features = df[features].copy()
df_target = df[target].copy()

# 5. Normalization
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaled_X = scaler_X.fit_transform(df_features)

scaler_y = MinMaxScaler(feature_range=(0, 1))
scaled_y = scaler_y.fit_transform(df_target.values.reshape(-1, 1)).flatten()

# 6. Create time series data structure (Sliding Window)
def create_dataset(X_data, y_data, look_back=1):
    X, Y = [], []
    for i in range(len(X_data) - look_back - 1):
        # Take all features from the past look_back time steps
        X.append(X_data[i:(i + look_back), :])
        # Take target (fillrate) from the next time step
        Y.append(y_data[i + look_back]) 
    return np.array(X), np.array(Y)

look_back = 24
X, y = create_dataset(scaled_X, scaled_y, look_back)

# 7. Split training and test sets
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 8. Build and train LSTM
model = Sequential()
model.add(LSTM(50, input_shape=(look_back, X_train.shape[2]))) 
model.add(Dense(1))
model.compile(loss='mean_squared_error', optimizer='adam')

# Train
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=1)

# ==========================================
# 7. Prediction and denormalization (new section for model evaluation)
# ==========================================

# Make predictions
train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

# Denormalization function for target (fillrate is 0-1, so just use scaler_y)
def denormalize_target(pred_scaled):
    return scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()

# Restore prediction values to real values (fillrate in 0-1 scale)
# Since fillrate is already 0-1, denormalization just scales back
y_test_real = denormalize_target(y_test)
test_predict_real = denormalize_target(test_predict)

# Prepare normalized values for evaluation (0-1 scale) - same as GBR.py
# y_test and test_predict are already in normalized scale (0-1)
test_predict_normalized = np.clip(test_predict.reshape(-1), 0, 1)  # Ensure predictions are in [0, 1]
y_test_normalized = y_test.reshape(-1)

# Calculate metrics on normalized scale (0-1) - same as GBR.py
mse_normalized = mean_squared_error(y_test_normalized, test_predict_normalized)
mae_normalized = mean_absolute_error(y_test_normalized, test_predict_normalized)
rmse_normalized = np.sqrt(mse_normalized)

# Calculate metrics on original scale for reference
mse_real = mean_squared_error(y_test_real, test_predict_real)
mae_real = mean_absolute_error(y_test_real, test_predict_real)
rmse_real = np.sqrt(mse_real)

# 8. Visualize results
# Plot : Normalized scale (0-1) 
plt.figure(figsize=(15, 6))
plt.plot(y_test_normalized, label='True Fill Rate', color='#1f77b4', alpha=0.8)
plt.plot(test_predict_normalized, label='Predicted Fill Rate', color='#ff7f0e', linestyle='--', alpha=0.9)
plt.title(f'Fill Rate (0-1 Scale) - MAE={mae_normalized:.4f}')
plt.xlabel('Time Steps')
plt.ylabel('Fill Rate (0-1)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('lstm_prediction_normalized.png', dpi=150, bbox_inches='tight')
plt.close()

# Plot Loss curve
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('LSTM Loss curve')
plt.xlabel('Number of Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.savefig('lstm_loss.png', dpi=150, bbox_inches='tight')
plt.close()

print("="*40)
print(f"Fill Rate  (0-1 Scale):")
print(f"MAE  : {mae_normalized:.4f}")
print(f"MSE  : {mse_normalized:.4f}")
print(f"RMSE : {rmse_normalized:.4f}")
print("="*40)
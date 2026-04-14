import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib

# Constants
MAX_FULL_LEVEL = 950.0

def get_gbr_results():
    """Calculate GBR results"""
    print("Calculating GBR results...")
    
    # Load data
    df = pd.read_csv('new_data/split_by_description/AckWBB1_Pos_2_processed.csv')
    df['Time'] = pd.to_datetime(df['Time'], utc=True)
    df = df.sort_values('Time')
    
    # Prepare data same as GBR.py
    df['Full Level'] = df['Full Level'].clip(lower=0, upper=MAX_FULL_LEVEL)
    df['fillrate'] = df['Full Level'] / MAX_FULL_LEVEL
    df['time_diff'] = df['Time'].diff().dt.total_seconds().fillna(0)
    df['prev_fillrate'] = df['fillrate'].shift(1)
    df['prev_battery'] = df['Battery'].shift(1)
    df['Hour'] = df['Time'].dt.hour
    df['DayOfWeek'] = df['Time'].dt.dayofweek
    df = df.dropna()
    
    features = ['prev_fillrate', 'prev_battery', 'time_diff', 'Hour', 'DayOfWeek', 'Change in Volume']
    features = [f for f in features if f in df.columns]
    
    X = df[features]
    y = df['fillrate']
    
    # Split
    train_size = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    
    # Load or train GBR model
    try:
        gbr_model = joblib.load('bin_fill_model.pkl')
        print("  Loaded existing GBR model")
    except:
        print("  Training GBR model...")
        gbr_model = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            random_state=42, subsample=0.9
        )
        gbr_model.fit(X_train, y_train)
        joblib.dump(gbr_model, 'bin_fill_model.pkl')
    
    # Predict and calculate metrics
    gbr_pred = gbr_model.predict(X_test)
    gbr_pred = np.clip(gbr_pred, 0, 1)
    
    gbr_mae = mean_absolute_error(y_test, gbr_pred)
    gbr_rmse = np.sqrt(mean_squared_error(y_test, gbr_pred))
    
    return {
        'mae_normalized': gbr_mae,
        'rmse_normalized': gbr_rmse,
        'mae_mm': gbr_mae * MAX_FULL_LEVEL,
        'rmse_mm': gbr_rmse * MAX_FULL_LEVEL
    }

def get_lstm_results():
    """Get LSTM results - update these values after running lstm.py"""
    print("\nGetting LSTM results...")
    
    # Update these values after running lstm.py
    # You can also read from a saved file or parse lstm.py output
    # For now, using default values - UPDATE THESE after running lstm.py
    lstm_mae_norm = 0.097   # UPDATE: Replace with actual LSTM MAE from lstm.py output
    lstm_rmse_norm = 0.146  # UPDATE: Replace with actual LSTM RMSE from lstm.py output
    
    print(f"  Using LSTM results: MAE={lstm_mae_norm:.3f}, RMSE={lstm_rmse_norm:.3f}")
    print("  (Update these values in the script after running lstm.py)")
    
    return {
        'mae_normalized': lstm_mae_norm,
        'rmse_normalized': lstm_rmse_norm,
        'mae_mm': lstm_mae_norm * MAX_FULL_LEVEL,
        'rmse_mm': lstm_rmse_norm * MAX_FULL_LEVEL
    }

def plot_comparison(gbr_results, lstm_results):
    """Create comparison plots"""
    models = ['LSTM (resampled)', 'GBR (tree model)']
    
    # Extract data - LSTM first, then GBR
    mae_normalized = [lstm_results['mae_normalized'], gbr_results['mae_normalized']]
    rmse_normalized = [lstm_results['rmse_normalized'], gbr_results['rmse_normalized']]
    mae_mm = [lstm_results['mae_mm'], gbr_results['mae_mm']]
    rmse_mm = [lstm_results['rmse_mm'], gbr_results['rmse_mm']]
    
    x_pos = np.arange(len(models))
    width = 0.35
    
    # Plot 1: Absolute error (mm)
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    bars1_mae = ax1.bar(x_pos - width/2, mae_mm, width, label='MAE (mm)', color='#1f77b4', alpha=0.8)
    bars1_rmse = ax1.bar(x_pos + width/2, rmse_mm, width, label='RMSE (mm)', color='#ff7f0e', alpha=0.8)
    
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Error (mm)', fontsize=12)
    ax1.set_title('Model comparison on test set (absolute error)', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(models)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1_mae, bars1_rmse]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}',
                    ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('model_comparison_absolute_error.png', dpi=150, bbox_inches='tight')
    print("\n  ✓ Saved: model_comparison_absolute_error.png")
    plt.close()
    
    # Plot 2: Normalized error (0-1)
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    bars2_mae = ax2.bar(x_pos - width/2, mae_normalized, width, label='Normalized MAE', color='#1f77b4', alpha=0.8)
    bars2_rmse = ax2.bar(x_pos + width/2, rmse_normalized, width, label='Normalized RMSE', color='#ff7f0e', alpha=0.8)
    
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Error as fraction of capacity', fontsize=12)
    ax2.set_title('Model comparison on test set (normalized to 0-1)', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(models)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars2_mae, bars2_rmse]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('model_comparison_normalized_error.png', dpi=150, bbox_inches='tight')
    print("  ✓ Saved: model_comparison_normalized_error.png")
    plt.close()
    
    # Print summary
    print("\n" + "="*50)
    print("Model Comparison Summary")
    print("="*50)
    for i, model in enumerate(models):
        print(f"\n{model}:")
        print(f"  Normalized MAE: {mae_normalized[i]:.4f}")
        print(f"  Normalized RMSE: {rmse_normalized[i]:.4f}")
        print(f"  MAE (mm): {mae_mm[i]:.1f}")
        print(f"  RMSE (mm): {rmse_mm[i]:.1f}")
    print("="*50)

if __name__ == "__main__":
    print("="*50)
    print("Model Comparison Script")
    print("="*50)
    
    # Get results
    gbr_results = get_gbr_results()
    lstm_results = get_lstm_results()
    
    # Create plots
    plot_comparison(gbr_results, lstm_results)
    print("\nComparison plots generated successfully!")

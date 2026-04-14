import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
import joblib

# Constants
MAX_FULL_LEVEL = 950.0

def analyze_feature_importance():
    """Analyze feature importance from GBR model"""
    print("Loading data and model...")
    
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
    
    # Load or train model
    try:
        model = joblib.load('bin_fill_model.pkl')
        print("  Loaded existing GBR model")
    except:
        print("  Training GBR model...")
        model = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            random_state=42, subsample=0.9
        )
        model.fit(X_train, y_train)
        joblib.dump(model, 'bin_fill_model.pkl')
    
    # Get feature importance
    feature_importance = model.feature_importances_
    
    # Create DataFrame for easier handling
    importance_df = pd.DataFrame({
        'feature': features,
        'importance': feature_importance
    })
    
    # Sort by importance (ascending - least important first)
    importance_df = importance_df.sort_values('importance', ascending=True)
    
    # Assign ranks (1 = least important, 6 = most important)
    # After sorting ascending, first row gets rank 1, last row gets rank 6
    importance_df['rank'] = range(1, len(importance_df) + 1)
    
    print("\nFeature Importance Analysis:")
    print("="*50)
    for idx, row in importance_df.iterrows():
        print(f"{row['feature']:20s} - Importance: {row['importance']:.4f} - Rank: {row['rank']}")
    print("="*50)
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Create horizontal bar chart
    y_pos = np.arange(len(importance_df))
    bars = ax.barh(y_pos, importance_df['rank'], color='#1f77b4', alpha=0.8)
    
    # Customize chart
    ax.set_yticks(y_pos)
    ax.set_yticklabels(importance_df['feature'])
    ax.set_xlabel('Relative importance (rank)', fontsize=12)
    ax.set_ylabel('Features', fontsize=12)
    ax.set_title('Feature importance (qualitative ranking)', fontsize=14, fontweight='bold')
    ax.set_xlim(0, len(features) + 1)
    ax.set_xticks(range(0, len(features) + 1))
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add rank labels on bars
    for i, (idx, row) in enumerate(importance_df.iterrows()):
        ax.text(row['rank'] + 0.1, i, f"Rank {int(row['rank'])}", 
                va='center', fontsize=10, fontweight='bold')
    
    # Invert y-axis so most important is at bottom
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    print("\n  ✓ Saved: feature_importance.png")
    plt.close()
    
    return importance_df

if __name__ == "__main__":
    print("="*50)
    print("Feature Importance Analysis")
    print("="*50)
    
    importance_df = analyze_feature_importance()
    print("\nAnalysis complete!")


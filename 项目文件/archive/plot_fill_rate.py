import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read the processed data file
df = pd.read_csv('new_data/split_by_description/AckWBB1_Pos_2_processed.csv')

# Convert Time column to datetime
df['Time'] = pd.to_datetime(df['Time'], utc=True)

# Sort by time to ensure proper ordering
df = df.sort_values('Time').reset_index(drop=True)

# Calculate fill rate (normalized to 0-1)
MAX_FULL_LEVEL = 950.0  # Maximum capacity based on xgboost.py
df['Full Level'] = df['Full Level'].clip(lower=0, upper=MAX_FULL_LEVEL)
df['Fill Rate'] = df['Full Level'] / MAX_FULL_LEVEL

# Create the line plot
plt.figure(figsize=(14, 7))
plt.plot(df['Time'], df['Fill Rate'], linewidth=1.5, color='#1f77b4', alpha=0.8)

# Customize the plot
plt.title('Bin Fill Rate Over Time - AckWBB1_Pos_2', fontsize=16, fontweight='bold')
plt.xlabel('Time', fontsize=12)
plt.ylabel('Fill Rate (0-1)', fontsize=12)
plt.grid(True, alpha=0.3, linestyle='--')

# Format x-axis to show dates clearly
plt.xticks(rotation=45, ha='right')

# Set y-axis limits to show full range
plt.ylim(0, 1.05)

# Add some statistics text
mean_fill_rate = df['Fill Rate'].mean()
max_fill_rate = df['Fill Rate'].max()
min_fill_rate = df['Fill Rate'].min()
stats_text = f'Mean: {mean_fill_rate:.3f} | Max: {max_fill_rate:.3f} | Min: {min_fill_rate:.3f}'
plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
         fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Display the plot (do not save)
plt.show()






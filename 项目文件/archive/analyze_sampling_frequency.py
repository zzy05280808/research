import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta

# Read the processed data file
df = pd.read_csv('new_data/split_by_description/AckWBB1_Pos_2_processed.csv')

# Convert Time column to datetime
df['Time'] = pd.to_datetime(df['Time'], utc=True)

# Sort by time to ensure proper ordering
df = df.sort_values('Time').reset_index(drop=True)

# Calculate time intervals between consecutive samples
df['time_diff'] = df['Time'].diff()

# Convert to minutes for easier interpretation
df['interval_minutes'] = df['time_diff'].dt.total_seconds() / 60

# Remove the first row (which has NaN for interval)
df_intervals = df[df['interval_minutes'].notna()].copy()

# Print summary statistics
print("=" * 60)
print("Sampling Frequency Analysis - AckWBB1_Pos_2")
print("=" * 60)
print(f"\nTotal number of data points: {len(df)}")
print(f"Number of intervals: {len(df_intervals)}")
print(f"\nTime range:")
print(f"  Start: {df['Time'].min()}")
print(f"  End: {df['Time'].max()}")
print(f"  Duration: {(df['Time'].max() - df['Time'].min()).days} days")

print(f"\nInterval Statistics (minutes):")
print(f"  Mean: {df_intervals['interval_minutes'].mean():.2f} minutes")
print(f"  Median: {df_intervals['interval_minutes'].median():.2f} minutes")
print(f"  Std Dev: {df_intervals['interval_minutes'].std():.2f} minutes")
print(f"  Min: {df_intervals['interval_minutes'].min():.2f} minutes")
print(f"  Max: {df_intervals['interval_minutes'].max():.2f} minutes")
print(f"  25th percentile: {df_intervals['interval_minutes'].quantile(0.25):.2f} minutes")
print(f"  75th percentile: {df_intervals['interval_minutes'].quantile(0.75):.2f} minutes")

# Count common intervals
print(f"\nMost common intervals:")
interval_counts = df_intervals['interval_minutes'].value_counts().head(10)
for interval, count in interval_counts.items():
    percentage = (count / len(df_intervals)) * 100
    print(f"  {interval:.1f} minutes: {count} times ({percentage:.1f}%)")

# Count intervals by category
short_intervals = (df_intervals['interval_minutes'] < 10).sum()
medium_intervals = ((df_intervals['interval_minutes'] >= 10) & (df_intervals['interval_minutes'] < 30)).sum()
long_intervals = (df_intervals['interval_minutes'] >= 30).sum()

print(f"\nInterval Categories:")
print(f"  < 10 minutes: {short_intervals} ({short_intervals/len(df_intervals)*100:.1f}%)")
print(f"  10-30 minutes: {medium_intervals} ({medium_intervals/len(df_intervals)*100:.1f}%)")
print(f"  >= 30 minutes: {long_intervals} ({long_intervals/len(df_intervals)*100:.1f}%)")

# Create individual visualizations

# 1. Histogram of intervals
plt.figure(figsize=(10, 6))
plt.hist(df_intervals['interval_minutes'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
plt.axvline(df_intervals['interval_minutes'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df_intervals["interval_minutes"].mean():.1f} min')
plt.axvline(df_intervals['interval_minutes'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df_intervals["interval_minutes"].median():.1f} min')
plt.xlabel('Interval (minutes)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Distribution of Sampling Intervals - AckWBB1_Pos_2', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 2. Time series of intervals
plt.figure(figsize=(14, 6))
plt.plot(df_intervals['Time'], df_intervals['interval_minutes'], marker='o', markersize=2, alpha=0.6, linewidth=0.5, color='darkorange')
plt.axhline(df_intervals['interval_minutes'].mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean: {df_intervals["interval_minutes"].mean():.1f} min')
plt.xlabel('Time', fontsize=12)
plt.ylabel('Interval (minutes)', fontsize=12)
plt.title('Sampling Interval Over Time - AckWBB1_Pos_2', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 3. Box plot
plt.figure(figsize=(8, 6))
box_data = [df_intervals['interval_minutes']]
bp = plt.boxplot(box_data, vert=True, patch_artist=True, labels=['Sampling Intervals'])
bp['boxes'][0].set_facecolor('lightblue')
bp['boxes'][0].set_alpha(0.7)
plt.ylabel('Interval (minutes)', fontsize=12)
plt.title('Box Plot of Sampling Intervals - AckWBB1_Pos_2', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# 4. Interval category pie chart
plt.figure(figsize=(8, 8))
categories = ['< 10 min', '10-30 min', '>= 30 min']
sizes = [short_intervals, medium_intervals, long_intervals]
colors = ['#ff9999', '#66b3ff', '#99ff99']
explode = (0.05, 0.05, 0.05)
plt.pie(sizes, explode=explode, labels=categories, colors=colors, autopct='%1.1f%%',
        shadow=True, startangle=90)
plt.title('Interval Categories Distribution - AckWBB1_Pos_2', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Additional analysis: Interval statistics by hour of day
print(f"\n{'=' * 60}")
print("Interval Statistics by Hour of Day")
print("=" * 60)
df_intervals['hour'] = df_intervals['Time'].dt.hour
hourly_stats = df_intervals.groupby('hour')['interval_minutes'].agg(['mean', 'std', 'count'])
print(hourly_stats.to_string())

# Plot hourly interval statistics

# Mean interval by hour
plt.figure(figsize=(12, 6))
hourly_mean = df_intervals.groupby('hour')['interval_minutes'].mean()
hourly_std = df_intervals.groupby('hour')['interval_minutes'].std()
hours = hourly_mean.index
plt.bar(hours, hourly_mean, yerr=hourly_std, alpha=0.7, color='steelblue', capsize=5, edgecolor='black')
plt.xlabel('Hour of Day', fontsize=12)
plt.ylabel('Mean Interval (minutes)', fontsize=12)
plt.title('Mean Sampling Interval by Hour of Day - AckWBB1_Pos_2', fontsize=14, fontweight='bold')
plt.xticks(range(0, 24))
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# Sample count by hour
plt.figure(figsize=(12, 6))
hourly_count = df_intervals.groupby('hour')['interval_minutes'].count()
plt.bar(hours, hourly_count, alpha=0.7, color='coral', edgecolor='black')
plt.xlabel('Hour of Day', fontsize=12)
plt.ylabel('Number of Samples', fontsize=12)
plt.title('Number of Samples by Hour of Day - AckWBB1_Pos_2', fontsize=14, fontweight='bold')
plt.xticks(range(0, 24))
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("Analysis complete!")
print("=" * 60)


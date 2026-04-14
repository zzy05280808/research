"""
Deep Data Analysis: All 67 bins from Eurobodalla IoT waste sensor dataset.
Goal: Find the REAL patterns, challenges, and innovation opportunities.

Usage: source venv_mac/bin/activate && MPLCONFIGDIR=/tmp/mpl python data_deep_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

MAX_FULL_LEVEL = 950.0

def load_all_data():
    """Load raw dataset, basic cleaning."""
    df = pd.read_csv('new_data/bin-sensors-ubidots-historical.csv', sep=';')
    df['Time'] = pd.to_datetime(df['Time'], utc=True)
    df = df.dropna(subset=['Description', 'Full Level', 'Battery'])
    df = df.sort_values('Time')
    df['Full Level'] = pd.to_numeric(df['Full Level'], errors='coerce')
    df['Battery'] = pd.to_numeric(df['Battery'], errors='coerce')
    df['Change in Volume'] = pd.to_numeric(df['Change in Volume'], errors='coerce')
    return df


def analyze_per_bin(df):
    """Per-bin statistics."""
    print("\n" + "=" * 70)
    print("SECTION 1: PER-BIN STATISTICS")
    print("=" * 70)

    bins_stats = []
    for name, grp in df.groupby('Description'):
        grp = grp.sort_values('Time')
        td = grp['Time'].diff().dt.total_seconds().dropna()
        fl = grp['Full Level'].clip(0, MAX_FULL_LEVEL)
        fillrate = fl / MAX_FULL_LEVEL

        # Detect emptying events: fill rate drops > 0.3 in one step
        fr_diff = fillrate.diff()
        n_empty_events = (fr_diff < -0.3).sum()

        # Average fill-empty cycle length
        empty_indices = fr_diff[fr_diff < -0.3].index.tolist()
        cycle_lengths = []
        for i in range(1, len(empty_indices)):
            cycle_len = (grp.loc[empty_indices[i], 'Time'] -
                         grp.loc[empty_indices[i-1], 'Time']).total_seconds() / 3600
            if 0 < cycle_len < 720:  # 0-30 days
                cycle_lengths.append(cycle_len)

        geo = grp['Geolocation'].dropna().iloc[0] if not grp['Geolocation'].dropna().empty else ''
        lat, lon = None, None
        if isinstance(geo, str) and ',' in geo:
            try:
                parts = geo.split(',')
                lat, lon = float(parts[0].strip()), float(parts[1].strip())
            except:
                pass

        stats = {
            'bin_name': name,
            'area': grp['Location Area'].iloc[0] if 'Location Area' in grp.columns else '',
            'n_records': len(grp),
            'time_start': grp['Time'].min(),
            'time_end': grp['Time'].max(),
            'duration_days': (grp['Time'].max() - grp['Time'].min()).total_seconds() / 86400,
            'median_interval_min': td.median() / 60 if len(td) > 0 else np.nan,
            'mean_interval_min': td.mean() / 60 if len(td) > 0 else np.nan,
            'std_interval_min': td.std() / 60 if len(td) > 0 else np.nan,
            'cv_interval': td.std() / td.mean() if len(td) > 0 and td.mean() > 0 else np.nan,
            'pct_interval_gt1h': (td > 3600).mean() * 100 if len(td) > 0 else 0,
            'pct_interval_gt6h': (td > 21600).mean() * 100 if len(td) > 0 else 0,
            'mean_fillrate': fillrate.mean(),
            'std_fillrate': fillrate.std(),
            'max_fillrate': fillrate.max(),
            'n_empty_events': n_empty_events,
            'mean_cycle_hours': np.mean(cycle_lengths) if cycle_lengths else np.nan,
            'mean_battery': grp['Battery'].mean(),
            'min_battery': grp['Battery'].min(),
            'battery_decline': grp['Battery'].iloc[0] - grp['Battery'].iloc[-1] if len(grp) > 1 else 0,
            'lat': lat,
            'lon': lon,
            'n_anomalies': (grp['Full Level'] < 0).sum() + (grp['Full Level'] > MAX_FULL_LEVEL).sum(),
        }
        bins_stats.append(stats)

    stats_df = pd.DataFrame(bins_stats).sort_values('n_records', ascending=False)

    print(f"\nTotal bins: {len(stats_df)}")
    print(f"Total records: {stats_df['n_records'].sum():,}")

    print("\n--- Sample Count Distribution ---")
    for threshold, label in [(5000, '>=5000'), (2000, '2000-5000'),
                              (500, '500-2000'), (0, '<500')]:
        if label.startswith('>'):
            n = (stats_df['n_records'] >= threshold).sum()
        elif '-' in label:
            lo, hi = label.split('-')
            n = ((stats_df['n_records'] >= int(lo)) & (stats_df['n_records'] < 5000)).sum()
        elif label == '500-2000':
            n = ((stats_df['n_records'] >= 500) & (stats_df['n_records'] < 2000)).sum()
        else:
            n = (stats_df['n_records'] < 500).sum()
        print(f"  {label}: {n} bins")
    counts = stats_df['n_records']
    print(f"  Richest bin: {stats_df.iloc[0]['bin_name']} ({stats_df.iloc[0]['n_records']} records)")
    print(f"  Poorest bin: {stats_df.iloc[-1]['bin_name']} ({stats_df.iloc[-1]['n_records']} records)")
    print(f"  Median records per bin: {counts.median():.0f}")

    print("\n--- Sampling Irregularity (CV of interval = std/mean) ---")
    cv = stats_df['cv_interval'].dropna()
    print(f"  Mean CV across bins: {cv.mean():.3f}")
    print(f"  Range: [{cv.min():.3f}, {cv.max():.3f}]")
    print(f"  Bins with CV > 2 (highly irregular): {(cv > 2).sum()}")
    print(f"  Bins with CV > 5 (extremely irregular): {(cv > 5).sum()}")
    top5_irregular = stats_df.nlargest(5, 'cv_interval')[['bin_name', 'cv_interval', 'pct_interval_gt1h', 'n_records']]
    print(f"\n  Top 5 most irregular bins:")
    for _, row in top5_irregular.iterrows():
        print(f"    {row['bin_name']:<45} CV={row['cv_interval']:.2f}  >1h={row['pct_interval_gt1h']:.1f}%  n={row['n_records']}")

    print("\n--- Emptying Events ---")
    print(f"  Total emptying events across all bins: {stats_df['n_empty_events'].sum()}")
    print(f"  Mean per bin: {stats_df['n_empty_events'].mean():.1f}")
    print(f"  Mean fill-empty cycle: {stats_df['mean_cycle_hours'].dropna().mean():.1f} hours")
    top5_busy = stats_df.nlargest(5, 'n_empty_events')[['bin_name', 'n_empty_events', 'mean_cycle_hours']]
    print(f"\n  Top 5 busiest bins (most emptying events):")
    for _, row in top5_busy.iterrows():
        cycle = f"{row['mean_cycle_hours']:.1f}h" if not np.isnan(row['mean_cycle_hours']) else "N/A"
        print(f"    {row['bin_name']:<45} empties={row['n_empty_events']}  cycle={cycle}")

    print("\n--- Data Quality ---")
    anom = stats_df['n_anomalies'].sum()
    print(f"  Total anomalous readings (Full Level<0 or >950): {anom}")
    print(f"  Bins with anomalies: {(stats_df['n_anomalies'] > 0).sum()}")

    return stats_df


def analyze_spatial(stats_df):
    """Spatial analysis: distances, clusters, correlations."""
    print("\n" + "=" * 70)
    print("SECTION 2: SPATIAL ANALYSIS")
    print("=" * 70)

    geo_df = stats_df.dropna(subset=['lat', 'lon']).copy()
    print(f"\n  Bins with valid geolocation: {len(geo_df)}/{len(stats_df)}")

    if len(geo_df) < 2:
        print("  Not enough geolocated bins for spatial analysis.")
        return

    # Calculate pairwise distances (Haversine approximation in meters)
    from math import radians, sin, cos, sqrt, atan2
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371000
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
        return R * 2 * atan2(sqrt(a), sqrt(1-a))

    names = geo_df['bin_name'].values
    lats = geo_df['lat'].values
    lons = geo_df['lon'].values
    n = len(names)

    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = haversine(lats[i], lons[i], lats[j], lons[j])
            distances[i, j] = d
            distances[j, i] = d

    # Distance statistics
    upper = distances[np.triu_indices(n, k=1)]
    print(f"\n--- Pairwise Distance Stats (meters) ---")
    print(f"  Min: {upper.min():.0f}m")
    print(f"  Median: {np.median(upper):.0f}m")
    print(f"  Max: {upper.max():.0f}m")
    print(f"  Pairs < 100m: {(upper < 100).sum()}")
    print(f"  Pairs < 500m: {(upper < 500).sum()}")
    print(f"  Pairs < 1km: {(upper < 1000).sum()}")

    # Find nearest neighbors
    print(f"\n--- Nearest Neighbor for Each Bin ---")
    close_pairs = []
    for i in range(n):
        dists_i = distances[i].copy()
        dists_i[i] = np.inf
        j = np.argmin(dists_i)
        close_pairs.append((names[i], names[j], dists_i[j]))
    close_pairs.sort(key=lambda x: x[2])
    print(f"  10 closest bin pairs:")
    seen = set()
    count = 0
    for a, b, d in close_pairs:
        pair = tuple(sorted([a, b]))
        if pair not in seen:
            seen.add(pair)
            print(f"    {d:>7.0f}m  {a} <-> {b}")
            count += 1
            if count >= 10:
                break

    # Area-level analysis
    print(f"\n--- Area Distribution ---")
    for area, area_df in geo_df.groupby('area'):
        print(f"  {area}: {len(area_df)} bins, "
              f"mean fillrate={area_df['mean_fillrate'].mean():.3f}, "
              f"mean empties={area_df['n_empty_events'].mean():.1f}")

    return distances, geo_df


def analyze_temporal_patterns(df):
    """Cross-bin temporal patterns: daily/weekly cycles, correlations."""
    print("\n" + "=" * 70)
    print("SECTION 3: TEMPORAL PATTERNS")
    print("=" * 70)

    # Get bins with enough data (>2000 records)
    big_bins = df.groupby('Description').filter(lambda x: len(x) >= 2000)
    bin_names = big_bins['Description'].unique()
    print(f"\n  Analyzing {len(bin_names)} bins with >= 2000 records")

    # Resample each bin to hourly to enable cross-bin comparison
    hourly_data = {}
    for name in bin_names:
        grp = big_bins[big_bins['Description'] == name].copy()
        grp = grp.set_index('Time')
        grp['fillrate'] = grp['Full Level'].clip(0, MAX_FULL_LEVEL) / MAX_FULL_LEVEL
        hourly = grp['fillrate'].resample('1h').mean().dropna()
        if len(hourly) > 100:
            hourly_data[name] = hourly

    print(f"  Bins with valid hourly resampled data: {len(hourly_data)}")

    if len(hourly_data) < 2:
        return

    # Daily pattern: average fillrate by hour of day
    print(f"\n--- Hourly Fill Rate Patterns ---")
    hourly_profiles = {}
    for name, series in hourly_data.items():
        profile = series.groupby(series.index.hour).mean()
        hourly_profiles[name] = profile

    profile_df = pd.DataFrame(hourly_profiles)
    mean_profile = profile_df.mean(axis=1)
    std_profile = profile_df.std(axis=1)

    print(f"  Peak hour (highest fill): {mean_profile.idxmax()}:00 (fillrate={mean_profile.max():.3f})")
    print(f"  Low hour (lowest fill): {mean_profile.idxmin()}:00 (fillrate={mean_profile.min():.3f})")
    print(f"  Daily amplitude (max-min): {mean_profile.max() - mean_profile.min():.4f}")
    print(f"  Cross-bin std at peak: {std_profile.loc[mean_profile.idxmax()]:.4f}")

    # Weekly pattern
    print(f"\n--- Day-of-Week Patterns ---")
    weekly_profiles = {}
    for name, series in hourly_data.items():
        profile = series.groupby(series.index.dayofweek).mean()
        weekly_profiles[name] = profile

    weekly_df = pd.DataFrame(weekly_profiles)
    mean_weekly = weekly_df.mean(axis=1)
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    for i in range(7):
        print(f"  {day_names[i]}: {mean_weekly.iloc[i]:.4f}")
    print(f"  Weekend vs Weekday diff: {mean_weekly.iloc[5:7].mean() - mean_weekly.iloc[0:5].mean():.4f}")

    # Cross-bin correlation
    print(f"\n--- Cross-Bin Fill Rate Correlation ---")
    common_index = None
    for name, series in hourly_data.items():
        if common_index is None:
            common_index = series.index
        else:
            common_index = common_index.intersection(series.index)

    if len(common_index) > 50:
        aligned = pd.DataFrame({name: series.reindex(common_index)
                                 for name, series in hourly_data.items()}).dropna(axis=1)
        if aligned.shape[1] >= 2:
            corr_matrix = aligned.corr()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1))
            corr_values = upper_tri.stack().values

            print(f"  Number of bin pairs: {len(corr_values)}")
            print(f"  Mean correlation: {corr_values.mean():.4f}")
            print(f"  Median correlation: {np.median(corr_values):.4f}")
            print(f"  Pairs with corr > 0.5: {(corr_values > 0.5).sum()} ({(corr_values > 0.5).mean()*100:.1f}%)")
            print(f"  Pairs with corr > 0.7: {(corr_values > 0.7).sum()} ({(corr_values > 0.7).mean()*100:.1f}%)")
            print(f"  Pairs with corr < 0: {(corr_values < 0).sum()} ({(corr_values < 0).mean()*100:.1f}%)")

            # Top correlated pairs
            print(f"\n  Top 10 most correlated bin pairs:")
            for i in range(min(10, len(corr_values))):
                idx = np.argsort(corr_values)[::-1][i]
                pair = upper_tri.stack().index[idx]
                print(f"    {corr_values[np.argsort(corr_values)[::-1][i]]:.4f}  "
                      f"{pair[0][:35]:<36} <-> {pair[1][:35]}")

            return aligned, corr_matrix

    return None, None


def analyze_prediction_difficulty(df):
    """Analyze what makes prediction hard: sudden changes, long gaps, etc."""
    print("\n" + "=" * 70)
    print("SECTION 4: PREDICTION DIFFICULTY ANALYSIS")
    print("=" * 70)

    big_bins = df.groupby('Description').filter(lambda x: len(x) >= 1000)
    bin_names = big_bins['Description'].unique()

    results = []
    for name in bin_names:
        grp = big_bins[big_bins['Description'] == name].sort_values('Time').copy()
        fl = grp['Full Level'].clip(0, MAX_FULL_LEVEL)
        fillrate = (fl / MAX_FULL_LEVEL).values

        td = grp['Time'].diff().dt.total_seconds().fillna(600).values

        # Naive persistence MAE
        naive_mae = np.mean(np.abs(fillrate[1:] - fillrate[:-1]))

        # Fraction of "sudden change" steps (|diff| > 0.2)
        diffs = np.abs(np.diff(fillrate))
        pct_sudden = (diffs > 0.2).mean() * 100

        # Autocorrelation at lag 1
        if len(fillrate) > 2:
            ac1 = np.corrcoef(fillrate[:-1], fillrate[1:])[0, 1]
        else:
            ac1 = np.nan

        # How much does time_diff help? Correlation between |diff| and time_diff
        if len(td) > 2:
            corr_td_change = np.corrcoef(td[1:], diffs)[0, 1]
        else:
            corr_td_change = np.nan

        # Predictability: entropy of fillrate distribution
        hist, _ = np.histogram(fillrate, bins=20, range=(0, 1), density=True)
        hist = hist / hist.sum()
        entropy = -np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))

        results.append({
            'bin_name': name,
            'n': len(grp),
            'naive_mae': naive_mae,
            'pct_sudden_change': pct_sudden,
            'autocorr_lag1': ac1,
            'corr_timediff_change': corr_td_change,
            'fillrate_entropy': entropy,
            'mean_fillrate': fillrate.mean(),
            'std_fillrate': fillrate.std(),
        })

    res_df = pd.DataFrame(results).sort_values('naive_mae', ascending=False)

    print(f"\n  Bins analyzed (>=1000 records): {len(res_df)}")

    print(f"\n--- Naive Persistence MAE per Bin ---")
    print(f"  Easiest bin: {res_df.iloc[-1]['bin_name'][:40]} MAE={res_df.iloc[-1]['naive_mae']:.4f}")
    print(f"  Hardest bin: {res_df.iloc[0]['bin_name'][:40]} MAE={res_df.iloc[0]['naive_mae']:.4f}")
    print(f"  Mean naive MAE: {res_df['naive_mae'].mean():.4f}")
    print(f"  Std: {res_df['naive_mae'].std():.4f}")

    print(f"\n--- Sudden Changes (|Δfillrate| > 0.2 in one step) ---")
    print(f"  Mean across bins: {res_df['pct_sudden_change'].mean():.2f}%")
    print(f"  Max: {res_df['pct_sudden_change'].max():.2f}% ({res_df.loc[res_df['pct_sudden_change'].idxmax(), 'bin_name'][:40]})")

    print(f"\n--- Autocorrelation at Lag 1 ---")
    print(f"  Mean: {res_df['autocorr_lag1'].mean():.4f}")
    print(f"  Min: {res_df['autocorr_lag1'].min():.4f} ({res_df.loc[res_df['autocorr_lag1'].idxmin(), 'bin_name'][:40]})")
    print(f"  Max: {res_df['autocorr_lag1'].max():.4f}")
    print(f"  Bins with autocorr < 0.7: {(res_df['autocorr_lag1'] < 0.7).sum()}")

    print(f"\n--- Correlation: time_diff vs |change| ---")
    ctd = res_df['corr_timediff_change'].dropna()
    print(f"  Mean corr(time_diff, |Δfillrate|): {ctd.mean():.4f}")
    print(f"  This means longer gaps {'DO' if ctd.mean() > 0.1 else 'do NOT strongly'} lead to bigger changes")

    print(f"\n--- Hardest-to-Predict Bins (high naive MAE + low autocorr) ---")
    res_df['difficulty'] = res_df['naive_mae'] * (1 - res_df['autocorr_lag1'])
    hard = res_df.nlargest(10, 'difficulty')
    for _, row in hard.iterrows():
        print(f"  {row['bin_name'][:42]:<43} naive_MAE={row['naive_mae']:.4f}  "
              f"AC1={row['autocorr_lag1']:.3f}  sudden={row['pct_sudden_change']:.1f}%")

    return res_df


def analyze_emptying_prediction(df):
    """Analyze emptying events — the truly useful prediction task."""
    print("\n" + "=" * 70)
    print("SECTION 5: EMPTYING EVENT ANALYSIS")
    print("=" * 70)

    big_bins = df.groupby('Description').filter(lambda x: len(x) >= 2000)
    bin_names = big_bins['Description'].unique()

    all_cycles = []
    for name in bin_names:
        grp = big_bins[big_bins['Description'] == name].sort_values('Time').copy()
        fl = grp['Full Level'].clip(0, MAX_FULL_LEVEL).values
        fillrate = fl / MAX_FULL_LEVEL
        times = grp['Time'].values

        # Detect emptying: fillrate drops > 0.3
        drops = np.where(np.diff(fillrate) < -0.3)[0]

        for i in range(len(drops)):
            empty_time = times[drops[i] + 1]
            pre_level = fillrate[drops[i]]
            post_level = fillrate[drops[i] + 1]

            # Find when it previously crossed 80% threshold (going up)
            warn_time = None
            for j in range(drops[i], -1, -1):
                if fillrate[j] < 0.8 and (j == 0 or fillrate[j-1] >= 0.8 or j < drops[i] - 500):
                    break
                if fillrate[j] >= 0.8 and (j == 0 or fillrate[j-1] < 0.8):
                    warn_time = times[j]
                    break

            all_cycles.append({
                'bin_name': name,
                'empty_time': empty_time,
                'pre_level': pre_level,
                'post_level': post_level,
                'drop_magnitude': pre_level - post_level,
                'hour_of_day': pd.Timestamp(empty_time).hour,
                'day_of_week': pd.Timestamp(empty_time).dayofweek,
            })

    cycles_df = pd.DataFrame(all_cycles)
    print(f"\n  Total emptying events detected: {len(cycles_df)}")
    print(f"  Across {cycles_df['bin_name'].nunique()} bins")

    if len(cycles_df) > 0:
        print(f"\n--- Emptying Event Statistics ---")
        print(f"  Mean pre-empty fill rate: {cycles_df['pre_level'].mean():.3f}")
        print(f"  Mean post-empty fill rate: {cycles_df['post_level'].mean():.3f}")
        print(f"  Mean drop magnitude: {cycles_df['drop_magnitude'].mean():.3f}")

        print(f"\n--- When Do Emptying Events Happen? ---")
        print(f"  Hour distribution:")
        hour_counts = cycles_df['hour_of_day'].value_counts().sort_index()
        for h in range(24):
            c = hour_counts.get(h, 0)
            bar = '#' * int(c / max(1, hour_counts.max()) * 30)
            print(f"    {h:02d}:00  {c:>4d}  {bar}")

        print(f"\n  Day distribution:")
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        day_counts = cycles_df['day_of_week'].value_counts().sort_index()
        for d in range(7):
            c = day_counts.get(d, 0)
            print(f"    {day_names[d]}: {c}")

    return cycles_df


def generate_summary_plots(stats_df, df):
    """Generate key visualization plots."""
    print("\n" + "=" * 70)
    print("SECTION 6: GENERATING PLOTS")
    print("=" * 70)

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # 1. Records per bin
    ax = axes[0, 0]
    sorted_stats = stats_df.sort_values('n_records', ascending=True)
    colors = ['#d62728' if n < 500 else '#ff7f0e' if n < 2000 else '#2ca02c'
              for n in sorted_stats['n_records']]
    ax.barh(range(len(sorted_stats)), sorted_stats['n_records'], color=colors, alpha=0.8)
    ax.set_xlabel('Number of Records')
    ax.set_title('Records per Bin (red<500, orange<2000, green>=2000)')
    ax.set_yticks([])

    # 2. Sampling irregularity (CV)
    ax = axes[0, 1]
    cv = stats_df['cv_interval'].dropna()
    ax.hist(cv, bins=30, color='steelblue', alpha=0.8, edgecolor='black')
    ax.axvline(cv.median(), color='red', linestyle='--', label=f'Median={cv.median():.2f}')
    ax.set_xlabel('CV of Sampling Interval (std/mean)')
    ax.set_title('Sampling Irregularity Distribution')
    ax.legend()

    # 3. Fill rate distribution across all bins
    ax = axes[0, 2]
    all_fl = df['Full Level'].clip(0, MAX_FULL_LEVEL) / MAX_FULL_LEVEL
    ax.hist(all_fl.dropna(), bins=50, color='#ff7f0e', alpha=0.8, edgecolor='black')
    ax.set_xlabel('Fill Rate (0-1)')
    ax.set_title('Global Fill Rate Distribution (all bins)')

    # 4. Mean fillrate vs emptying frequency
    ax = axes[1, 0]
    valid = stats_df.dropna(subset=['mean_fillrate', 'n_empty_events'])
    sc = ax.scatter(valid['mean_fillrate'], valid['n_empty_events'],
                    s=valid['n_records'] / 50, alpha=0.6, c=valid['cv_interval'],
                    cmap='coolwarm', edgecolors='black', linewidth=0.5)
    ax.set_xlabel('Mean Fill Rate')
    ax.set_ylabel('Number of Emptying Events')
    ax.set_title('Fill Rate vs Emptying Frequency (size=records, color=CV)')
    plt.colorbar(sc, ax=ax, label='CV interval')

    # 5. Autocorrelation vs naive MAE
    ax = axes[1, 1]
    big_bins = df.groupby('Description').filter(lambda x: len(x) >= 1000)
    ac_data = []
    for name, grp in big_bins.groupby('Description'):
        grp = grp.sort_values('Time')
        fr = (grp['Full Level'].clip(0, MAX_FULL_LEVEL) / MAX_FULL_LEVEL).values
        if len(fr) > 2:
            ac1 = np.corrcoef(fr[:-1], fr[1:])[0, 1]
            nmae = np.mean(np.abs(np.diff(fr)))
            ac_data.append({'name': name, 'ac1': ac1, 'nmae': nmae, 'n': len(grp)})
    ac_df = pd.DataFrame(ac_data)
    ax.scatter(ac_df['ac1'], ac_df['nmae'], s=ac_df['n']/50, alpha=0.6,
               color='#2ca02c', edgecolors='black', linewidth=0.5)
    ax.set_xlabel('Autocorrelation (lag 1)')
    ax.set_ylabel('Naive Persistence MAE')
    ax.set_title('Predictability Map (size=records)')
    ax.invert_xaxis()

    # 6. Area-level comparison
    ax = axes[1, 2]
    area_stats = stats_df.groupby('area').agg({
        'mean_fillrate': 'mean',
        'n_empty_events': 'sum',
        'n_records': 'sum',
        'bin_name': 'count',
    }).rename(columns={'bin_name': 'n_bins'})
    area_stats = area_stats.sort_values('n_records', ascending=True)
    bars = ax.barh(area_stats.index, area_stats['n_bins'], color='steelblue', alpha=0.8)
    ax.set_xlabel('Number of Bins')
    ax.set_title('Bins per Area')
    for bar, (_, row) in zip(bars, area_stats.iterrows()):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{int(row["n_records"]):,} records', va='center', fontsize=9)

    plt.suptitle('Eurobodalla IoT Waste Bin Dataset — Overview', fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig('data_analysis_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: data_analysis_overview.png")


def print_final_recommendations(stats_df, res_df):
    """Based on data analysis, print research recommendations."""
    print("\n" + "=" * 70)
    print("SECTION 7: DATA-DRIVEN RESEARCH RECOMMENDATIONS")
    print("=" * 70)

    cv_mean = stats_df['cv_interval'].dropna().mean()
    n_irregular = (stats_df['cv_interval'] > 2).sum()
    n_sparse = (stats_df['n_records'] < 500).sum()
    mean_ac = res_df['autocorr_lag1'].mean()
    mean_corr_td = res_df['corr_timediff_change'].dropna().mean()
    n_hard = (res_df['autocorr_lag1'] < 0.7).sum()

    print(f"""
KEY FINDINGS:
  1. Single-step prediction is trivial: mean autocorr = {mean_ac:.3f}
     -> prev_fillrate alone is a strong baseline
  2. Sampling irregularity exists but varies: mean CV = {cv_mean:.2f}
     -> {n_irregular} bins have CV > 2 (truly irregular)
  3. Data imbalance is severe: {n_sparse} bins have < 500 records
  4. Correlation between time_diff and |change|: {mean_corr_td:.3f}
     -> Longer gaps DO correlate with bigger changes
  5. {n_hard} bins have autocorr < 0.7 (genuinely hard to predict)

RESEARCH DIRECTIONS TO CONSIDER:
  A. EMPTYING EVENT PREDICTION (Classification)
     - Predict whether a bin will be emptied in the next N hours
     - Practical value: optimize collection routes
     - Avoids the "trivial next-step regression" problem

  B. MULTI-BIN CROSS-LEARNING (Transfer / Few-shot)
     - {n_sparse} bins have too little data to train individually
     - Train on data-rich bins, transfer to data-sparse bins
     - Spatial proximity as prior knowledge

  C. COLLECTION ROUTE OPTIMIZATION
     - Combine predictions from all bins to plan optimal routes
     - Multi-objective: minimize travel distance + avoid overflow
     - Novel application of spatial-temporal prediction

  D. ANOMALY & PATTERN DETECTION
     - Detect unusual fill patterns (vandalism, events, weather)
     - Unsupervised or semi-supervised approach
     - Cross-bin comparison enables anomaly contextualization

  E. MULTI-HORIZON PREDICTION + ROBUSTNESS
     - Predict 6h/12h/24h ahead (non-trivial unlike single-step)
     - Test robustness under artificially increased data sparsity
     - TISE-style encoding more valuable at longer horizons
""")


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print("=" * 70)
    print("DEEP DATA ANALYSIS: Eurobodalla IoT Waste Bin Sensor Dataset")
    print("=" * 70)

    df = load_all_data()
    print(f"Loaded {len(df)} records from {df['Description'].nunique()} bins")

    stats_df = analyze_per_bin(df)
    distances, geo_df = analyze_spatial(stats_df)
    aligned, corr_matrix = analyze_temporal_patterns(df)
    res_df = analyze_prediction_difficulty(df)
    cycles_df = analyze_emptying_prediction(df)
    generate_summary_plots(stats_df, df)
    print_final_recommendations(stats_df, res_df)

    # Save stats for later use
    stats_df.to_csv('all_bins_statistics.csv', index=False)
    print("\nSaved: all_bins_statistics.csv")
    if res_df is not None:
        res_df.to_csv('prediction_difficulty.csv', index=False)
        print("Saved: prediction_difficulty.csv")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)

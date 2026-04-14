import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import plotly.express as px
from datetime import datetime, timedelta

# ================= Configuration =================
MODEL_PATH = 'bin_fill_model.pkl'
MAX_FULL_LEVEL = 950.0
TARGET_AREA = "Central" 
API_ENDPOINT = "https://eurobodalla.opendatasoft.com/api/explore/v2.1/catalog/datasets/bin-sensors-ubidots-historical/records"

# ================= Helper Functions =================

@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        return None

def fetch_live_data(target_limit=2000):
    """Fetch data with pagination and Central area filter."""
    all_records = []
    batch_size = 100
    offset = 0
    
    # Direct API Filtering
    base_params = {
        "order_by": "time desc",
        "where": f'location_area="{TARGET_AREA}"'
    }

    try:
        while len(all_records) < target_limit:
            remaining = target_limit - len(all_records)
            current_limit = min(batch_size, remaining)
            
            params = base_params.copy()
            params.update({
                "limit": current_limit,
                "offset": offset
            })
            
            response = requests.get(API_ENDPOINT, params=params, timeout=10)
            if response.status_code != 200:
                break
            
            data = response.json()
            if 'results' in data and len(data['results']) > 0:
                records = data['results']
                all_records.extend(records)
                offset += len(records)
                if len(records) < current_limit:
                    break
            else:
                break
    except Exception as e:
        st.error(f"Network error: {e}")
        return pd.DataFrame()
        
    return pd.DataFrame(all_records)

def parse_geolocation(df):
    """Robust geolocation parsing."""
    df['lat'] = np.nan
    df['lon'] = np.nan
    
    possible_geo_cols = ['lat_long', 'geo_point_2d', 'geolocation', 'geometry']
    found_col = next((c for c in possible_geo_cols if c in df.columns), None)
    
    if found_col:
        def extract_coords(x):
            if isinstance(x, dict): return x.get('lat'), x.get('lon')
            if isinstance(x, str) and ',' in x:
                try:
                    parts = x.split(',')
                    return float(parts[0]), float(parts[1])
                except: return None, None
            return None, None

        coords = df[found_col].apply(extract_coords)
        df['lat'] = coords.apply(lambda x: x[0] if x else None)
        df['lon'] = coords.apply(lambda x: x[1] if x else None)
    elif 'latitude' in df.columns:
        df['lat'] = pd.to_numeric(df['latitude'], errors='coerce')
        df['lon'] = pd.to_numeric(df['longitude'], errors='coerce')
            
    return df

def process_data_for_sensor(df_sensor):
    """Clean and featurize data."""
    rename_mapping = {
        'time': 'Time',
        'full_level': 'Full Level',
        'battery': 'Battery',
        'change_in_volume': 'Change in Volume',
        'description': 'Description',
        'location_area': 'Location Area'
    }
    
    actual_rename = {k: v for k, v in rename_mapping.items() if k in df_sensor.columns}
    df = df_sensor.rename(columns=actual_rename).copy()
    
    for col in ['Battery', 'Change in Volume', 'Full Level']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            
    df['Time'] = pd.to_datetime(df['Time'], utc=True)
    df = df.sort_values('Time')
    
    df['Full Level'] = df['Full Level'].clip(lower=0, upper=MAX_FULL_LEVEL)
    df['fillrate'] = df['Full Level'] / MAX_FULL_LEVEL
    
    df['time_diff'] = df['Time'].diff().dt.total_seconds().fillna(0)
    df['prev_fillrate'] = df['fillrate'].shift(1)
    
    bat_series = df['Battery'] if 'Battery' in df.columns else pd.Series(0, index=df.index)
    df['prev_battery'] = bat_series.shift(1)
    
    df['Hour'] = df['Time'].dt.hour
    df['DayOfWeek'] = df['Time'].dt.dayofweek
    
    return df.dropna(subset=['prev_fillrate']).copy()

def get_hourly_growth_rates(df):
    """Calculate hourly trends."""
    df['diff'] = df['Full Level'].diff().fillna(0)
    pos_growth = df[df['diff'] > 0]
    if pos_growth.empty: return {}
    rates = pos_growth.groupby(pos_growth['Time'].dt.hour)['diff'].mean().to_dict()
    global_mean = pos_growth['diff'].mean()
    for h in range(24):
        if h not in rates: rates[h] = max(0, global_mean)
    return rates

def predict_future(model, last_record, df_history, steps=12, interval_minutes=10):
    """Recursive forecasting."""
    future_preds = []
    growth_rates = get_hourly_growth_rates(df_history)
    
    curr_time = last_record['Time']
    curr_fillrate = last_record['Full Level'] / MAX_FULL_LEVEL
    curr_battery = last_record['Battery']
    
    for _ in range(steps):
        next_time = curr_time + timedelta(minutes=interval_minutes)
        next_hour = next_time.hour
        avg_growth = growth_rates.get(next_hour, 0)
        assumed_change = avg_growth * 0.3
        
        feat = pd.DataFrame([{
            'prev_fillrate': curr_fillrate,
            'prev_battery': curr_battery,
            'time_diff': interval_minutes * 60,
            'Hour': next_hour,
            'DayOfWeek': next_time.dayofweek,
            'Change in Volume': assumed_change
        }])
        
        pred = model.predict(feat)[0]
        pred = max(pred, curr_fillrate)
        pred = np.clip(pred, 0, 1)
        
        future_preds.append({
            'Time': next_time,
            'Predicted_Level_mm': pred * MAX_FULL_LEVEL
        })
        curr_time = next_time
        curr_fillrate = pred
        
    return pd.DataFrame(future_preds)

# ================= Main UI =================

st.set_page_config(page_title="Central Bin Map", layout="wide")
st.title(f"Real-time forecast of trash cans in the central region")

model = load_model()

with st.sidebar:
    st.header("Settings")
    limit = st.slider("Data Depth", 500, 5000, 2000, 100)
    if st.button("Refresh"): st.cache_data.clear()

if model:
    with st.spinner("Loading Map Data..."):
        df_raw = fetch_live_data(limit)
    
    if not df_raw.empty:
        df_raw = parse_geolocation(df_raw)
        
        # === 1. Prepare Map Data ===
        valid_geo = df_raw.dropna(subset=['lat', 'lon'])
        
        if not valid_geo.empty:
            # Group by bin to get latest status and location
            # We want to show: Name, Battery, Current Level on hover
            map_data = valid_geo.sort_values('time').groupby('description').last().reset_index()
            
            # Rename for cleaner hover text
            map_data['Bin Name'] = map_data['description']
            map_data['Battery (%)'] = map_data['battery']
            map_data['Current Level'] = map_data['full_level']
            
            # --- INTERACTIVE MAP (Plotly Mapbox) ---
            fig_map = px.scatter_mapbox(
                map_data, 
                lat="lat", 
                lon="lon",
                hover_name="Bin Name",
                hover_data=["Battery (%)", "Current Level"],
                color_discrete_sequence=["#ff4b4b"],
                zoom=13,
                height=400
            )
            fig_map.update_layout(mapbox_style="open-street-map")
            fig_map.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
            fig_map.update_traces(marker=dict(size=15)) # Bigger dots
            
            # Capture click event
            st.subheader("Select a Bin from Map")
            # Use Streamlit's selection API (requires recent Streamlit version)
            event = st.plotly_chart(fig_map, on_select="rerun", selection_mode="points", use_container_width=True)
            
            # Default to first bin if nothing selected
            selected_bin_name = map_data.iloc[0]['description']
            
            # Check if user clicked a point
            if len(event['selection']['points']) > 0:
                # Get the index of the selected point
                point_index = event['selection']['points'][0]['point_index']
                # Find the corresponding bin name
                selected_bin_name = map_data.iloc[point_index]['description']
                st.success(f"Selected: **{selected_bin_name}**")
            else:
                st.info(f"Showing default: **{selected_bin_name}** (Click a red dot to switch)")

        else:
            st.warning("No location data available for map.")
            selected_bin_name = None
        
        st.divider()

        # === 2. Prediction Logic (Linked to Map Selection) ===
        if selected_bin_name:
            # Use the 'selected_bin_name' determined by map click
            desc_col = next((c for c in df_raw.columns if c.lower() == 'description'), 'description')
            
            df_sensor = df_raw[df_raw[desc_col] == selected_bin_name].copy()
            df_feat = process_data_for_sensor(df_sensor)
            
            if len(df_feat) > 0:
                # Prepare Inputs
                feats = ['prev_fillrate', 'prev_battery', 'time_diff', 'Hour', 'DayOfWeek', 'Change in Volume']
                X = df_feat.reindex(columns=feats, fill_value=0).fillna(0)
                
                preds = model.predict(X)
                preds = np.clip(preds, 0, 1)
                df_feat['Predicted_Level_mm'] = preds * MAX_FULL_LEVEL
                
                last_rec = df_feat.iloc[-1]
                df_future = predict_future(model, last_rec, df_feat)
                
                # Visualization
                hist_recent = df_feat[df_feat['Time'] > (df_feat['Time'].max() - timedelta(hours=24))]
                
                fig = px.line()
                fig.add_scatter(x=hist_recent['Time'], y=hist_recent['Full Level'], 
                                mode='lines', name='Real History', line=dict(color='#1f77b4'))
                fig.add_scatter(x=hist_recent['Time'], y=hist_recent['Predicted_Level_mm'], 
                                mode='lines', name='AI Backtest', line=dict(color='#aec7e8'))
                fig.add_scatter(x=df_future['Time'], y=df_future['Predicted_Level_mm'], 
                                mode='lines', name='Future (2h)', line=dict(color='#ff7f0e', dash='dash'))
                
                fig.add_hline(y=MAX_FULL_LEVEL, line_dash="dot", annotation_text="Max")
                fig.update_layout(title=f"Analysis: {selected_bin_name}", xaxis_title="Time", yaxis_title="Level (mm)")
                
                curr = df_feat.iloc[-1]['Full Level']
                fut = df_future.iloc[-1]['Predicted_Level_mm']
                delta = (fut - curr) / curr if curr != 0 else 0
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Current Level", f"{curr:.0f} mm")
                col2.metric("2h Forecast", f"{fut:.0f} mm")
                col3.metric("Trend", f"{delta:.1%}", delta_color="inverse" if delta > 0 else "normal")
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Insufficient history for this bin.")
    else:
        st.warning(f"No data returned for {TARGET_AREA}.")
else:
    st.stop()
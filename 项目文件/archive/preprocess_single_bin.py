import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np  



# ==================== 1. Load single bin data ====================
def load_single_bin_data(file_path):
    print(f"read data from: {file_path}")
    data = pd.read_csv(file_path)
    print(f"shape: {data.shape}")
    print("top 5 rows:")
    print(data.head())
    print("\nData info:")
    data.info()
data = load_single_bin_data('new_data/split_by_description/AckWBB1 Pos 2.csv')



import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# 1. Load the dataset
# Note: The delimiter in your file is ';', so we specify it here.
df = pd.read_csv('new_data/split_by_description/AckWBB1 Pos 2.csv', delimiter=';')

# ---------------------------------------------------------
# Step 1: Convert time stamp and extract features
# ---------------------------------------------------------
# Convert 'Time' to datetime objects (handling timezone offsets by converting to UTC)
df['Time'] = pd.to_datetime(df['Time'], utc=True)

# Extract features
df['Hour'] = df['Time'].dt.hour
df['Day'] = df['Time'].dt.day
df['Week'] = df['Time'].dt.isocalendar().week
df['Month'] = df['Time'].dt.month
df['Year'] = df['Time'].dt.year

# ---------------------------------------------------------
# Step 2: Separate Latitude and Longitude
# ---------------------------------------------------------
# The 'Geolocation' column format is "lat, long". We split by comma.
df[['Latitude', 'Longitude']] = df['Geolocation'].str.split(',', expand=True).astype(float)

# ---------------------------------------------------------
# Step 3: Handle Missing Data
# ---------------------------------------------------------
# Strategy:
# A. Drop columns with excessive missing data (> 50%)
threshold = len(df) * 0.5
df_clean = df.dropna(thresh=threshold, axis=1).copy()

# Drop rows with missing target variable 'Full Level'
df_clean = df_clean.dropna(subset=['Full Level'])

# Drop rows where 'Full Level' is negative
df_clean = df_clean[df_clean['Full Level'] >= 0]

# B. Fill missing numerical values with the median
numeric_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns
df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())

# ---------------------------------------------------------
# Step 4: Convert Categorical to Numerical
# ---------------------------------------------------------
# Select object type columns (text) that need encoding
# Typical categorical columns in your dataset:
categorical_features = ['Ubidots Apilabel', 'Description', 'Location Description', 'Location Area', 'delete_flag']

le = LabelEncoder()

for col in categorical_features:
    if col in df_clean.columns:
        # Convert to string to ensure consistent encoding, then encode
        df_clean[col] = le.fit_transform(df_clean[col].astype(str))

# Sort by time
df_clean = df_clean.sort_values(by='Time').reset_index(drop=True)

# Display the first few rows of the processed data
print(df_clean.head())

# Save the result
df_clean.to_csv('new_data/split_by_description/AckWBB1_Pos_2_processed.csv', index=False)


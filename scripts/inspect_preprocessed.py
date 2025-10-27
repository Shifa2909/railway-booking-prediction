import joblib
import json
import pandas as pd
import numpy as np

PREPROCESSOR_PATH = "models/preprocessor.joblib"
FEATURES_PATH = "models/feature_cols.json"

input_dict = {
    'Class of Travel': '3AC',
    'Quota': 'GENERAL',
    'Train Type': 'Superfast',
    'Booking Channel': 'Web',
    'Source Station': 'DELHI',
    'Destination Station': 'MUMBAI',
    'travel_distance': 1400.0,
    'num_passengers': 2,
    'lead_time_days': 30,
    'wl_position_num': None,
    'seat_availability': 50,
    'Number of Stations': 15,
    'Travel Time': 960
}

print('Loading preprocessor and features...')
preprocessor = joblib.load(PREPROCESSOR_PATH)
with open(FEATURES_PATH, 'r') as f:
    feature_cols = json.load(f)

print(f'Feature count: {len(feature_cols)}')
df = pd.DataFrame([input_dict])
for col in feature_cols:
    if col not in df.columns:
        df[col] = np.nan

X_proc = preprocessor.transform(df[feature_cols])
print('Preprocessed shape:', X_proc.shape)

# If sparse, convert to array
try:
    arr = X_proc.toarray()
except Exception:
    arr = np.array(X_proc)

print('First row (truncated to 200 chars):')
print(arr[0][:200])
print('\nNaN count per column (first 50 columns):')
nan_counts = np.isnan(arr).sum(axis=0)
for i, col in enumerate(feature_cols[:50]):
    print(f"{col}: {nan_counts[i]}")

print('\nOverall NaN count:', np.isnan(arr).sum())

# Print min/max
print('Min, Max, Mean of preprocessed features:')
print(np.nanmin(arr), np.nanmax(arr), np.nanmean(arr))

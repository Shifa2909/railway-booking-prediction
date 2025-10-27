import joblib
import json
import pandas as pd
import numpy as np
import tensorflow as tf

MODEL_DIR = "models/railway_multihead"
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

preprocessor = joblib.load(PREPROCESSOR_PATH)
with open(FEATURES_PATH, 'r') as f:
    feature_cols = json.load(f)

df = pd.DataFrame([input_dict])
for col in feature_cols:
    if col not in df.columns:
        df[col] = np.nan

X_proc = preprocessor.transform(df[feature_cols])
try:
    arr = X_proc.toarray()
except Exception:
    arr = np.array(X_proc)

model_layer = tf.keras.layers.TFSMLayer(MODEL_DIR, call_endpoint='serve')
print('Calling model_layer...')
preds = model_layer(tf.convert_to_tensor(arr.astype('float32')))

print('Number of outputs from model_layer:', len(preds))
for i, p in enumerate(preds):
    try:
        arr_p = p.numpy()
    except Exception as e:
        arr_p = None
    print(f'Output {i}: type={type(p)}, shape={p.shape if hasattr(p,"shape") else None}, numpy_sample={arr_p.ravel()[:10] if arr_p is not None else None}')

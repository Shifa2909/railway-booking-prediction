import joblib
import json
import pandas as pd
import numpy as np
import tensorflow as tf

MODEL_DIR = "models/railway_multihead"
PREPROCESSOR_PATH = "models/preprocessor.joblib"
FEATURES_PATH = "models/feature_cols.json"

valid_data = {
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

try:
    print("Loading preprocessor...")
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    print("Loading feature columns...")
    with open(FEATURES_PATH, 'r') as f:
        feature_cols = json.load(f)
    print(f"Loaded {len(feature_cols)} feature columns")

    print("Loading TF model via TFSMLayer...")
    model_layer = tf.keras.layers.TFSMLayer(MODEL_DIR, call_endpoint='serve')
    print("Preparing input DataFrame")
    df = pd.DataFrame([valid_data])
    for col in feature_cols:
        if col not in df.columns:
            df[col] = np.nan
    X_proc = preprocessor.transform(df[feature_cols])
    print("Running model inference... (this may take a moment)")
    preds = model_layer(tf.convert_to_tensor(X_proc.astype('float32')))
    conf_p = float(preds[0].numpy().ravel()[0])
    canc_p = float(preds[1].numpy().ravel()[0])
    fare_p = float(preds[2].numpy().ravel()[0])
    # Print with explicit formatting to show very small probabilities
    print('conf_p repr:', repr(conf_p))
    print('conf_p (scientific):', f"{conf_p:.12e}")
    print('canc_p repr:', repr(canc_p))
    print('canc_p (scientific):', f"{canc_p:.12e}")
    print('Result dict:')
    print({
        'confirmation_probability': float(conf_p),
        'cancellation_probability': float(canc_p),
        'predicted_future_fare': round(fare_p, 2)
    })

except Exception as e:
    print(f"Local prediction failed: {e}")
    raise

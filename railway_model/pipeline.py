import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_squared_error

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import json
import os

# ---------------- Helper Functions ----------------
def _parse_date(s):
    try:
        return pd.to_datetime(s)
    except Exception:
        return pd.NaT

def load_raw(path):
    """Load CSV into DataFrame with basic preprocessing"""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # parse dates
    if 'Booking Date' in df.columns:
        df['booking_date'] = pd.to_datetime(df['Booking Date'], errors='coerce')
    if 'Date of Journey' in df.columns:
        df['journey_date'] = pd.to_datetime(df['Date of Journey'], errors='coerce')

    # numeric extraction from waitlist
    if 'Waitlist Position' in df.columns:
        df['wl_position_num'] = df['Waitlist Position'].apply(lambda x: int(re.search(r'(\d+)', str(x)).group(1)) if pd.notna(x) and re.search(r'(\d+)', str(x)) else np.nan)

    # numeric fields
    for col in ['Number of Passengers','Travel Distance','Seat Availability','Number of Stations','Travel Time']:
        if col in df.columns:
            df[col.lower().replace(' ', '_')] = pd.to_numeric(df[col], errors='coerce')

    # lead time
    if 'booking_date' in df.columns and 'journey_date' in df.columns:
        df['lead_time_days'] = (df['journey_date'] - df['booking_date']).dt.days

    # simple holiday flag
    if 'Holiday or Peak Season' in df.columns:
        df['season_flag'] = df['Holiday or Peak Season'].fillna('No').map(lambda x: 1 if str(x).strip().lower()=='yes' else 0)

    return df

def synthesize_targets(df, random_state=42):
    """Generate synthetic cancellation & fare targets with realistic bounds"""
    rng = np.random.RandomState(random_state)

    # cancellation probability
    lead = df['lead_time_days'].fillna(df['lead_time_days'].median()) if 'lead_time_days' in df.columns else pd.Series([15]*len(df))
    pax = df['number_of_passengers'].fillna(1) if 'number_of_passengers' in df.columns else pd.Series([1]*len(df))
    is_tatkal = df['Quota'].fillna('').astype(str).str.lower().str.contains('tatkal') if 'Quota' in df.columns else pd.Series([False]*len(df))
    season = df['season_flag'] if 'season_flag' in df.columns else 0
    score = -0.01*lead + 0.05*(pax>3).astype(float) - 0.3*is_tatkal.astype(float) - 0.2*season
    prob_cancel = 1/(1+np.exp(-score))
    df['label_cancel'] = rng.binomial(1, prob_cancel.clip(0.05,0.95))

    # future fare
    rate_map = {'Sleeper':0.5,'3AC':1.5,'2AC':2.5,'1AC':4.0,'SL':0.5,'1A':4.0}
    def class_rate(c):
        if pd.isna(c): return 1.0
        return rate_map.get(str(c).strip(),1.0)
    dist = df['travel_distance'].fillna(df['travel_distance'].median()) if 'travel_distance' in df.columns else pd.Series([500]*len(df))
    cls = df['Class of Travel'] if 'Class of Travel' in df.columns else pd.Series(['SL']*len(df))
    base_rate = np.array([class_rate(x) for x in cls])
    base_fare = dist * base_rate
    seat = df['seat_availability'].fillna(50) if 'seat_availability' in df.columns else pd.Series([50]*len(df))
    surge = ((500-seat)/500.0).clip(0,1) + 0.25*season + 0.35*is_tatkal.astype(float)
    future_fare = (base_fare * (1+0.5*surge)).round(0).clip(50,10000)
    df['label_future_fare'] = future_fare

    # confirmation target
    if 'label_confirm' not in df.columns:
        df['label_confirm'] = 1 - df['label_cancel']

    return df

# ---------------- Preprocessing ----------------
class DFSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns): self.columns=columns
    def fit(self,X,y=None): return self
    def transform(self,X): return X[self.columns]

def build_preprocessor(df_sample=None):
    numeric_features = ['travel_distance','number_of_passengers','lead_time_days','wl_position_num','seat_availability','number_of_stations','travel_time']
    cat_features = ['Class of Travel','Quota','Train Type','Booking Channel','Source Station','Destination Station']

    # create pipelines
    numeric_transform = Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
    cat_transform = Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value='missing')),('ohe',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])

    preprocessor = ColumnTransformer([('num',numeric_transform,numeric_features),('cat',cat_transform,cat_features)],remainder='drop')
    return preprocessor, numeric_features, cat_features

# ---------------- Model ----------------
def build_keras_multihead(input_dim):
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(128,activation='relu')(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64,activation='relu')(x)

    conf = layers.Dense(32,activation='relu')(x)
    conf_out = layers.Dense(1,activation='sigmoid',name='conf')(conf)

    canc = layers.Dense(32,activation='relu')(x)
    canc_out = layers.Dense(1,activation='sigmoid',name='canc')(canc)

    fare = layers.Dense(32,activation='relu')(x)
    fare_out = layers.Dense(1,activation='linear',name='fare')(fare)

    model = keras.Model(inputs=inputs, outputs=[conf_out,canc_out,fare_out])
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss={'conf':'binary_crossentropy','canc':'binary_crossentropy','fare':'mse'},
        metrics={'conf':[keras.metrics.AUC(name='auc')],'canc':[keras.metrics.AUC(name='auc')],'fare':[keras.metrics.RootMeanSquaredError(name='rmse')]}
    )
    return model

# ---------------- Training ----------------
def train_and_evaluate(df, epochs=25):
    df = synthesize_targets(df)
    preproc, num_feats, cat_feats = build_preprocessor(df)
    feature_cols = num_feats + cat_feats

    X = df[feature_cols].copy()
    y_conf = df['label_confirm'].values
    y_canc = df['label_cancel'].values
    y_fare = df['label_future_fare'].values

    X_train, X_test, y_train_conf, y_test_conf, y_train_canc, y_test_canc, y_train_fare, y_test_fare = train_test_split(
        X, y_conf, y_canc, y_fare, test_size=0.2, random_state=42
    )

    preproc.fit(X_train)
    X_train_proc = preproc.transform(X_train)
    X_test_proc = preproc.transform(X_test)

    model = build_keras_multihead(X_train_proc.shape[1])
    model.fit(X_train_proc, {'conf':y_train_conf,'canc':y_train_canc,'fare':y_train_fare},
              validation_split=0.1, epochs=epochs, batch_size=64, verbose=2)

    # evaluation
    preds = model.predict(X_test_proc)
    pred_conf, pred_canc, pred_fare = preds[0].ravel(), preds[1].ravel(), preds[2].ravel()
    print('\nEvaluation metrics:')
    print(f'Confirmation AUC: {roc_auc_score(y_test_conf,pred_conf):.4f}')
    print(f'Cancellation AUC: {roc_auc_score(y_test_canc,pred_canc):.4f}')
    print(f'Fare RMSE: {np.sqrt(mean_squared_error(y_test_fare,pred_fare)):.2f}')

    return model, preproc, feature_cols

# ---------------- Prediction ----------------
def predict_sample(model, preproc, feature_cols, sample: dict):
    df_in = pd.DataFrame([sample])
    for c in feature_cols:
        if c not in df_in.columns:
            df_in[c] = np.nan
    X_proc = preproc.transform(df_in[feature_cols])
    preds = model.predict(X_proc)
    return {
        'confirmation_probability': round(float(preds[0].ravel()[0]),4),
        'cancellation_probability': round(float(preds[1].ravel()[0]),4),
        'predicted_future_fare': round(float(preds[2].ravel()[0]),2)
    }

# ---------------- Main ----------------
if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv',default='../Railway Ticket Confirmation.csv',help='CSV file path')
    parser.add_argument('--save-dir',default='models',help='Directory to save artifacts')
    args = parser.parse_args()

    df_raw = load_raw(args.csv)
    print('Rows loaded:', len(df_raw))
    model, preproc, feat_cols = train_and_evaluate(df_raw, epochs=25)

    # save artifacts
    os.makedirs(args.save_dir,exist_ok=True)
    # Save model weights instead of full model due to Python 3.13 compatibility issues
    model_path = os.path.join(args.save_dir,'railway_multihead.weights.h5')
    model.save_weights(model_path)
    
    # Save model architecture
    import json as json_lib
    model_json = model.to_json()
    with open(os.path.join(args.save_dir,'model_architecture.json'), 'w') as f:
        f.write(model_json)
    
    # Save preprocessor and features
    joblib.dump(preproc, os.path.join(args.save_dir,'preprocessor.joblib'))
    with open(os.path.join(args.save_dir,'feature_cols.json'),'w',encoding='utf-8') as f:
        json.dump(feat_cols,f)
    
    print(f"\nModel saved to {args.save_dir}/")

    # predict first row as sample
    sample_input = {k: df_raw.iloc[0].get(k,None) for k in feat_cols}
    pred = predict_sample(model, preproc, feat_cols, sample_input)
    print('\nSample prediction:')
    print(pred)

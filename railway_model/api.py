from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import pandas as pd
import numpy as np
from typing import Optional
import tensorflow as tf
import joblib
import json
import logging

# ---------------------------
# Logging configuration
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('railway_api.log')
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------
# FastAPI app
# ---------------------------
app = FastAPI(
    title="Railway Booking Predictor API",
    description="Predict booking confirmation, cancellation probability, and future fare"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Paths to model artifacts
# ---------------------------
MODEL_DIR = "models/railway_multihead"
PREPROCESSOR_PATH = "models/preprocessor.joblib"
FEATURES_PATH = "models/feature_cols.json"

# Global variables for loaded artifacts
model = None
preprocessor = None
feature_cols = None

# ---------------------------
# Input validation schema
# ---------------------------
class PredictionInput(BaseModel):
    class_of_travel: str = Field(..., description="Class of travel (e.g., '1AC', '2AC')")
    quota: str = Field(..., description="Quota type (e.g., 'General', 'Tatkal')")
    train_type: str = Field(..., description="Type of train (e.g., 'Superfast', 'Express')")
    booking_channel: str = Field(default="Web")
    source_station: str
    destination_station: str
    travel_distance: float = Field(..., gt=0, le=5000)
    num_passengers: int = Field(..., gt=0, le=6)
    lead_time_days: int = Field(..., ge=0, le=120)
    wl_position_num: Optional[int] = None
    seat_availability: Optional[int] = None
    number_of_stations: int = Field(..., gt=0, le=100)
    travel_time: int = Field(..., gt=0, le=5000)

    @validator('source_station', 'destination_station')
    def validate_stations(cls, v):
        if len(v.strip()) < 2:
            raise ValueError("Station name must be at least 2 characters")
        return v.upper()

    @validator('destination_station')
    def validate_different_stations(cls, v, values):
        if 'source_station' in values and v.upper() == values['source_station'].upper():
            raise ValueError("Source and destination stations must be different")
        return v.upper()

    @validator('class_of_travel')
    def validate_class(cls, v):
        valid_classes = {'1AC', '2AC', '3AC', 'SL', 'CC', 'EC'}
        if v.upper() not in valid_classes:
            raise ValueError(f"Class must be one of: {', '.join(valid_classes)}")
        return v.upper()

    @validator('quota')
    def validate_quota(cls, v):
        valid_quotas = {'GENERAL', 'TATKAL', 'PREMIUM_TATKAL', 'LADIES', 'SENIOR_CITIZEN'}
        if v.upper() not in valid_quotas:
            raise ValueError(f"Quota must be one of: {', '.join(valid_quotas)}")
        return v.upper()

# ---------------------------
# Utility function: fallback fare
# ---------------------------
def compute_base_fare(input_dict):
    # Simple heuristic: fare = distance * 0.5 * class multiplier
    class_mult = {'1AC': 3, '2AC': 2.5, '3AC': 2, 'SL': 1, 'CC': 1.5, 'EC': 2}
    distance = input_dict.get('travel_distance', 100)
    cls = input_dict.get('class_of_travel', 'SL')
    fare = distance * 0.5 * class_mult.get(cls, 1)
    return fare

# ---------------------------
# Startup: load artifacts
# ---------------------------
@app.on_event("startup")
async def load_artifacts():
    global model, preprocessor, feature_cols
    logger.info("Loading model artifacts...")

    try:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        with open(FEATURES_PATH, 'r') as f:
            feature_cols = json.load(f)
        logger.info(f"Loaded {len(feature_cols)} feature columns")

        model = tf.keras.models.load_model(MODEL_DIR)
        logger.info("TensorFlow model loaded successfully")

        # Warm-up
        dummy_df = pd.DataFrame([{col: 0 if np.issubdtype(type(0), np.number) else 'NA' for col in feature_cols}])
        X_dummy = preprocessor.transform(dummy_df)
        _ = model.predict(X_dummy)
        logger.info("Model warm-up completed")

    except Exception as e:
        logger.error(f"Error loading artifacts: {e}")
        raise RuntimeError(f"Failed to load artifacts: {e}")

# ---------------------------
# Root endpoint
# ---------------------------
@app.get("/")
async def root():
    return {"status": "ok", "message": "Railway booking prediction API is running"}

# ---------------------------
# Prediction endpoint
# ---------------------------
@app.post("/predict")
async def predict(booking: PredictionInput):
    if model is None or preprocessor is None or feature_cols is None:
        logger.error("Artifacts not loaded")
        raise HTTPException(status_code=500, detail="Model artifacts not loaded")

    try:
        input_dict = {
            'Class of Travel': booking.class_of_travel,
            'Quota': booking.quota,
            'Train Type': booking.train_type,
            'Booking Channel': booking.booking_channel,
            'Source Station': booking.source_station,
            'Destination Station': booking.destination_station,
            'travel_distance': booking.travel_distance,
            'num_passengers': booking.num_passengers,
            'lead_time_days': booking.lead_time_days,
            'wl_position_num': booking.wl_position_num,
            'seat_availability': booking.seat_availability,
            'Number of Stations': booking.number_of_stations,
            'Travel Time': booking.travel_time
        }

        df = pd.DataFrame([input_dict])

        # Ensure all features exist
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0 if np.issubdtype(type(0), np.number) else 'NA'

        X_proc = preprocessor.transform(df[feature_cols])

        preds = model.predict(X_proc)
        # Assuming model output: [confirmation_prob, cancellation_prob, fare]
        conf_p, canc_p, fare_p = float(preds[0][0]), float(preds[0][1]), float(preds[0][2])

        # Validate predictions
        conf_p = np.clip(conf_p, 0, 1)
        canc_p = np.clip(canc_p, 0, 1)
        if not np.isfinite(fare_p) or fare_p < 50 or fare_p > 10000:
            fare_p = compute_base_fare(input_dict)
        fare_p = round(fare_p, 2)

        return {
            'confirmation_probability': conf_p,
            'cancellation_probability': canc_p,
            'predicted_future_fare': fare_p
        }

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

# ---------------------------
# Run server
# ---------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)

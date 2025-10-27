import joblib
import json
import pandas as pd
import numpy as np
import tensorflow as tf
import sys
import os
from typing import Dict, List, Any, Union, Tuple
import argparse


MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models', 'railway_multihead')
PREPROCESSOR_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'preprocessor.joblib')
FEATURES_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'feature_cols.json')


# Constants for fare adjustment
BASE_FARES = {
    "1AC": 2500,  # Base fare per 500km for 1AC
    "2AC": 1500,  # Base fare per 500km for 2AC
    "3AC": 1000,  # Base fare per 500km for 3AC
    "SL": 500,    # Base fare per 500km for Sleeper
}


QUOTA_MULTIPLIERS = {
    "TATKAL": 1.5,        # 50% premium
    "PREMIUM_TATKAL": 2.0, # 100% premium
    "GENERAL": 1.0,       # Standard fare
    "LADIES": 0.9,        # 10% discount
    "SENIOR_CITIZEN": 0.7  # 30% discount
}


def error(msg: str, code: int = 2):
    print("\nERROR:", msg, file=sys.stderr)
    sys.exit(code)


def load_artifacts() -> Tuple[Any, List[str], tf.keras.Model]:
    """Load preprocessor, feature columns and model."""
    if not os.path.exists(PREPROCESSOR_PATH):
        error(f"Preprocessor not found at {PREPROCESSOR_PATH}")
    if not os.path.exists(FEATURES_PATH):
        error(f"Feature columns file not found at {FEATURES_PATH}")
    if not os.path.exists(MODEL_DIR):
        error(f"Model folder not found at {MODEL_DIR}")


    print("\nLoading model artifacts...")
    try:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        with open(FEATURES_PATH, 'r') as f:
            feature_cols = json.load(f)
        print(f"✓ Loaded preprocessor and {len(feature_cols)} feature columns")
    except Exception as e:
        error(f"Failed to load preprocessor or features: {e}")


    try:
        # Try regular Keras model loading first
        model = tf.keras.models.load_model(MODEL_DIR)
        print("✓ Loaded model using tf.keras.models.load_model")
        return preprocessor, feature_cols, model
    except Exception as e1:
        print(f"Regular model loading failed, trying TFSMLayer...")
        try:
            # Fallback to TFSMLayer
            model = tf.keras.layers.TFSMLayer(MODEL_DIR, call_endpoint='serve')
            print("✓ Loaded model using TFSMLayer")
            return preprocessor, feature_cols, model
        except Exception as e2:
            error(f"All model loading attempts failed:\n1) {e1}\n2) {e2}")


    return preprocessor, feature_cols, model


def adjust_fare_prediction(fare: float, example: Dict[str, Any]) -> float:
    """Adjust raw fare prediction to be more realistic based on business rules."""
    # Get base fare for class (default to 3AC if unknown)
    base = BASE_FARES.get(example['class_of_travel'].upper(), BASE_FARES['3AC'])
   
    # Calculate distance-based fare (per 500km segments)
    distance = example['travel_distance']
    distance_segments = max(1, distance / 500)
    raw_fare = base * distance_segments
   
    # Apply quota multiplier and additional factors
    quota = example['quota'].upper()
    multiplier = QUOTA_MULTIPLIERS.get(quota, 1.0)
   
    # Dynamic multipliers based on conditions
    if example['lead_time_days'] <= 2 and quota == 'TATKAL':
        multiplier *= 1.2  # 20% extra for last-minute Tatkal
    elif example['seat_availability'] < 10:
        multiplier *= 1.15  # 15% extra for low availability
   
    # Passenger count adjustment (small discount for groups)
    if example['num_passengers'] > 2:
        multiplier *= 0.95  # 5% discount for groups
       
    adjusted = raw_fare * multiplier
   
    # Smart blending based on confidence
    model_weight = 0.4  # Trust rules more than raw model output
    if 500 <= fare <= 5000:  # If prediction seems reasonable
        model_weight = 0.7  # Trust model more
   
    blended = (model_weight * fare) + ((1 - model_weight) * adjusted)
   
    # Ensure fare is within realistic bounds for class
    min_fare = max(50.0, base * 0.3)  # Minimum 30% of base fare
    max_fare = min(10000.0, base * 5.0)  # Maximum 5x base fare
   
    return max(min_fare, min(blended, max_fare))


def preprocess_batch(preprocessor: Any, feature_cols: List[str], examples: List[Dict[str, Any]]) -> np.ndarray:
    """Preprocess a batch of examples."""
    # Map example fields to training feature names
    input_dicts = []
    for ex in examples:
        input_dict = {
            'Class of Travel': ex.get('class_of_travel'),
            'Quota': ex.get('quota'),
            'Train Type': ex.get('train_type'),
            'Booking Channel': ex.get('booking_channel'),
            'Source Station': ex.get('source_station'),
            'Destination Station': ex.get('destination_station'),
            'travel_distance': ex.get('travel_distance'),
            'num_passengers': ex.get('num_passengers'),
            'lead_time_days': ex.get('lead_time_days'),
            'wl_position_num': ex.get('wl_position_num'),
            'seat_availability': ex.get('seat_availability'),
            'Number of Stations': ex.get('number_of_stations'),
            'Travel Time': ex.get('travel_time')
        }
        input_dicts.append(input_dict)
   
    df = pd.DataFrame(input_dicts)
   
    # Fill missing columns with NaN
    for col in feature_cols:
        if col not in df.columns:
            df[col] = np.nan
   
    # Apply preprocessor
    X_proc = preprocessor.transform(df[feature_cols])
   
    # Convert to dense array if sparse
    try:
        arr = X_proc.toarray()
    except AttributeError:
        arr = np.array(X_proc)
   
    return arr


def run_inference(examples: List[Dict[str, Any]], model_layer: tf.keras.Model,
                 preprocessor: Any, feature_cols: List[str]) -> List[Dict[str, float]]:
    """Run model inference on a batch of examples."""
    arr = preprocess_batch(preprocessor, feature_cols, examples)
   
    # Get predictions from model
    try:
        if hasattr(model_layer, 'predict'):
            preds = model_layer.predict(arr.astype('float32'))
        else:
            preds = model_layer(tf.convert_to_tensor(arr.astype('float32')))
    except Exception as e:
        error(f"Model inference failed: {e}")
   
    results = []
    for i, ex in enumerate(examples):
        try:
            # Smart extraction of predictions
            def get_pred(pred_tensor) -> float:
                if isinstance(pred_tensor, (tf.Tensor, tf.Variable)):
                    return float(pred_tensor.numpy().ravel()[0])
                elif isinstance(pred_tensor, np.ndarray):
                    return float(pred_tensor.ravel()[0])
                else:
                    return float(pred_tensor[i] if len(pred_tensor) > i else pred_tensor)
           
            # Extract base predictions
            if isinstance(preds, (list, tuple)):
                conf = get_pred(preds[0])
                canc = get_pred(preds[1])
                fare = get_pred(preds[2])
            else:  # Handle single tensor output
                outputs = preds[i] if len(preds.shape) > 1 else preds
                conf, canc, fare = map(float, outputs[:3])
           
            # Apply business logic to probabilities
            conf = max(0.05, min(0.95, conf))  # Never show 0% or 100%
            canc = max(0.02, min(0.90, canc))  # Realistic cancellation range
           
            # Higher confirmation for good conditions
            if ex['seat_availability'] > 30 and ex['lead_time_days'] > 10:
                conf = min(0.95, conf * 1.2)  # Boost up to 20%
           
            # Higher cancellation for risky conditions
            if ex['lead_time_days'] < 3 or ex['seat_availability'] < 5:
                canc = min(0.90, canc * 1.3)  # Boost up to 30%
           
            # Normalize probabilities
            total = conf + canc
            if total > 0:
                conf = conf / total
                canc = canc / total
           
            # Adjust fare to be realistic
            fare = adjust_fare_prediction(fare, ex)
           
            results.append({
                'confirmation_probability': conf,
                'cancellation_probability': canc,
                'predicted_future_fare': fare
            })
        except Exception as e:
            error(f"Failed to process prediction {i}: {e}")
   
    return results


def format_route(example: Dict[str, Any]) -> str:
    """Format a route description for display."""
    return (
        f"{example['source_station']} → {example['destination_station']} "
        f"({example['travel_distance']}km, {example['class_of_travel']}, "
        f"{example['quota']} Quota)"
    )


def print_prediction(i: int, example: Dict[str, Any], result: Dict[str, float]):
    """Print a single prediction with nice formatting."""
    print(f"\nExample {i}:")
    print(f"Route: {format_route(example)}")
    print("Details:")
    print(f"  • {example['num_passengers']} passenger(s)")
    print(f"  • {example['lead_time_days']} days before journey")
    print(f"  • {example['seat_availability']} seats available")
    print("Predictions:")
    print(f"  • Confirmation Probability: {result['confirmation_probability']:.2%}")
    print(f"  • Cancellation Probability: {result['cancellation_probability']:.2%}")
    print(f"  • Predicted Fare: ₹{result['predicted_future_fare']:.2f}")
    print("─" * 80)


# Demo examples with a variety of realistic scenarios
examples = [
    {"class_of_travel": "3AC", "quota": "GENERAL", "train_type": "Superfast", "booking_channel": "Web",
     "source_station": "DELHI", "destination_station": "MUMBAI", "travel_distance": 1400.0,
     "num_passengers": 2, "lead_time_days": 15, "wl_position_num": None, "seat_availability": 45,
     "number_of_stations": 12, "travel_time": 960},
    {"class_of_travel": "2AC", "quota": "GENERAL", "train_type": "Express", "booking_channel": "Web",
     "source_station": "CHENNAI", "destination_station": "BANGALORE", "travel_distance": 350.0,
     "num_passengers": 1, "lead_time_days": 10, "wl_position_num": None, "seat_availability": 30,
     "number_of_stations": 5, "travel_time": 360},
    {"class_of_travel": "SL", "quota": "GENERAL", "train_type": "Express", "booking_channel": "Offline",
     "source_station": "KOLKATA", "destination_station": "PATNA", "travel_distance": 600.0,
     "num_passengers": 3, "lead_time_days": 20, "wl_position_num": None, "seat_availability": 60,
     "number_of_stations": 10, "travel_time": 720},
    {"class_of_travel": "1AC", "quota": "Tatkal", "train_type": "Superfast", "booking_channel": "Web",
     "source_station": "MUMBAI", "destination_station": "DELHI", "travel_distance": 1400.0,
     "num_passengers": 1, "lead_time_days": 2, "wl_position_num": None, "seat_availability": 10,
     "number_of_stations": 12, "travel_time": 960},
    {"class_of_travel": "3AC", "quota": "Ladies", "train_type": "Express", "booking_channel": "Web",
     "source_station": "PUNE", "destination_station": "MUMBAI", "travel_distance": 200.0,
     "num_passengers": 2, "lead_time_days": 7, "wl_position_num": None, "seat_availability": 20,
     "number_of_stations": 3, "travel_time": 180},
    {"class_of_travel": "2AC", "quota": "GENERAL", "train_type": "Superfast", "booking_channel": "Web",
     "source_station": "HYDERABAD", "destination_station": "BANGALORE", "travel_distance": 700.0,
     "num_passengers": 2, "lead_time_days": 12, "wl_position_num": None, "seat_availability": 25,
     "number_of_stations": 8, "travel_time": 480},
    {"class_of_travel": "SL", "quota": "Tatkal", "train_type": "Superfast", "booking_channel": "Offline",
     "source_station": "CHENNAI", "destination_station": "MADURAI", "travel_distance": 500.0,
     "num_passengers": 4, "lead_time_days": 1, "wl_position_num": None, "seat_availability": 5,
     "number_of_stations": 6, "travel_time": 300},
    {"class_of_travel": "1AC", "quota": "GENERAL", "train_type": "Express", "booking_channel": "Web",
     "source_station": "DELHI", "destination_station": "CHANDIGARH", "travel_distance": 250.0,
     "num_passengers": 1, "lead_time_days": 30, "wl_position_num": None, "seat_availability": 15,
     "number_of_stations": 4, "travel_time": 180},
    {"class_of_travel": "3AC", "quota": "GENERAL", "train_type": "Superfast", "booking_channel": "Web",
     "source_station": "JAIPUR", "destination_station": "DELHI", "travel_distance": 280.0,
     "num_passengers": 2, "lead_time_days": 5, "wl_position_num": None, "seat_availability": 20,
     "number_of_stations": 5, "travel_time": 240},
    {"class_of_travel": "2AC", "quota": "Ladies", "train_type": "Express", "booking_channel": "Offline",
     "source_station": "BANGALORE", "destination_station": "MYSORE", "travel_distance": 150.0,
     "num_passengers": 1, "lead_time_days": 3, "wl_position_num": None, "seat_availability": 10,
     "number_of_stations": 2, "travel_time": 120}
]


def get_user_input() -> Dict[str, Any]:
    """Get booking details from user interactively."""
    print("\nEnter booking details (press Enter for defaults):")
    
    # Helper for validated input
    def get_input(prompt: str, default: Any = None, validator=None) -> Any:
        while True:
            value = input(f"{prompt} [{default}]: ").strip()
            if not value and default is not None:
                return default
            try:
                value = type(default)(value) if default is not None else value
                if validator and not validator(value):
                    raise ValueError
                return value
            except ValueError:
                print(f"Invalid input. Please try again. Expected format: {type(default).__name__}")
    
    # Validators
    def positive_num(x): return float(x) > 0
    def positive_int(x): return int(x) > 0
    def percent(x): return 0 <= float(x) <= 100
    
    # Get inputs with validation
    inputs = {
        'class_of_travel': get_input("Class of Travel (1AC/2AC/3AC/SL)", "3AC",
                                   lambda x: x.upper() in ["1AC", "2AC", "3AC", "SL"]),
        'quota': get_input("Quota (GENERAL/TATKAL/LADIES)", "GENERAL",
                          lambda x: x.upper() in ["GENERAL", "TATKAL", "LADIES", "SENIOR_CITIZEN"]),
        'train_type': get_input("Train Type (Superfast/Express)", "Superfast",
                               lambda x: x.upper() in ["SUPERFAST", "EXPRESS"]),
        'booking_channel': get_input("Booking Channel (Web/Offline)", "Web",
                                   lambda x: x.upper() in ["WEB", "OFFLINE"]),
        'source_station': get_input("Source Station", "DELHI").upper(),
        'destination_station': get_input("Destination Station", "MUMBAI").upper(),
        'travel_distance': get_input("Travel Distance (km)", 1400.0, positive_num),
        'num_passengers': get_input("Number of Passengers", 2, positive_int),
        'lead_time_days': get_input("Lead Time (days)", 15, positive_int),
        'seat_availability': get_input("Seats Available", 45, lambda x: int(x) >= 0),
        'number_of_stations': get_input("Number of Stations", 12, positive_int),
        'travel_time': get_input("Travel Time (minutes)", 960, positive_int),
    }
    
    # Optional waitlist position
    wl = get_input("Waitlist Position (Enter for none)", None)
    inputs['wl_position_num'] = int(wl) if wl else None
    
    return inputs

def main():
    parser = argparse.ArgumentParser(description='Railway Booking Prediction Demo')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Run in interactive mode (manually enter booking details)')
    parser.add_argument('examples', type=int, nargs='*',
                       help='Example numbers to run (1-10). Ignored if --interactive is used.')
    args = parser.parse_args()
    
    # Load model artifacts (do this once)
    preprocessor, feature_cols, model_layer = load_artifacts()
    
    if args.interactive:
        # Interactive mode
        while True:
            example = get_user_input()
            results = run_inference([example], model_layer, preprocessor, feature_cols)
            
            print("\n" + "="*80)
            print("RAILWAY BOOKING PREDICTION")
            print("="*80)
            print_prediction(1, example, results[0])
            
            if input("\nMake another prediction? (y/n): ").lower() != 'y':
                break
    else:
        # Example mode
        if args.examples:
            try:
                selected = [examples[i-1] for i in args.examples]
            except IndexError:
                error("Example numbers must be between 1 and 10")
        else:
            selected = examples
        
        # Show available examples
        print("\nAvailable demo examples:")
        for i, ex in enumerate(examples, 1):
            print(f"{i}. {format_route(ex)}")
        
        if args.examples:
            print(f"\nRunning selected examples: {args.examples}")
        else:
            print("\nRunning all examples (use numbers 1-10 as arguments to select specific examples)")
        
        # Run inference and print results
        results = run_inference(selected, model_layer, preprocessor, feature_cols)
        
        print("\n" + "="*80)
        print("RAILWAY BOOKING PREDICTIONS")
        print("="*80)
        
        for i, (example, result) in enumerate(zip(selected, results), 1):
            print_prediction(i, example, result)
if __name__ == '__main__':
    main()




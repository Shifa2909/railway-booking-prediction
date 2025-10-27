import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import json
import os
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Railway Booking Predictor",
    page_icon="🚂",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
    }
    .prediction-card {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Paths to model artifacts
MODEL_WEIGHTS_PATH = "models/railway_multihead.weights.h5"
MODEL_ARCH_PATH = "models/model_architecture.json"
PREPROCESSOR_PATH = "models/preprocessor.joblib"
FEATURES_PATH = "models/feature_cols.json"

@st.cache_resource
def load_model_artifacts():
    """Load model, preprocessor, and feature columns"""
    try:
        # Load model architecture and weights
        with open(MODEL_ARCH_PATH, 'r') as f:
            model_json = f.read()
        model = tf.keras.models.model_from_json(model_json)
        model.load_weights(MODEL_WEIGHTS_PATH)
        
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        with open(FEATURES_PATH, 'r') as f:
            feature_cols = json.load(f)
        return model, preprocessor, feature_cols, None
    except Exception as e:
        return None, None, None, str(e)

def compute_base_fare(travel_distance, class_of_travel):
    """Compute base fare as fallback"""
    class_mult = {'1AC': 3, '2AC': 2.5, '3AC': 2, 'SL': 1, 'CC': 1.5, 'EC': 2}
    return round(travel_distance * 0.5 * class_mult.get(class_of_travel, 1), 2)

def make_prediction(input_dict, model, preprocessor, feature_cols):
    """Make prediction using the loaded model"""
    try:
        # Create DataFrame from input
        df = pd.DataFrame([input_dict])
        
        # Ensure all features exist
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0 if pd.api.types.is_numeric_dtype(type(0)) else 'NA'
        
        # Preprocess
        X_proc = preprocessor.transform(df[feature_cols])
        
        # Predict
        preds = model.predict(X_proc, verbose=0)
        
        # Extract predictions from multi-head output
        conf_p = float(preds[0].ravel()[0])
        canc_p = float(preds[1].ravel()[0])
        fare_p = float(preds[2].ravel()[0])
        
        # Clip probabilities
        conf_p = np.clip(conf_p, 0, 1)
        canc_p = np.clip(canc_p, 0, 1)
        
        # Validate fare
        if not np.isfinite(fare_p) or fare_p < 50 or fare_p > 10000:
            fare_p = compute_base_fare(input_dict.get('travel_distance', 100), 
                                      input_dict.get('Class of Travel', 'SL'))
        fare_p = round(fare_p, 2)
        
        return {
            'confirmation_probability': conf_p,
            'cancellation_probability': canc_p,
            'predicted_future_fare': fare_p
        }
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

def create_gauge_chart(value, title, color_scheme='Blues'):
    """Create a gauge chart for probability visualization"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20}},
        number={'suffix': "%", 'font': {'size': 36}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 33], 'color': '#ffe6e6'},
                {'range': [33, 66], 'color': '#fff9e6'},
                {'range': [66, 100], 'color': '#e6ffe6'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="white",
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🚂 Railway Booking Predictor</h1>', unsafe_allow_html=True)
    st.markdown("### Predict confirmation probability, cancellation risk, and future fare")
    
    # Load model artifacts
    with st.spinner("Loading model artifacts..."):
        model, preprocessor, feature_cols, error = load_model_artifacts()
    
    if error:
        st.error(f"❌ Error loading model artifacts: {error}")
        st.info("Please ensure you have trained the model by running: `python railway_model\\pipeline.py --csv \"Railway Ticket Confirmation.csv.csv\" --save-dir models`")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Sidebar for input
    st.sidebar.header("📋 Booking Details")
    
    # Travel Class
    class_of_travel = st.sidebar.selectbox(
        "Class of Travel",
        options=['1AC', '2AC', '3AC', 'SL', 'CC', 'EC'],
        index=2,
        help="Select the class of travel"
    )
    
    # Quota
    quota = st.sidebar.selectbox(
        "Quota",
        options=['GENERAL', 'TATKAL', 'PREMIUM_TATKAL', 'LADIES', 'SENIOR_CITIZEN'],
        index=0,
        help="Select the quota type"
    )
    
    # Train Type
    train_type = st.sidebar.selectbox(
        "Train Type",
        options=['Superfast', 'Express', 'Mail', 'Passenger', 'Rajdhani', 'Shatabdi', 'Duronto'],
        index=0,
        help="Select the type of train"
    )
    
    # Booking Channel
    booking_channel = st.sidebar.selectbox(
        "Booking Channel",
        options=['Web', 'Mobile', 'Counter', 'Agent'],
        index=0
    )
    
    # Station details
    st.sidebar.subheader("🚉 Journey Details")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        source_station = st.text_input(
            "Source Station",
            value="DELHI",
            help="Enter source station code or name"
        ).upper().strip()
    
    with col2:
        destination_station = st.text_input(
            "Destination Station",
            value="MUMBAI",
            help="Enter destination station code or name"
        ).upper().strip()
    
    # Travel details
    travel_distance = st.sidebar.slider(
        "Travel Distance (km)",
        min_value=10,
        max_value=4000,
        value=1400,
        step=10,
        help="Distance between source and destination"
    )
    
    num_passengers = st.sidebar.number_input(
        "Number of Passengers",
        min_value=1,
        max_value=6,
        value=2,
        help="Number of passengers (1-6)"
    )
    
    # Date selection for lead time calculation
    st.sidebar.subheader("📅 Booking Timeline")
    
    booking_date = st.sidebar.date_input(
        "Booking Date",
        value=datetime.now(),
        help="Date of booking"
    )
    
    journey_date = st.sidebar.date_input(
        "Journey Date",
        value=datetime.now() + timedelta(days=15),
        help="Date of journey"
    )
    
    # Calculate lead time
    lead_time_days = (journey_date - booking_date).days
    
    if lead_time_days < 0:
        st.sidebar.error("Journey date must be after booking date!")
        lead_time_days = 0
    else:
        st.sidebar.info(f"Lead Time: {lead_time_days} days")
    
    # Additional parameters
    st.sidebar.subheader("🎫 Additional Information")
    
    wl_position_num = st.sidebar.number_input(
        "Waitlist Position",
        min_value=0,
        max_value=1000,
        value=0,
        help="Current waitlist position (0 if confirmed)"
    )
    
    if wl_position_num == 0:
        wl_position_num = None
    
    seat_availability = st.sidebar.number_input(
        "Seat Availability",
        min_value=0,
        max_value=500,
        value=45,
        help="Number of available seats"
    )
    
    number_of_stations = st.sidebar.slider(
        "Number of Stations",
        min_value=2,
        max_value=100,
        value=12,
        help="Total stations between source and destination"
    )
    
    travel_time = st.sidebar.slider(
        "Travel Time (minutes)",
        min_value=30,
        max_value=3000,
        value=960,
        step=30,
        help="Expected journey duration"
    )
    
    # Predict button
    predict_button = st.sidebar.button("🔮 Predict", use_container_width=True)
    
    # Main content area
    if predict_button:
        # Validate inputs
        if not source_station or len(source_station) < 2:
            st.error("Please enter a valid source station (at least 2 characters)")
            return
        
        if not destination_station or len(destination_station) < 2:
            st.error("Please enter a valid destination station (at least 2 characters)")
            return
        
        if source_station == destination_station:
            st.error("Source and destination stations must be different!")
            return
        
        # Prepare input dictionary
        input_dict = {
            'Class of Travel': class_of_travel,
            'Quota': quota,
            'Train Type': train_type,
            'Booking Channel': booking_channel,
            'Source Station': source_station,
            'Destination Station': destination_station,
            'travel_distance': travel_distance,
            'num_passengers': num_passengers,
            'lead_time_days': lead_time_days,
            'wl_position_num': wl_position_num,
            'seat_availability': seat_availability,
            'Number of Stations': number_of_stations,
            'Travel Time': travel_time
        }
        
        # Make prediction
        with st.spinner("Making prediction..."):
            result = make_prediction(input_dict, model, preprocessor, feature_cols)
        
        if result:
            st.markdown("---")
            st.markdown("## 📊 Prediction Results")
            
            # Display metrics in columns
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    label="🎯 Confirmation Probability",
                    value=f"{result['confirmation_probability']*100:.1f}%",
                    delta="High" if result['confirmation_probability'] > 0.7 else "Low"
                )
            
            with col2:
                st.metric(
                    label="⚠️ Cancellation Risk",
                    value=f"{result['cancellation_probability']*100:.1f}%",
                    delta="High" if result['cancellation_probability'] > 0.5 else "Low",
                    delta_color="inverse"
                )
            
            with col3:
                st.metric(
                    label="💰 Predicted Fare",
                    value=f"₹{result['predicted_future_fare']:.2f}",
                    delta=f"₹{result['predicted_future_fare'] - compute_base_fare(travel_distance, class_of_travel):.2f} vs base"
                )
            
            # Gauge charts
            st.markdown("---")
            st.markdown("### 📈 Visual Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig1 = create_gauge_chart(
                    result['confirmation_probability'],
                    "Confirmation Probability"
                )
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                fig2 = create_gauge_chart(
                    result['cancellation_probability'],
                    "Cancellation Risk"
                )
                st.plotly_chart(fig2, use_container_width=True)
            
            # Recommendations
            st.markdown("---")
            st.markdown("### 💡 Recommendations")
            
            conf_prob = result['confirmation_probability']
            canc_prob = result['cancellation_probability']
            
            if conf_prob > 0.8:
                st.success("✅ **High confirmation chance!** Your booking is likely to be confirmed.")
            elif conf_prob > 0.5:
                st.warning("⚠️ **Moderate confirmation chance.** Consider booking a backup or checking alternate trains.")
            else:
                st.error("❌ **Low confirmation chance.** We recommend looking for alternative options.")
            
            if canc_prob > 0.6:
                st.warning("⚠️ **High cancellation risk detected.** Consider flexible booking options.")
            elif canc_prob > 0.3:
                st.info("ℹ️ **Moderate cancellation risk.** Keep an eye on your booking status.")
            else:
                st.success("✅ **Low cancellation risk.** Your booking appears stable.")
            
            # Journey summary
            st.markdown("---")
            st.markdown("### 📋 Journey Summary")
            
            summary_data = {
                "Parameter": [
                    "Route",
                    "Class",
                    "Train Type",
                    "Quota",
                    "Passengers",
                    "Distance",
                    "Travel Time",
                    "Lead Time",
                    "Booking Channel"
                ],
                "Value": [
                    f"{source_station} → {destination_station}",
                    class_of_travel,
                    train_type,
                    quota,
                    num_passengers,
                    f"{travel_distance} km",
                    f"{travel_time // 60}h {travel_time % 60}m",
                    f"{lead_time_days} days",
                    booking_channel
                ]
            }
            
            summary_df = pd.DataFrame(summary_data)
            st.table(summary_df)
            
    else:
        # Welcome message
        st.info("👈 Please fill in the booking details in the sidebar and click **Predict** to get your booking predictions.")
        
        # Sample example
        with st.expander("📖 See Example", expanded=True):
            st.markdown("""
            ### Example Booking Details:
            - **Route**: DELHI → MUMBAI
            - **Class**: 3AC
            - **Train Type**: Superfast
            - **Quota**: General
            - **Passengers**: 2
            - **Distance**: 1400 km
            - **Lead Time**: 15 days
            
            The model will predict:
            1. **Confirmation Probability** - Likelihood of booking confirmation
            2. **Cancellation Risk** - Probability of booking cancellation
            3. **Future Fare** - Expected ticket price including dynamic pricing
            """)
        
        # About section
        with st.expander("ℹ️ About This App"):
            st.markdown("""
            This application uses a **Multi-Head Neural Network** trained on railway booking data to predict:
            
            - **Confirmation Probability**: Uses booking patterns, lead time, seat availability, and other factors
            - **Cancellation Risk**: Analyzes historical cancellation patterns
            - **Dynamic Fare Prediction**: Estimates future fare based on demand, season, and quota
            
            The model considers multiple factors including:
            - Travel class and quota
            - Lead time (days before journey)
            - Seat availability and waitlist position
            - Train type and booking channel
            - Travel distance and number of stations
            """)

if __name__ == "__main__":
    main()

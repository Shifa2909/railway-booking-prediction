import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import json
import io
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Batch Predictor - Railway",
    page_icon="📊",
    layout="wide"
)

# Paths to model artifacts
MODEL_DIR = "models/railway_multihead"
PREPROCESSOR_PATH = "models/preprocessor.joblib"
FEATURES_PATH = "models/feature_cols.json"

@st.cache_resource
def load_model_artifacts():
    """Load model, preprocessor, and feature columns"""
    try:
        model = tf.keras.models.load_model(MODEL_DIR)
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

def make_batch_predictions(df_input, model, preprocessor, feature_cols):
    """Make predictions for a batch of bookings"""
    try:
        results = []
        
        for idx, row in df_input.iterrows():
            # Prepare input dictionary
            input_dict = row.to_dict()
            
            # Create DataFrame
            df = pd.DataFrame([input_dict])
            
            # Ensure all features exist
            for col in feature_cols:
                if col not in df.columns:
                    df[col] = 0 if pd.api.types.is_numeric_dtype(type(0)) else 'NA'
            
            # Preprocess
            X_proc = preprocessor.transform(df[feature_cols])
            
            # Predict
            preds = model.predict(X_proc, verbose=0)
            
            # Extract predictions
            conf_p = float(preds[0].ravel()[0])
            canc_p = float(preds[1].ravel()[0])
            fare_p = float(preds[2].ravel()[0])
            
            # Clip probabilities
            conf_p = np.clip(conf_p, 0, 1)
            canc_p = np.clip(canc_p, 0, 1)
            
            # Validate fare
            if not np.isfinite(fare_p) or fare_p < 50 or fare_p > 10000:
                fare_p = compute_base_fare(
                    input_dict.get('travel_distance', 100),
                    input_dict.get('Class of Travel', 'SL')
                )
            fare_p = round(fare_p, 2)
            
            results.append({
                'Row': idx + 1,
                'Confirmation_Probability_%': round(conf_p * 100, 2),
                'Cancellation_Probability_%': round(canc_p * 100, 2),
                'Predicted_Fare_₹': fare_p,
                'Recommendation': get_recommendation(conf_p, canc_p)
            })
        
        return pd.DataFrame(results)
    
    except Exception as e:
        st.error(f"Batch prediction error: {e}")
        return None

def get_recommendation(conf_prob, canc_prob):
    """Generate recommendation based on probabilities"""
    if conf_prob > 0.8 and canc_prob < 0.3:
        return "✅ Book - High confidence, Low risk"
    elif conf_prob > 0.6 and canc_prob < 0.5:
        return "⚠️ Consider - Moderate confidence"
    elif conf_prob > 0.4:
        return "🔍 Check alternatives - Uncertain"
    else:
        return "❌ Not recommended - Low confidence"

def create_sample_csv():
    """Create a sample CSV template"""
    sample_data = {
        'Class of Travel': ['3AC', '2AC', 'SL'],
        'Quota': ['GENERAL', 'TATKAL', 'GENERAL'],
        'Train Type': ['Superfast', 'Express', 'Mail'],
        'Booking Channel': ['Web', 'Mobile', 'Web'],
        'Source Station': ['DELHI', 'MUMBAI', 'BANGALORE'],
        'Destination Station': ['MUMBAI', 'DELHI', 'CHENNAI'],
        'travel_distance': [1400, 1400, 350],
        'num_passengers': [2, 1, 4],
        'lead_time_days': [15, 2, 30],
        'wl_position_num': [0, 10, 0],
        'seat_availability': [45, 5, 100],
        'Number of Stations': [12, 12, 8],
        'Travel Time': [960, 980, 420]
    }
    return pd.DataFrame(sample_data)

def main():
    st.title("📊 Batch Railway Booking Predictor")
    st.markdown("Upload a CSV file with multiple booking details to get predictions in bulk")
    
    # Load model
    with st.spinner("Loading model artifacts..."):
        model, preprocessor, feature_cols, error = load_model_artifacts()
    
    if error:
        st.error(f"❌ Error loading model: {error}")
        st.info("Please train the model first using: `python railway_model\\pipeline.py`")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["📤 Upload CSV", "📋 Required Format", "💾 Download Template"])
    
    with tab1:
        st.markdown("### Upload Your Booking Data")
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="Upload a CSV file with booking details"
        )
        
        if uploaded_file is not None:
            try:
                # Read CSV
                df = pd.read_csv(uploaded_file)
                
                st.markdown(f"**Uploaded file**: {uploaded_file.name}")
                st.markdown(f"**Number of bookings**: {len(df)}")
                
                # Show preview
                with st.expander("Preview uploaded data", expanded=True):
                    st.dataframe(df.head(10))
                
                # Validate columns
                required_cols = [
                    'Class of Travel', 'Quota', 'Train Type', 'Booking Channel',
                    'Source Station', 'Destination Station', 'travel_distance',
                    'num_passengers', 'lead_time_days', 'Number of Stations', 'Travel Time'
                ]
                
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
                    st.info("Please download the template from the 'Download Template' tab")
                else:
                    # Predict button
                    if st.button("🔮 Generate Predictions", type="primary", use_container_width=True):
                        with st.spinner(f"Processing {len(df)} bookings..."):
                            results_df = make_batch_predictions(df, model, preprocessor, feature_cols)
                        
                        if results_df is not None:
                            st.success(f"✅ Successfully processed {len(results_df)} bookings!")
                            
                            # Display results
                            st.markdown("### 📊 Prediction Results")
                            st.dataframe(results_df, use_container_width=True)
                            
                            # Statistics
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                avg_conf = results_df['Confirmation_Probability_%'].mean()
                                st.metric("Average Confirmation", f"{avg_conf:.1f}%")
                            
                            with col2:
                                avg_canc = results_df['Cancellation_Probability_%'].mean()
                                st.metric("Average Cancellation Risk", f"{avg_canc:.1f}%")
                            
                            with col3:
                                avg_fare = results_df['Predicted_Fare_₹'].mean()
                                st.metric("Average Fare", f"₹{avg_fare:.2f}")
                            
                            # Visualizations
                            st.markdown("---")
                            st.markdown("### 📈 Batch Results Visualization")
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Confirmation probability distribution
                                fig = px.histogram(
                                    results_df,
                                    x='Confirmation_Probability_%',
                                    nbins=20,
                                    title="Distribution of Confirmation Probabilities",
                                    labels={'Confirmation_Probability_%': 'Confirmation Probability (%)'},
                                    color_discrete_sequence=['#00CC96']
                                )
                                st.plotly_chart(fig, use_container_width=True)
                            
                            with col2:
                                # Cancellation probability distribution
                                fig = px.histogram(
                                    results_df,
                                    x='Cancellation_Probability_%',
                                    nbins=20,
                                    title="Distribution of Cancellation Probabilities",
                                    labels={'Cancellation_Probability_%': 'Cancellation Probability (%)'},
                                    color_discrete_sequence=['#EF553B']
                                )
                                st.plotly_chart(fig, use_container_width=True)
                            
                            # Fare distribution
                            fig = px.box(
                                results_df,
                                y='Predicted_Fare_₹',
                                title="Predicted Fare Distribution",
                                labels={'Predicted_Fare_₹': 'Predicted Fare (₹)'}
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Recommendation distribution
                            rec_counts = results_df['Recommendation'].value_counts()
                            fig = px.pie(
                                values=rec_counts.values,
                                names=rec_counts.index,
                                title="Recommendation Distribution",
                                hole=0.4
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Merge with original data
                            combined_df = pd.concat([df.reset_index(drop=True), results_df.drop('Row', axis=1)], axis=1)
                            
                            # Download results
                            csv_buffer = io.StringIO()
                            combined_df.to_csv(csv_buffer, index=False)
                            csv_bytes = csv_buffer.getvalue().encode()
                            
                            st.download_button(
                                label="📥 Download Results as CSV",
                                data=csv_bytes,
                                file_name="railway_predictions.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
            
            except Exception as e:
                st.error(f"Error processing file: {e}")
    
    with tab2:
        st.markdown("### Required CSV Format")
        st.markdown("""
        Your CSV file must contain the following columns:
        
        | Column Name | Type | Description | Example |
        |------------|------|-------------|---------|
        | Class of Travel | Text | Travel class | 3AC, 2AC, SL, 1AC, CC, EC |
        | Quota | Text | Booking quota | GENERAL, TATKAL, PREMIUM_TATKAL |
        | Train Type | Text | Type of train | Superfast, Express, Mail |
        | Booking Channel | Text | Channel used | Web, Mobile, Counter, Agent |
        | Source Station | Text | Starting station | DELHI, MUMBAI |
        | Destination Station | Text | Destination | MUMBAI, CHENNAI |
        | travel_distance | Number | Distance in km | 1400 |
        | num_passengers | Integer | Number of passengers | 1-6 |
        | lead_time_days | Integer | Days in advance | 0-120 |
        | wl_position_num | Integer | Waitlist position (0 if confirmed) | 0, 10, 25 |
        | seat_availability | Integer | Available seats | 0-500 |
        | Number of Stations | Integer | Stations in route | 5-100 |
        | Travel Time | Integer | Duration in minutes | 480, 960 |
        
        **Notes:**
        - Column names are case-sensitive
        - Use exact spelling as shown above
        - `wl_position_num` can be 0 or empty for confirmed bookings
        """)
    
    with tab3:
        st.markdown("### Download CSV Template")
        st.markdown("Download a sample CSV file to use as a template for your data.")
        
        # Create sample
        sample_df = create_sample_csv()
        
        # Show sample
        st.markdown("**Preview:**")
        st.dataframe(sample_df)
        
        # Download button
        csv_buffer = io.StringIO()
        sample_df.to_csv(csv_buffer, index=False)
        csv_bytes = csv_buffer.getvalue().encode()
        
        st.download_button(
            label="📥 Download Template CSV",
            data=csv_bytes,
            file_name="railway_booking_template.csv",
            mime="text/csv",
            use_container_width=True
        )

if __name__ == "__main__":
    main()

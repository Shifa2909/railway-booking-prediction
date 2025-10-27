# 🚂 Railway Booking Predictor - Streamlit UI

A beautiful, interactive web application for predicting railway booking confirmation probability, cancellation risk, and future fare using machine learning.

## ✨ Features

- **Interactive UI**: User-friendly interface built with Streamlit
- **Multi-Head Predictions**: 
  - Confirmation Probability (0-100%)
  - Cancellation Risk (0-100%)
  - Predicted Future Fare (₹)
- **Visual Analytics**: 
  - Gauge charts for probability visualization
  - Metric cards with comparative insights
- **Smart Recommendations**: Context-aware suggestions based on predictions
- **Comprehensive Input Validation**: Ensures data quality before prediction

## 📋 Prerequisites

1. **Trained Model**: You must have a trained model before using the UI. If not, train it first:

```powershell
python railway_model\pipeline.py --csv "Railway Ticket Confirmation.csv.csv" --save-dir models
```

This will create:
- `models/railway_multihead/` - Saved Keras model
- `models/preprocessor.joblib` - Fitted preprocessor
- `models/feature_cols.json` - Feature column names

2. **Python Environment**: Python 3.8 or higher

## 🚀 Installation & Setup

### Step 1: Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

This will install:
- streamlit - Web framework
- plotly - Interactive visualizations
- tensorflow - ML model inference
- pandas, numpy - Data processing
- joblib - Model loading
- scikit-learn - Preprocessing

### Step 2: Verify Model Artifacts

Ensure the following files exist:
```
models/
  ├── railway_multihead/
  │   ├── saved_model.pb
  │   └── variables/
  ├── preprocessor.joblib
  └── feature_cols.json
```

### Step 3: Run the Application

**Option A: Using the batch file (Recommended)**
```powershell
.\run_streamlit.cmd
```

**Option B: Direct command**
```powershell
streamlit run streamlit_app.py
```

The app will automatically open in your default browser at `http://localhost:8501`

## 🎯 How to Use

### 1. Fill in Booking Details (Sidebar)

#### Travel Information
- **Class of Travel**: Select from 1AC, 2AC, 3AC, SL, CC, EC
- **Quota**: GENERAL, TATKAL, PREMIUM_TATKAL, LADIES, SENIOR_CITIZEN
- **Train Type**: Superfast, Express, Mail, Passenger, Rajdhani, etc.
- **Booking Channel**: Web, Mobile, Counter, Agent

#### Journey Details
- **Source Station**: Enter station code or name (e.g., DELHI)
- **Destination Station**: Enter station code or name (e.g., MUMBAI)
- **Travel Distance**: Distance in kilometers (10-4000 km)
- **Number of Passengers**: 1-6 passengers

#### Timeline
- **Booking Date**: When you're booking
- **Journey Date**: When you'll travel
- **Lead Time**: Automatically calculated (shows advance booking days)

#### Additional Parameters
- **Waitlist Position**: Current position (0 if confirmed)
- **Seat Availability**: Number of available seats
- **Number of Stations**: Stops between source and destination
- **Travel Time**: Journey duration in minutes

### 2. Get Predictions

Click the **🔮 Predict** button to get:

1. **Confirmation Probability**: Likelihood of booking confirmation
   - ✅ >80%: High chance
   - ⚠️ 50-80%: Moderate chance
   - ❌ <50%: Low chance

2. **Cancellation Risk**: Probability of booking cancellation
   - ✅ <30%: Low risk
   - ℹ️ 30-60%: Moderate risk
   - ⚠️ >60%: High risk

3. **Predicted Future Fare**: Dynamic pricing estimate in ₹
   - Includes surge pricing based on demand
   - Considers quota, season, and availability

### 3. Review Results

The app displays:
- **Metric Cards**: Quick overview of all predictions
- **Gauge Charts**: Visual probability representation
- **Recommendations**: Smart suggestions based on your booking
- **Journey Summary**: Complete booking details review

## 📊 Understanding the Predictions

### Confirmation Probability
Based on:
- Seat availability
- Lead time (days in advance)
- Quota type (Tatkal vs General)
- Historical booking patterns
- Train type and class

### Cancellation Risk
Factors:
- Lead time (more time = higher cancellation chance)
- Number of passengers
- Quota type
- Seasonal patterns

### Future Fare Prediction
Considers:
- Base fare by class and distance
- Surge pricing (seat availability)
- Quota premium (Tatkal charges)
- Seasonal demand

## 🔧 Troubleshooting

### Model Not Found Error
```
❌ Error loading model artifacts
```
**Solution**: Train the model first:
```powershell
python railway_model\pipeline.py --csv "Railway Ticket Confirmation.csv.csv" --save-dir models
```

### Import Errors
```
Import "streamlit" could not be resolved
```
**Solution**: Install dependencies:
```powershell
python -m pip install -r requirements.txt
```

### Port Already in Use
```
Address already in use
```
**Solution**: Use a different port:
```powershell
streamlit run streamlit_app.py --server.port 8502
```

## 🎨 Features & UI Components

### Interactive Elements
- ✅ Real-time input validation
- ✅ Dynamic date pickers with auto-calculated lead time
- ✅ Slider controls for intuitive value selection
- ✅ Dropdown menus for categorical selections

### Visualizations
- 📊 Gauge charts for probability metrics
- 📈 Metric cards with delta comparisons
- 📋 Summary tables for journey details

### Smart Features
- 💡 Context-aware recommendations
- 🎯 Automatic fare validation with fallback
- ⚠️ Input validation and error messages
- 📖 Example booking with explanations

## 📝 Example Usage

### Sample Input:
- **Route**: DELHI → MUMBAI
- **Class**: 3AC
- **Train Type**: Superfast
- **Quota**: GENERAL
- **Passengers**: 2
- **Distance**: 1400 km
- **Lead Time**: 15 days
- **Seat Availability**: 45

### Expected Output:
- Confirmation Probability: ~75-85%
- Cancellation Risk: ~15-25%
- Predicted Fare: ₹1,800-2,200

## 🌟 Advanced Usage

### Running on Network
Make the app accessible on your local network:
```powershell
streamlit run streamlit_app.py --server.address 0.0.0.0
```

### Custom Port
```powershell
streamlit run streamlit_app.py --server.port 8080
```

### Auto-reload on File Changes
Streamlit automatically reloads when you modify the code!

## 🔐 Model Information

The application uses a **Multi-Head Neural Network** with:
- **Input Layer**: Preprocessed features (numeric + one-hot encoded categorical)
- **Shared Layers**: Dense layers with dropout for regularization
- **Output Heads**: 
  1. Confirmation (sigmoid activation)
  2. Cancellation (sigmoid activation)
  3. Fare prediction (linear activation)

## 📦 File Structure

```
Railway/
├── streamlit_app.py          # Main Streamlit application
├── run_streamlit.cmd          # Quick launcher script
├── requirements.txt           # Python dependencies
├── STREAMLIT_README.md        # This file
├── railway_model/
│   ├── pipeline.py           # Model training
│   ├── inference.py          # Prediction logic (API version)
│   └── api.py                # FastAPI endpoint
└── models/
    ├── railway_multihead/    # Trained model
    ├── preprocessor.joblib   # Fitted preprocessor
    └── feature_cols.json     # Feature names
```

## 🤝 Support

If you encounter issues:
1. Ensure all dependencies are installed
2. Verify model artifacts exist in `models/` folder
3. Check Python version (3.8+)
4. Review the error message in the app

## 📜 License

This project is part of the Railway Booking Prediction system.

## 🚀 Future Enhancements

Potential improvements:
- [ ] Batch prediction from CSV upload
- [ ] Historical trends visualization
- [ ] Model performance metrics dashboard
- [ ] Alternative train suggestions
- [ ] Export predictions to PDF/CSV
- [ ] Multi-language support

---

**Enjoy predicting your railway bookings! 🎉**

# 📂 Railway Booking Predictor - Complete Project Structure

## 🏗️ Directory Organization

```
Railway/                                    🏠 Project Root
│
├── 📱 STREAMLIT APPLICATIONS (Root - Easy Launch)
│   ├── streamlit_app_demo.py              ⭐ Main demo app (rule-based, no ML needed)
│   ├── streamlit_app.py                   🧠 Full ML app (requires trained model)
│   ├── streamlit_batch.py                 📊 Batch CSV upload & predictions
│   └── streamlit_home.py                  🏠 Landing page with navigation
│
├── 📊 DATA DIRECTORY
│   └── data/
│       └── Railway Ticket Confirmation.csv.csv
│           ↳ 30,000 bookings with realistic patterns
│           ↳ Lead times: 0-120 days (mean: 34 days)
│           ↳ Status mix: 65% CNF, 28% WL, 5% RAC, 2% CAN
│
├── 🧠 MACHINE LEARNING
│   ├── railway_model/                     Core ML package
│   │   ├── __init__.py                    Package initialization
│   │   ├── api.py                         FastAPI REST endpoints
│   │   ├── inference.py                   Load model & predict
│   │   ├── model.py                       Multi-head neural network
│   │   ├── pipeline.py                    Training pipeline
│   │   └── preprocessor.py                Feature engineering
│   │
│   └── models/                            💾 Trained artifacts (auto-generated)
│       ├── railway_classifier.keras       Binary classifiers
│       ├── railway_regressor.keras        Fare regression
│       └── preprocessing_pipeline.pkl     Fitted preprocessor
│
├── 🛠️ SCRIPTS & UTILITIES
│   └── scripts/
│       ├── run_streamlit.cmd              ⚡ Quick launcher (Windows)
│       ├── setup_streamlit.cmd            📦 Auto-install dependencies
│       ├── setup_and_run.cmd              🚀 Complete setup + launch
│       ├── fix_synthetic_data.py          🔧 Generate realistic booking data
│       ├── run_local_predict.py           🎯 CLI prediction interface
│       ├── inspect_preds.py               🔍 Analyze model predictions
│       └── inspect_preprocessed.py        🔬 Debug preprocessing pipeline
│
├── 🧪 TESTING
│   └── tests/
│       ├── test_api.py                    API endpoint unit tests
│       └── example_request.json           Sample API request payload
│
├── 📚 DOCUMENTATION
│   └── docs/
│       ├── README.md                      📖 Main documentation
│       ├── STREAMLIT_README.md            🎨 UI features guide
│       ├── QUICK_START_GUIDE.md           ⚡ Quick reference
│       ├── DATA_VISUALIZATION_GUIDE.md    📊 Chart explanations
│       ├── VISUALIZATION_SUMMARY.txt      📝 Visualization list
│       └── INSTALLATION_SUMMARY.txt       🔧 Setup notes
│
├── ⚙️ CONFIGURATION
│   ├── requirements.txt                   📋 Python dependencies
│   ├── .gitignore                         🚫 Git exclusions
│   ├── .streamlit/                        Streamlit configuration
│   │   └── config.toml                    🎨 UI theme (colors, fonts)
│   │
│   └── .venv/                             🐍 Virtual environment (excluded from git)
│
├── 📝 LOGS
│   └── logs/                              Application runtime logs
│
└── 🔧 LEGACY/UTILS (Optional)
    └── utils/
        └── web/                           Original HTML/JS interface
            ├── index.html                 Static web page
            ├── app.js                     JavaScript logic
            └── styles.css                 CSS styling

```

---

## 📊 File Breakdown by Purpose

### 🎯 User-Facing Applications

| File | Purpose | Requires ML? | Port |
|------|---------|--------------|------|
| `streamlit_app_demo.py` | Demo with rule-based predictions | ❌ No | 8503 |
| `streamlit_app.py` | Full ML-powered predictions | ✅ Yes | 8501 |
| `streamlit_batch.py` | Batch CSV processing | ❌ No | 8502 |
| `streamlit_home.py` | Navigation landing page | ❌ No | 8500 |

---

### 🧠 Machine Learning Components

| Component | File | Description |
|-----------|------|-------------|
| **Architecture** | `model.py` | Multi-head neural network (confirmation, cancellation, fare) |
| **Training** | `pipeline.py` | End-to-end training pipeline with data augmentation |
| **Inference** | `inference.py` | Load artifacts and generate predictions |
| **Preprocessing** | `preprocessor.py` | Feature engineering, encoding, scaling |
| **API** | `api.py` | FastAPI REST endpoints for predictions |

**Model Outputs:**
1. Confirmation probability (0-100%)
2. Cancellation probability (0-100%)
3. Estimated fare (₹ amount)

---

### 🛠️ Utility Scripts

| Script | Purpose | Usage |
|--------|---------|-------|
| `run_streamlit.cmd` | Quick launch | `.\scripts\run_streamlit.cmd` |
| `setup_streamlit.cmd` | Install dependencies | Auto-runs pip install |
| `fix_synthetic_data.py` | Create realistic data | `python scripts\fix_synthetic_data.py` |
| `run_local_predict.py` | CLI predictions | `python scripts\run_local_predict.py` |
| `inspect_preds.py` | Analyze predictions | Debug model outputs |
| `inspect_preprocessed.py` | Check preprocessing | Debug feature engineering |

---

### 📊 Data Files

**Main Dataset:** `data/Railway Ticket Confirmation.csv.csv`

**Columns (21 total):**
- Identifiers: PNR Number, Train Number
- Journey Details: Date of Journey, Booking Date
- Train Info: Class of Travel, Quota, Train Type
- Route: Source Station, Destination Station
- Booking: Booking Channel, Number of Passengers
- Status: Current Status, Confirmation Status, Waitlist Position
- Metrics: Travel Distance, Travel Time, Number of Stations
- Features: Seat Availability, Age of Passengers
- Flags: Holiday or Peak Season, Special Considerations

**Dataset Statistics:**
- Records: 30,000
- Date Range: Jan 2024 - Jan 2025
- Lead Time: Mean 34 days, Median 26 days
- Status Distribution: 65% Confirmed, 28% Waitlist, 5% RAC, 2% Cancelled

---

### 📚 Documentation Files

| Document | Audience | Content |
|----------|----------|---------|
| **README.md** | All users | Complete project overview |
| **STREAMLIT_README.md** | End users | UI feature guide |
| **QUICK_START_GUIDE.md** | New users | Step-by-step setup |
| **DATA_VISUALIZATION_GUIDE.md** | Analysts | Chart explanations |
| **PROJECT_STRUCTURE.md** | Developers | This file! |

---

## 🔄 Data Flow

### Demo Mode Flow
```
User Input
    ↓
streamlit_app_demo.py
    ↓
compute_demo_predictions()
    ↓
Rule-Based Logic
    ├─ Confirmation: Based on waitlist, seat availability, lead time
    ├─ Cancellation: Inverse of confirmation
    └─ Fare: Based on class, distance, train type
    ↓
Display Results with Gauge Charts
```

### ML Mode Flow
```
User Input
    ↓
streamlit_app.py
    ↓
railway_model/inference.py
    ↓
Load: preprocessor.pkl + model.keras
    ↓
Preprocessing
    ├─ Encode categorical features
    ├─ Scale numerical features
    └─ Handle missing values
    ↓
Multi-Head Neural Network
    ├─ Shared layers (128→64→32 neurons)
    ├─ Classification Head 1 (Confirmation)
    ├─ Classification Head 2 (Cancellation)
    └─ Regression Head (Fare)
    ↓
Post-Processing
    ├─ Probabilities to percentages
    ├─ Clip values to valid ranges
    └─ Format currency
    ↓
Display Results + Recommendations
```

### Batch Processing Flow
```
CSV Upload
    ↓
streamlit_batch.py
    ↓
Validate Columns
    ↓
Loop: For each row
    ├─ Extract features
    ├─ Call prediction function
    └─ Store results
    ↓
Aggregate Results
    ├─ Create visualizations
    ├─ Generate statistics
    └─ Prepare download
    ↓
Display Charts + Download Button
```

---

## 🏃 Execution Entry Points

### For End Users
```powershell
# Quick start
.\scripts\run_streamlit.cmd

# Manual start
streamlit run streamlit_app_demo.py
```

### For Developers
```powershell
# Train model
python railway_model\pipeline.py --csv data\Railway_Ticket_Confirmation.csv.csv --save-dir models

# Run API server
python railway_model\api.py

# Run tests
python tests\test_api.py

# Generate new data
python scripts\fix_synthetic_data.py
```

---

## 📦 Installation Files

**requirements.txt** - Python packages:
```
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
plotly>=5.14.0
tensorflow>=2.9.0
scikit-learn>=1.3.0
joblib>=1.3.0
fastapi>=0.100.0
uvicorn>=0.23.0
```

**.streamlit/config.toml** - UI theme:
```toml
[theme]
primaryColor = "#FF6B6B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"
```

**.gitignore** - Excluded from version control:
- `.venv/`, `__pycache__/`
- `models/*.keras`, `*.pkl`
- `logs/`, `*.log`
- IDE configs

---

## 🎨 Visualization Components

### Tab 1: Overview
- Total bookings metric
- Status distribution (pie chart with 4 categories)
- Class distribution (horizontal bar)
- Top 5 classes (insight box)

### Tab 2: Train Analysis
- Train type distribution (bars with percentages)
- Average vs Median travel time (dual-axis chart)
- Class × Train type heatmap
- Fastest/slowest train insights

### Tab 3: Booking Patterns
- Quota distribution (donut chart)
- Booking channels (color-coded bars)
- Group size histogram
- Lead time distribution (with mean/median markers)
- Last-minute vs advance booking stats

### Tab 4: Route Analysis
- Top 10 source stations (ranked with percentages)
- Top 10 destination stations (ranked)
- Top 20 popular routes (heatmap)
- Distance box plot with quartiles
- Short/medium/long journey breakdown

### Tab 5: Time Trends
- Monthly booking trends (area chart with average line)
- Day-of-week distribution (weekday vs weekend)
- Peak season vs regular (donut with ratio)
- Busiest/quietest day insights

**Total Charts:** 20+  
**Total Metrics:** 50+  
**Interactive Features:** Hover, zoom, download, filters

---

## 🔒 Security & Privacy

- No real user data (synthetic dataset)
- No external API calls (runs locally)
- No authentication required (demo mode)
- Model artifacts stored locally
- Logs contain no PII

---

## 🚀 Deployment Options

### Local Development
```powershell
streamlit run streamlit_app_demo.py
```

### Production (Streamlit Cloud)
```yaml
# Create streamlit_app.py in root
# Push to GitHub
# Connect to Streamlit Cloud
# Auto-deploy on push
```

### Docker (Future)
```dockerfile
FROM python:3.11-slim
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
CMD ["streamlit", "run", "streamlit_app_demo.py"]
```

---

## 📈 Project Metrics

**Lines of Code:**
- Python: ~3,500 lines
- Documentation: ~2,000 lines
- Total: ~5,500 lines

**Files:**
- Python scripts: 15
- Documentation: 7
- Configuration: 3
- Data: 1

**Features:**
- Prediction modes: 2
- Visualization tabs: 5
- Charts: 20+
- Metrics: 50+

---

## 🎯 Next Steps for Users

1. **Explore Demo**: Run `streamlit_app_demo.py` to see features
2. **Understand Data**: Check visualizations in Data tab
3. **Try Predictions**: Make single predictions with different inputs
4. **Batch Process**: Upload CSV for bulk predictions
5. **Train Model**: (Optional) Train ML model for better accuracy
6. **Customize**: Modify code, add features, change theme

---

## 🤝 Contributing Guide

1. **Fork** repository
2. **Create** feature branch: `git checkout -b feature-name`
3. **Modify** code in appropriate directory
4. **Test** changes: Run app and verify
5. **Document** changes in README
6. **Commit** with clear message
7. **Push** to your fork
8. **Create** Pull Request

---

## 📞 Quick Reference

**Start App:** `.\scripts\run_streamlit.cmd`  
**Data Location:** `data/Railway Ticket Confirmation.csv.csv`  
**Model Location:** `models/` (after training)  
**Logs:** `logs/`  
**Docs:** `docs/`  

**Default Ports:**
- Demo: 8503
- Full ML: 8501
- Batch: 8502
- Home: 8500

---

**Last Updated:** October 2025  
**Version:** 2.0  
**Maintainer:** Your Team  
**Status:** Production Ready ✅

---

**Need help?** Check `docs/QUICK_START_GUIDE.md` or `docs/STREAMLIT_README.md`

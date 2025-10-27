# Railway multi-head model

This workspace contains a prototype ML pipeline for a railway booking dataset. It trains a Keras multi-head model that predicts:

- Confirmation probability (binary classification)
- Cancellation probability (binary classification; synthetic labels for demo)
- Future fare (regression; synthetic labels for demo)

## 🎉 NEW: Streamlit Web UI Available!

We now have a beautiful interactive web interface! See [QUICK_START_GUIDE.md](QUICK_START_GUIDE.md) for details.

**Quick Launch:**
```powershell
.\run_streamlit.cmd
```

Three UI modes available:
- **Single Prediction** (`streamlit_app.py`) - Interactive form with visual analytics
- **Batch Prediction** (`streamlit_batch.py`) - Upload CSV for bulk predictions
- **Home Page** (`streamlit_home.py`) - Navigation and overview

Files of interest
- `railway_model/pipeline.py` — end-to-end training script. It preprocesses data, trains the model, and (when run as a script) saves the trained model and preprocessing artifacts to `models/`.
- `railway_model/inference.py` — simple CLI to load saved model + preprocessor and produce JSON predictions from a CSV row or a JSON record.
- `streamlit_app.py` — **NEW!** Interactive web UI for single predictions with visual analytics
- `streamlit_batch.py` — **NEW!** Batch prediction UI for CSV uploads
- `streamlit_home.py` — **NEW!** Landing page with navigation

Quick start

1. Install dependencies (from workspace root):

```powershell
python -m pip install -r requirements.txt
```

2. Train and save model (this will train and write artifacts to `models/`):

```powershell
python -u railway_model\pipeline.py --csv "Railway Ticket Confirmation.csv.csv" --save-dir models
```

3. Run inference on the first row of the CSV:

```powershell
python railway_model\inference.py --csv "Railway Ticket Confirmation.csv.csv" --index 0
```

Artifacts produced
- `models/railway_multihead/` — SavedModel directory (Keras SavedModel format)
- `models/preprocessor.joblib` — fitted sklearn ColumnTransformer
- `models/feature_cols.json` — list of feature columns used by the preprocessor

Notes
- The dataset used here did not include explicit cancellation or future fare labels; these were synthesized for demo purposes by `synthesize_additional_targets` in `pipeline.py`. For production use, replace synthetic labels with historical labels.
- The inference script expects the same raw CSV column names used in the preprocessing step (e.g., `Class of Travel`, `Quota`, `Travel Distance`, etc.). If columns are missing from an input record, the preprocessor will fill them with NaN/placeholder values before transformation.

If you want, I can: export a small sample JSON input, add a unit test for the inference flow, or tune the model/hyperparameters.

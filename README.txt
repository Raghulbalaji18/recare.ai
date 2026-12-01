# Diabetes Patient Readmission Prediction — CatBoost + Flask UI

## Features
- Dashboard showing the previously calculated held-out benchmark metrics.
- Single-patient form containing all 47 model input features.
- Batch prediction by CSV upload.
- Downloadable CSV template and prediction output.
- Loads the included CatBoost model (`.cbm`).

## Setup (Windows PowerShell)
1. Extract this ZIP.
2. Open PowerShell in the extracted folder.
3. Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Start the app:

```powershell
python app.py
```

6. Open this address in your browser:

`http://127.0.0.1:5000`

## CSV prediction
Download `new_patient_template.csv` from the dashboard. Populate it with one or more patient rows, keeping all required feature column names. Upload it under CSV Upload. Do not include `readmitted` as an input. The app ignores `encounter_id` and `patient_nbr` if present.

## Target definition
- `NO` => 0 (not readmitted)
- `<30` or `>30` => 1 (readmitted)

This is a binary prediction. It does not distinguish readmission within 30 days from readmission after 30 days.

## Benchmark methodology
The metrics shown are from an 80/20 GroupShuffleSplit grouped by patient_nbr, using the benchmark artifact generated with this project. The deployment model included here was trained on all available historical rows after evaluation. Therefore, dashboard metrics refer to the held-out evaluation model, not a fresh test of the all-data deployment artifact.

## Important
Research/educational prototype only. Not clinically validated, not a diagnosis, and not suitable as the sole basis for treatment, discharge, or care decisions. Validate prospectively, assess calibration and subgroup performance, and obtain appropriate clinical and privacy approvals before any real-world use. Do not upload identifiable patient data unless you are authorized and the environment is approved for it.

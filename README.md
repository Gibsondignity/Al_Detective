# Design and Implementation of an AI-Based Network Intrusion Detection System Using Machine Learning

## Project Description
This project is a Django-based, defense-ready web application for dataset-driven network intrusion detection. It supports dataset preparation, machine learning model training, prediction workflows, detection auditing, and professional report generation using real database records.

## Main Features
- Authentication and protected navigation
- Professional cybersecurity dashboard with system status indicators
- CICIDS2017 dataset scanning, preview, and label analysis
- Dataset preparation for binary classification (Normal vs Suspicious)
- Model training pipeline:
  - Decision Tree
  - Random Forest
  - Logistic Regression
- Automatic active model selection using best F1-score
- Model performance analytics and comparison charts
- Single prediction form with validation and sample input helper
- Batch prediction with CSV validation and downloadable outputs
- Detection history with filters, search, and pagination
- Reports and analytics dashboard with filters and exports
- Printable academic report view (Print / Save as PDF)
- CSV exports for predictions, model performance, and dataset summaries
- Admin-only user management overview
- Settings page with defense demo checklist

## Technologies Used
- Django
- Python
- SQLite
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Bootstrap 5
- Bootstrap Icons
- Chart.js

## Dataset
- Dataset used: **CICIDS2017**
- Place CSV files in:

```text
MachineLearningCVE/
```

## Project Scope
This system is focused on supervised machine learning with prepared historical network traffic datasets.

### Important Limitations
- The system is dataset-based.
- It does **not** capture live network packets.
- It does **not** automatically block attackers.
- It is **not** a replacement for a commercial IDS/IPS platform.

## Installation and Setup
1. Open the project folder.
2. (Optional) Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Apply migrations:

```bash
python3 manage.py makemigrations
python3 manage.py migrate
```

5. Create an admin user:

```bash
python3 manage.py createsuperuser
```

6. Run the server:

```bash
python3 manage.py runserver
```

7. Open in browser:

```text
http://127.0.0.1:8000/
```

## Usage Workflow
### 1. Dataset Files
1. Go to Dataset Files.
2. Confirm CICIDS2017 CSV files are detected.
3. Preview and analyze labels as needed.

### 2. Prepare Dataset
1. Open Prepare Dataset.
2. Select one or more CSV files.
3. Choose maximum rows per file.
4. Run preparation and view summary.

### 3. Train Models
1. Open Train Models.
2. Click Train All Models (admin/staff).
3. Confirm metrics and active model selection.

### 4. Single Prediction
1. Open Traffic Prediction.
2. Fill feature values manually or click Load Sample Traffic Values.
3. Run prediction and review result.

### 5. Batch Prediction
1. Open Batch Prediction.
2. Upload valid CSV file.
3. Review output summary and download generated results.

### 6. Detection History
1. Open Detection History.
2. Use filters/search to review records.
3. Open details for audit-ready record inspection.

### 7. Reports and Analytics
1. Open Reports & Analytics.
2. Apply filters (date, label, model, user for admin).
3. Review charts, tables, and summaries.
4. Export CSV reports.
5. Open printable report and Print / Save as PDF.

## Access Control
- All major pages require login.
- User Management is admin/staff only.
- Normal users can only see/export their own prediction data.
- Admin/staff users can view/export all users' prediction records.

## Defense Demo Steps
See [DEFENSE_DEMO_GUIDE.md](DEFENSE_DEMO_GUIDE.md) for a practical presentation sequence.

## Final Testing Checklist
See [FINAL_TESTING_CHECKLIST.md](FINAL_TESTING_CHECKLIST.md).

## Screenshot Placeholders
Use these suggested placeholders in your final report or slides:
- Login page screenshot
- Dashboard overview screenshot
- Dataset Files page screenshot
- Prepared Dataset Summary screenshot
- Train Models page screenshot
- Model Performance charts screenshot
- Single Prediction result screenshot
- Batch Prediction result screenshot
- Detection History screenshot
- Reports and Analytics screenshot
- Printable report screenshot

Suggested folder for screenshots:

```text
docs/screenshots/
```

## Troubleshooting
- Dataset folder missing:
  - Ensure `MachineLearningCVE/` exists at project root.
- No prepared dataset:
  - Run Prepare Dataset before model training.
- No active model:
  - Train models and confirm at least one trained model is active.
- Missing model/preprocessor artifacts:
  - Retrain models to regenerate files in `media/models/`.
- Batch CSV errors:
  - Ensure `.csv` file type, required columns, and numeric values.
- Empty reports:
  - Run predictions first so charts and tables have records.

## Validation Commands
Use these before final defense:

```bash
python3 manage.py check
python3 manage.py makemigrations
python3 manage.py migrate
```

Optional for deployment-oriented static collection:

```bash
python3 manage.py collectstatic --noinput
```

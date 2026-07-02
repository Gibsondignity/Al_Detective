# DEFENSE_DEMO_GUIDE

## Goal
Use this guide to present the system clearly during final undergraduate project defense.

## Demo Flow
1. Start server

```bash
python3 manage.py runserver
```

2. Log in
- Open `http://127.0.0.1:8000/`
- Sign in with admin/staff account for full demo coverage.

3. Show Dashboard
- Highlight summary cards, active model, system status, and charts.
- Show Defense Demo Checklist (admin view).

4. Show Dataset Files
- Confirm CICIDS2017 files are detected.
- Open one file preview.
- Run label analysis on a sample file.

5. Show Prepared Dataset Summary
- Open dataset preparation workflow and summary page.
- Explain binary mapping: BENIGN -> Normal, others -> Suspicious.

6. Show Trained Models
- Open Train Models page.
- Explain available algorithms and training results.

7. Show Active Model
- Open Model Performance page.
- Point out active model and key metrics (accuracy, precision, recall, F1).

8. Run Single Prediction
- Open Traffic Prediction.
- Click Load Sample Traffic Values.
- Run prediction and explain result and confidence.

9. Upload Batch Prediction CSV
- Open Batch Prediction.
- Upload a valid CSV file.
- Show summary and download output file.

10. Show Detection History
- Open Detection History page.
- Demonstrate filter/search and prediction detail view.

11. Show Reports
- Open Reports & Analytics.
- Explain summary cards, charts, and section tables.
- Demonstrate CSV export buttons.

12. Print Report
- Open printable report from Reports page.
- Click Print Report and show Save as PDF option.

13. Explain Limitations and Future Work
- Dataset-based system only
- No live packet capture
- No automatic blocking
- Future scope: live traffic ingestion and response automation

## Presentation Tips
- Use real records in the database, not manual fabricated values.
- Keep transitions simple: Dashboard -> Data -> Model -> Prediction -> History -> Reports.
- Keep a sample CSV file ready before the session.

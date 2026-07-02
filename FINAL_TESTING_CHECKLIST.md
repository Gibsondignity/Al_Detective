# FINAL_TESTING_CHECKLIST

Use this checklist before submission and defense.

## Authentication
- [ ] Login works
- [ ] Logout works
- [ ] Protected pages redirect correctly for unauthenticated users
- [ ] Admin-only pages are restricted to staff/admin users

## Dataset
- [ ] Dataset folder is detected
- [ ] CSV files are listed
- [ ] Dataset preview works
- [ ] Dataset preparation works
- [ ] Prepared dataset summary displays correctly

## Model Training
- [ ] Train all models action works
- [ ] Metrics are saved to database
- [ ] Active model is selected automatically
- [ ] Model artifacts are saved in media/models

## Prediction
- [ ] Single prediction works
- [ ] Batch prediction works
- [ ] Prediction records are saved
- [ ] Detection history is updated
- [ ] Batch output download works

## Reports
- [ ] Reports filters work
- [ ] Charts display without errors
- [ ] Tables display real values
- [ ] CSV exports work
- [ ] Print report view works
- [ ] Print / Save as PDF works

## UI
- [ ] Sidebar navigation works
- [ ] Mobile responsiveness checked
- [ ] Empty states display correctly
- [ ] Friendly messages appear for success/warning/error
- [ ] No raw traceback shown to user during normal usage

## Final Commands
Run and confirm success:

```bash
python3 manage.py check
python3 manage.py makemigrations
python3 manage.py migrate
```

Optional when preparing deployable static assets:

```bash
python3 manage.py collectstatic --noinput
```

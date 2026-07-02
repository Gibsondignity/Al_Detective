import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from django.conf import settings
from django.utils import timezone

from detector.models import DetectionHistory, MLModel, PredictionResult, SystemSetting
from detector.services.feature_schema import PREDICTION_FIELD_META


MAX_BATCH_FILE_SIZE_BYTES = 20 * 1024 * 1024
CHUNK_SIZE = 2000


def _model_media_path(relative_path):
    return Path(settings.MEDIA_ROOT) / relative_path


def get_active_model_record():
    return MLModel.objects.filter(is_active=True, status='trained').first()


def load_active_model():
    model_record = get_active_model_record()
    if not model_record:
        raise ValueError('No active trained model found. Train and activate a model first.')

    if not model_record.model_file:
        raise ValueError('Active model file is not configured. Retrain models and try again.')

    model_path = _model_media_path(model_record.model_file.name)
    if not model_path.exists():
        raise ValueError('Active model file is missing from storage. Retrain models and try again.')

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise ValueError('Active model could not be loaded. Please retrain models.') from exc

    return model_record, model


def load_required_preprocessor(model_record):
    models_dir = Path(settings.MEDIA_ROOT) / 'models'

    if model_record.algorithm.lower().startswith('logistic'):
        preferred = models_dir / 'preprocessor_scaled.joblib'
        fallback = models_dir / 'preprocessor.joblib'
    else:
        preferred = models_dir / 'preprocessor.joblib'
        fallback = models_dir / 'preprocessor_scaled.joblib'

    candidate = preferred if preferred.exists() else fallback
    if not candidate.exists():
        raise ValueError('Required preprocessor file is missing. Retrain models to regenerate preprocessors.')

    try:
        return joblib.load(candidate)
    except Exception as exc:
        raise ValueError('Preprocessor could not be loaded. Retrain models and try again.') from exc


def _expected_feature_columns(preprocessor):
    try:
        setting = SystemSetting.objects.get(key='model_feature_columns')
        cols = json.loads(setting.value)
        if isinstance(cols, list) and cols:
            return cols
    except (SystemSetting.DoesNotExist, json.JSONDecodeError):
        pass

    if hasattr(preprocessor, 'feature_names_in_'):
        return list(preprocessor.feature_names_in_)

    return [field['column'] for field in PREDICTION_FIELD_META]


def _raw_to_model_label(raw_label):
    if raw_label in [1, '1', 'Suspicious', 'Suspicious / Attack']:
        return 'Suspicious'
    return 'Normal'


def format_prediction_label(raw_label):
    model_label = _raw_to_model_label(raw_label)
    return 'Suspicious / Attack' if model_label == 'Suspicious' else 'Normal Traffic'


def get_prediction_confidence(model, processed_input):
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(processed_input)
        if probabilities is not None and len(probabilities) > 0:
            return float(np.max(probabilities, axis=1)[0] * 100)
    return None


def save_prediction_result(user, model_record, input_summary, predicted_label, confidence_score):
    return PredictionResult.objects.create(
        user=user,
        model=model_record,
        input_summary=input_summary,
        predicted_label=predicted_label,
        confidence_score=confidence_score if confidence_score is not None else 0.0,
    )


def create_detection_history(user, prediction, action):
    return DetectionHistory.objects.create(
        user=user,
        prediction=prediction,
        action=action,
    )


def prepare_single_input(input_data):
    row = {}
    for field in PREDICTION_FIELD_META:
        raw_value = input_data.get(field['name'])
        if raw_value in [None, '']:
            raise ValueError(f"{field['label']} is required.")
        try:
            row[field['column']] = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"{field['label']} must be numeric.") from exc
    return pd.DataFrame([row])


def _align_features(df, expected_columns):
    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise ValueError('Input does not match model features. Missing columns: ' + ', '.join(missing[:8]))
    return df[expected_columns]


def predict_single_traffic(input_data, user):
    model_record, model = load_active_model()
    preprocessor = load_required_preprocessor(model_record)
    expected_columns = _expected_feature_columns(preprocessor)

    input_df = prepare_single_input(input_data)
    aligned_df = _align_features(input_df, expected_columns)
    aligned_df = aligned_df.replace([np.inf, -np.inf], np.nan)

    try:
        processed = preprocessor.transform(aligned_df)
        raw_pred = model.predict(processed)[0]
        confidence = get_prediction_confidence(model, processed)
    except Exception as exc:
        raise ValueError('Prediction failed for the submitted input. Verify values and try again.') from exc

    model_label = _raw_to_model_label(raw_pred)

    summary = json.dumps(
        {
            'mode': 'single',
            'features': input_data,
            'predicted_label': model_label,
            'timestamp': timezone.now().isoformat(),
        }
    )

    prediction = save_prediction_result(
        user=user,
        model_record=model_record,
        input_summary=summary,
        predicted_label=model_label,
        confidence_score=confidence,
    )

    create_detection_history(
        user=user,
        prediction=prediction,
        action=f'Single prediction completed with {model_record.name}',
    )

    return {
        'prediction': prediction,
        'display_label': format_prediction_label(model_label),
        'model_label': model_label,
        'confidence': confidence,
        'model_record': model_record,
    }


def _save_batch_output(batch_df):
    output_dir = Path(settings.MEDIA_ROOT) / 'predictions'
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"batch_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    output_path = output_dir / filename
    batch_df.to_csv(output_path, index=False)
    return output_path


def predict_batch_csv(file, user):
    if not file:
        raise ValueError('Please upload a CSV file for batch prediction.')

    if not file.name.lower().endswith('.csv'):
        raise ValueError('Only CSV files are allowed for batch prediction.')

    if file.size > MAX_BATCH_FILE_SIZE_BYTES:
        raise ValueError('Uploaded CSV is too large. Use a file smaller than 20 MB.')

    model_record, model = load_active_model()
    preprocessor = load_required_preprocessor(model_record)
    expected_columns = _expected_feature_columns(preprocessor)

    chunks = []
    total_rows = 0
    normal_count = 0
    suspicious_count = 0
    confidence_sum = 0.0
    confidence_count = 0

    try:
        for chunk in pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if chunk.empty:
                continue

            total_rows += len(chunk)
            aligned = _align_features(chunk, expected_columns)
            aligned = aligned.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)

            processed = preprocessor.transform(aligned)
            raw_predictions = model.predict(processed)

            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(processed)
                confidences = np.max(probabilities, axis=1) * 100
            else:
                confidences = np.array([np.nan] * len(raw_predictions))

            labels = [_raw_to_model_label(pred) for pred in raw_predictions]

            normal_count += labels.count('Normal')
            suspicious_count += labels.count('Suspicious')

            for conf in confidences:
                if not np.isnan(conf):
                    confidence_sum += float(conf)
                    confidence_count += 1

            chunk_result = chunk.copy()
            chunk_result['predicted_label'] = ['Suspicious / Attack' if label == 'Suspicious' else 'Normal' for label in labels]
            chunk_result['confidence_score'] = [round(float(c), 2) if not np.isnan(c) else '' for c in confidences]
            chunk_result['prediction_date'] = timezone.now().isoformat()
            chunks.append(chunk_result)
    except ValueError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise ValueError('Uploaded CSV is empty.') from exc
    except Exception as exc:
        raise ValueError('Batch prediction failed. Verify the CSV format and required numeric columns.') from exc

    if total_rows == 0:
        raise ValueError('No records were found in the uploaded CSV file.')

    output_df = pd.concat(chunks, ignore_index=True)
    output_path = _save_batch_output(output_df)

    dominant_label = 'Suspicious' if suspicious_count > normal_count else 'Normal'
    average_conf = (confidence_sum / confidence_count) if confidence_count > 0 else None

    summary_payload = {
        'mode': 'batch',
        'input_filename': file.name,
        'output_filename': output_path.name,
        'output_path': str(output_path),
        'rows': int(total_rows),
        'normal_count': int(normal_count),
        'suspicious_count': int(suspicious_count),
    }

    prediction = save_prediction_result(
        user=user,
        model_record=model_record,
        input_summary=json.dumps(summary_payload),
        predicted_label=dominant_label,
        confidence_score=average_conf,
    )

    create_detection_history(
        user=user,
        prediction=prediction,
        action=f"Batch prediction completed: {total_rows} rows ({normal_count} normal, {suspicious_count} suspicious)",
    )

    return {
        'prediction': prediction,
        'model_record': model_record,
        'summary': summary_payload,
        'preview_rows': output_df.head(20).fillna('').to_dict(orient='records'),
        'preview_columns': list(output_df.columns),
        'download_filename': output_path.name,
    }

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from django.conf import settings
from django.utils import timezone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from detector.models import MLModel, ModelPerformance, SystemSetting
from detector.services.feature_schema import PREDICTION_FEATURES


MODEL_DEFINITIONS = [
    {'name': 'Decision Tree', 'algorithm': 'DecisionTree'},
    {'name': 'Random Forest', 'algorithm': 'RandomForest'},
    {'name': 'Logistic Regression', 'algorithm': 'LogisticRegression'},
]


def _prepared_dataset_path():
    return Path(settings.MEDIA_ROOT) / 'prepared' / 'prepared_dataset.csv'


def _models_folder_path():
    return Path(settings.MEDIA_ROOT) / 'models'


def load_prepared_dataset():
    file_path = _prepared_dataset_path()
    if not file_path.exists():
        raise ValueError('Prepared dataset file is missing. Prepare the dataset first.')

    try:
        df = pd.read_csv(file_path, low_memory=False)
    except Exception as exc:
        raise ValueError('Prepared dataset could not be loaded. Please prepare it again.') from exc

    if df.empty:
        raise ValueError('Prepared dataset is empty. Please regenerate the prepared dataset.')

    df.columns = [str(col).strip() for col in df.columns]
    return df


def prepare_features_and_labels(df):
    label_col = 'BinaryLabel'
    if label_col not in df.columns:
        raise ValueError('Prepared dataset does not contain BinaryLabel.')

    # Normalize target labels and keep only valid classes.
    labels = df[label_col].astype(str).str.strip()
    valid_mask = labels.isin(['Normal', 'Suspicious'])
    df = df[valid_mask].copy()
    labels = labels[valid_mask]

    if len(df) < 50:
        raise ValueError('Dataset is too small for training. Increase prepared dataset sample size.')

    y = labels.map({'Normal': 0, 'Suspicious': 1}).astype(int)

    X = df.drop(columns=[label_col], errors='ignore')
    X = X.replace([np.inf, -np.inf], np.nan)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError('No numeric features found in prepared dataset for model training.')

    preferred_numeric = [feature for feature in PREDICTION_FEATURES if feature in numeric_cols]
    selected_cols = preferred_numeric if len(preferred_numeric) >= 8 else numeric_cols
    X = X[selected_cols]

    return X, y, selected_cols


def split_dataset(X, y, test_size=0.2, random_state=42):
    if len(np.unique(y)) < 2:
        raise ValueError('Dataset must contain both Normal and Suspicious labels to train models.')

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessing_pipeline(scale=False):
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale:
        steps.append(('scaler', StandardScaler()))

    numeric_pipeline = Pipeline(steps=steps)
    return ColumnTransformer(transformers=[('num', numeric_pipeline, slice(0, None))])


def train_decision_tree(X_train, y_train):
    model = DecisionTreeClassifier(
        max_depth=12,
        min_samples_split=20,
        min_samples_leaf=8,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=14,
        min_samples_split=12,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(max_iter=1500, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    metrics = {
        'accuracy': float(accuracy_score(y_test, predictions)),
        'precision': float(precision_score(y_test, predictions, zero_division=0)),
        'recall': float(recall_score(y_test, predictions, zero_division=0)),
        'f1_score': float(f1_score(y_test, predictions, zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, predictions).tolist(),
        'classification_report': classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }
    return metrics


def save_trained_model(model, filename):
    models_dir = _models_folder_path()
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / filename
    joblib.dump(model, target)
    return target


def save_preprocessor(preprocessor):
    return save_trained_model(preprocessor, 'preprocessor.joblib')


def _save_label_mapping():
    mapping = {'Normal': 0, 'Suspicious': 1}
    models_dir = _models_folder_path()
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / 'label_encoder.joblib'
    joblib.dump(mapping, target)
    return target


def _persist_model_result(model_meta, metrics, model_file_path):
    model_obj, _ = MLModel.objects.get_or_create(
        name=model_meta['name'],
        defaults={'algorithm': model_meta['algorithm']},
    )

    model_obj.algorithm = model_meta['algorithm']
    model_obj.model_file.name = str(model_file_path.relative_to(settings.MEDIA_ROOT))
    model_obj.status = 'trained'
    model_obj.trained_at = timezone.now()
    model_obj.save()

    ModelPerformance.objects.create(
        model=model_obj,
        accuracy=metrics['accuracy'],
        precision=metrics['precision'],
        recall=metrics['recall'],
        f1_score=metrics['f1_score'],
        confusion_matrix=json.dumps(metrics['confusion_matrix']),
    )

    return model_obj


def _mark_model_failed(model_meta):
    model_obj, _ = MLModel.objects.get_or_create(
        name=model_meta['name'],
        defaults={'algorithm': model_meta['algorithm']},
    )
    model_obj.algorithm = model_meta['algorithm']
    model_obj.status = 'failed'
    model_obj.save(update_fields=['algorithm', 'status'])
    return model_obj


def select_best_model(results):
    if not results:
        return None

    best = max(results, key=lambda item: item['metrics']['f1_score'])
    MLModel.objects.update(is_active=False)
    best['model_obj'].is_active = True
    best['model_obj'].save(update_fields=['is_active'])

    return best


def train_all_models():
    df = load_prepared_dataset()
    X, y, selected_columns = prepare_features_and_labels(df)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    preprocessor_no_scale = build_preprocessing_pipeline(scale=False)
    preprocessor_scaled = build_preprocessing_pipeline(scale=True)

    X_train_ns = preprocessor_no_scale.fit_transform(X_train)
    X_test_ns = preprocessor_no_scale.transform(X_test)

    X_train_s = preprocessor_scaled.fit_transform(X_train)
    X_test_s = preprocessor_scaled.transform(X_test)

    results = []
    errors = []

    # Decision Tree
    try:
        dt_model = train_decision_tree(X_train_ns, y_train)
        dt_metrics = evaluate_model(dt_model, X_test_ns, y_test)
        dt_path = save_trained_model(dt_model, 'decision_tree_model.joblib')
        dt_obj = _persist_model_result(MODEL_DEFINITIONS[0], dt_metrics, dt_path)
        results.append({'model_obj': dt_obj, 'metrics': dt_metrics, 'model_file': str(dt_path), 'name': 'Decision Tree'})
    except Exception as exc:
        _mark_model_failed(MODEL_DEFINITIONS[0])
        errors.append(f'Decision Tree failed: {exc}')

    # Random Forest
    try:
        rf_model = train_random_forest(X_train_ns, y_train)
        rf_metrics = evaluate_model(rf_model, X_test_ns, y_test)
        rf_path = save_trained_model(rf_model, 'random_forest_model.joblib')
        rf_obj = _persist_model_result(MODEL_DEFINITIONS[1], rf_metrics, rf_path)
        results.append({'model_obj': rf_obj, 'metrics': rf_metrics, 'model_file': str(rf_path), 'name': 'Random Forest'})
    except Exception as exc:
        _mark_model_failed(MODEL_DEFINITIONS[1])
        errors.append(f'Random Forest failed: {exc}')

    # Logistic Regression with scaling
    try:
        lr_model = train_logistic_regression(X_train_s, y_train)
        lr_metrics = evaluate_model(lr_model, X_test_s, y_test)
        lr_path = save_trained_model(lr_model, 'logistic_regression_model.joblib')
        lr_obj = _persist_model_result(MODEL_DEFINITIONS[2], lr_metrics, lr_path)
        results.append({'model_obj': lr_obj, 'metrics': lr_metrics, 'model_file': str(lr_path), 'name': 'Logistic Regression'})
    except Exception as exc:
        _mark_model_failed(MODEL_DEFINITIONS[2])
        errors.append(f'Logistic Regression failed: {exc}')

    # Save preprocessors and label mapping for future prediction workflows.
    save_trained_model(preprocessor_no_scale, 'preprocessor.joblib')
    save_trained_model(preprocessor_scaled, 'preprocessor_scaled.joblib')
    _save_label_mapping()

    if not results:
        raise ValueError('All model training attempts failed. Please inspect the prepared dataset and retry.')

    best = select_best_model(results)

    training_summary = {
        'trained_at': timezone.now().isoformat(),
        'models': [
            {
                'name': row['name'],
                'accuracy': row['metrics']['accuracy'],
                'precision': row['metrics']['precision'],
                'recall': row['metrics']['recall'],
                'f1_score': row['metrics']['f1_score'],
                'model_file': row['model_file'],
            }
            for row in results
        ],
        'best_model': best['name'] if best else None,
    }

    SystemSetting.objects.update_or_create(
        key='training_summary',
        defaults={'value': json.dumps(training_summary)},
    )

    SystemSetting.objects.update_or_create(
        key='model_feature_columns',
        defaults={'value': json.dumps(selected_columns)},
    )

    return {
        'success': True,
        'results': results,
        'best_model': best,
        'summary': training_summary,
        'errors': errors,
    }

import json
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.utils import timezone

from detector.models import DatasetFile, SystemSetting


NON_FEATURE_COLUMNS = {
    'flow id',
    'source ip',
    'destination ip',
    'timestamp',
    'src ip',
    'dst ip',
}


def get_dataset_folder_path():
    return Path(settings.BASE_DIR) / 'MachineLearningCVE'


def clean_column_names(df):
    df.columns = [str(col).strip() for col in df.columns]
    return df


def safe_read_csv_sample(file_path, nrows=1000):
    encodings = ['utf-8', 'latin1', 'cp1252']
    for encoding in encodings:
        try:
            df = pd.read_csv(
                file_path,
                nrows=nrows,
                encoding=encoding,
                on_bad_lines='skip',
                low_memory=False,
            )
            return clean_column_names(df)
        except UnicodeDecodeError:
            continue
        except Exception:
            continue
    return pd.DataFrame()


def _estimate_csv_rows(file_path):
    try:
        with open(file_path, 'rb') as handle:
            lines = sum(chunk.count(b'\n') for chunk in iter(lambda: handle.read(1024 * 1024), b''))
        return max(lines - 1, 0)
    except Exception:
        return 0


def _resolve_csv_path(file_name):
    dataset_folder = get_dataset_folder_path()
    file_path = dataset_folder / file_name
    if not dataset_folder.exists() or not file_path.exists() or file_path.suffix.lower() != '.csv':
        return None
    return file_path


def _find_label_column(columns):
    for col in columns:
        if str(col).strip().lower() == 'label':
            return col
    return None


def scan_dataset_files():
    dataset_folder = get_dataset_folder_path()
    scan_time = timezone.now()
    file_rows = []

    if not dataset_folder.exists() or not dataset_folder.is_dir():
        return {
            'dataset_folder': dataset_folder,
            'dataset_folder_exists': False,
            'files': [],
        }

    for csv_path in sorted(dataset_folder.glob('*.csv')):
        file_size = csv_path.stat().st_size
        estimated_records = _estimate_csv_rows(csv_path)
        existing = DatasetFile.objects.filter(name=csv_path.name).first()

        status_value = existing.status if existing else 'ready'
        benign_records = existing.benign_records if existing else 0
        attack_records = existing.attack_records if existing else 0
        total_records = existing.total_records if existing and existing.total_records > 0 else estimated_records

        dataset_obj, created = DatasetFile.objects.update_or_create(
            name=csv_path.name,
            defaults={
                'file_path': str(csv_path),
                'file_size': file_size,
                'total_records': total_records,
                'benign_records': benign_records,
                'attack_records': attack_records,
                'status': status_value,
                'last_scanned_at': scan_time,
            },
        )

        file_rows.append(
            {
                'name': dataset_obj.name,
                'file_size': dataset_obj.file_size,
                'size_mb': round(dataset_obj.file_size / (1024 * 1024), 2),
                'total_records': dataset_obj.total_records,
                'benign_records': dataset_obj.benign_records,
                'attack_records': dataset_obj.attack_records,
                'status': dataset_obj.status,
                'last_scanned_at': dataset_obj.last_scanned_at,
                'is_analyzed': dataset_obj.status in {'analyzed', 'processed'} or dataset_obj.benign_records > 0 or dataset_obj.attack_records > 0,
                'is_new': created,
            }
        )

    return {
        'dataset_folder': dataset_folder,
        'dataset_folder_exists': True,
        'files': file_rows,
    }


def preview_csv_file(file_name, nrows=20):
    file_path = _resolve_csv_path(file_name)
    if not file_path:
        return {'success': False, 'message': 'Dataset file was not found.'}

    df = safe_read_csv_sample(file_path, nrows=nrows)
    if df.empty:
        return {
            'success': False,
            'message': 'Could not preview this file due to formatting or encoding issues.',
        }

    return {
        'success': True,
        'file_name': file_path.name,
        'file_size': file_path.stat().st_size,
        'columns': list(df.columns),
        'column_count': len(df.columns),
        'rows': df.fillna('').to_dict(orient='records'),
    }


def analyze_csv_labels(file_name):
    file_path = _resolve_csv_path(file_name)
    if not file_path:
        return {'success': False, 'message': 'Dataset file was not found.'}

    label_distribution = {}
    total_records = 0
    benign_records = 0
    attack_records = 0
    processed_any = False
    label_detected = False

    encodings = ['utf-8', 'latin1', 'cp1252']
    for encoding in encodings:
        try:
            for chunk in pd.read_csv(
                file_path,
                chunksize=50000,
                encoding=encoding,
                on_bad_lines='skip',
                low_memory=False,
            ):
                processed_any = True
                chunk = clean_column_names(chunk)
                label_col = _find_label_column(chunk.columns)
                if not label_col:
                    continue
                label_detected = True

                labels = chunk[label_col].astype(str).str.strip()
                labels = labels[labels != '']
                if labels.empty:
                    continue

                total_records += len(labels)
                chunk_counts = labels.value_counts()
                for label, count in chunk_counts.items():
                    label_distribution[label] = label_distribution.get(label, 0) + int(count)

            break
        except UnicodeDecodeError:
            continue
        except Exception:
            continue

    if not processed_any:
        return {'success': False, 'message': 'The file could not be analyzed safely.'}

    if not label_detected:
        return {
            'success': False,
            'message': 'No valid Label column was found in this file after normalization.',
        }

    for label, count in label_distribution.items():
        if str(label).upper() == 'BENIGN':
            benign_records += count
        else:
            attack_records += count

    attack_types = sorted([label for label in label_distribution if str(label).upper() != 'BENIGN'])

    dataset_obj, _ = DatasetFile.objects.update_or_create(
        name=file_path.name,
        defaults={
            'file_path': str(file_path),
            'file_size': file_path.stat().st_size,
            'total_records': total_records,
            'benign_records': benign_records,
            'attack_records': attack_records,
            'status': 'analyzed',
            'last_scanned_at': timezone.now(),
        },
    )

    return {
        'success': True,
        'file_name': file_path.name,
        'total_records': total_records,
        'benign_records': benign_records,
        'attack_records': attack_records,
        'attack_types': attack_types,
        'label_distribution': label_distribution,
        'last_scanned_at': dataset_obj.last_scanned_at,
    }


def _clean_for_preparation(df):
    df = clean_column_names(df)
    label_col = _find_label_column(df.columns)
    if not label_col:
        return pd.DataFrame()

    label_series = df[label_col].astype(str).str.strip()
    valid_mask = label_series != ''
    df = df[valid_mask].copy()
    if df.empty:
        return pd.DataFrame()

    df['BinaryLabel'] = label_series[valid_mask].apply(
        lambda value: 'Normal' if value.upper() == 'BENIGN' else 'Suspicious'
    )

    drop_cols = [col for col in df.columns if str(col).strip().lower() in NON_FEATURE_COLUMNS]
    if drop_cols:
        df = df.drop(columns=drop_cols, errors='ignore')

    numeric_cols = list(df.select_dtypes(include=['number']).columns)
    keep_cols = numeric_cols + ['BinaryLabel']
    df = df[keep_cols]

    return df


def prepare_dataset(selected_files, max_rows_per_file=5000):
    dataset_folder = get_dataset_folder_path()
    if not dataset_folder.exists():
        return {'success': False, 'message': 'Dataset folder is not available.'}

    valid_paths = []
    for file_name in selected_files:
        file_path = _resolve_csv_path(file_name)
        if file_path:
            valid_paths.append(file_path)

    if not valid_paths:
        return {'success': False, 'message': 'No valid CSV files were selected.'}

    output_folder = Path(settings.MEDIA_ROOT) / 'prepared'
    output_folder.mkdir(parents=True, exist_ok=True)
    output_file = output_folder / 'prepared_dataset.csv'

    if output_file.exists():
        output_file.unlink()

    total_rows = 0
    normal_count = 0
    suspicious_count = 0
    feature_count = 0
    header_written = False

    for file_path in valid_paths:
        rows_written_for_file = 0

        for encoding in ['utf-8', 'latin1', 'cp1252']:
            try:
                for chunk in pd.read_csv(
                    file_path,
                    chunksize=20000,
                    encoding=encoding,
                    on_bad_lines='skip',
                    low_memory=False,
                ):
                    cleaned_chunk = _clean_for_preparation(chunk)
                    if cleaned_chunk.empty:
                        continue

                    remaining = max_rows_per_file - rows_written_for_file
                    if remaining <= 0:
                        break

                    sampled = cleaned_chunk.head(remaining)
                    if sampled.empty:
                        continue

                    sampled.to_csv(output_file, mode='a', index=False, header=not header_written)
                    header_written = True

                    rows_in_sample = len(sampled)
                    rows_written_for_file += rows_in_sample
                    total_rows += rows_in_sample
                    normal_count += int((sampled['BinaryLabel'] == 'Normal').sum())
                    suspicious_count += int((sampled['BinaryLabel'] == 'Suspicious').sum())
                    feature_count = max(feature_count, max(len(sampled.columns) - 1, 0))

                break
            except UnicodeDecodeError:
                continue
            except Exception:
                break

    if total_rows == 0:
        return {
            'success': False,
            'message': 'No records could be prepared. Verify selected files have a usable Label column.',
        }

    summary = {
        'prepared_file_path': str(output_file),
        'rows': total_rows,
        'features': feature_count,
        'normal_count': normal_count,
        'suspicious_count': suspicious_count,
        'source_files': [path.name for path in valid_paths],
        'prepared_at': timezone.now().isoformat(),
    }

    SystemSetting.objects.update_or_create(
        key='prepared_dataset_summary',
        defaults={'value': json.dumps(summary)},
    )

    DatasetFile.objects.filter(name__in=[path.name for path in valid_paths]).update(status='processed')

    return {'success': True, 'summary': summary}


def get_prepared_dataset_summary():
    try:
        summary_setting = SystemSetting.objects.get(key='prepared_dataset_summary')
        return json.loads(summary_setting.value)
    except (SystemSetting.DoesNotExist, json.JSONDecodeError):
        return None

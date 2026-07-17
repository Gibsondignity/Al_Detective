import json
import csv
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required, user_passes_test
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.db.models.functions import TruncDate
from django.http import FileResponse, Http404, HttpResponse
from django.shortcuts import redirect, render
from django.utils.dateparse import parse_datetime
from django.utils import timezone

from .models import DatasetFile, DetectionHistory, MLModel, ModelPerformance, PredictionResult
from .services.dataset_service import (
	analyze_csv_labels,
	get_dataset_folder_path,
	get_prepared_dataset_summary,
	prepare_dataset,
	preview_csv_file,
	scan_dataset_files,
)
from .services.feature_schema import PREDICTION_FIELD_META
from .services.ml_service import train_all_models
from .services.prediction_service import (
	get_active_model_record,
	predict_batch_csv,
	predict_single_traffic,
)


def home(request):
	return redirect('dashboard')


def _model_artifact_status(active_model):
	model_file_exists = False
	model_file_path = None
	if active_model and active_model.model_file:
		model_file_path = Path(settings.MEDIA_ROOT) / active_model.model_file.name
		model_file_exists = model_file_path.exists()

	preprocessor_standard = Path(settings.MEDIA_ROOT) / 'models' / 'preprocessor.joblib'
	preprocessor_scaled = Path(settings.MEDIA_ROOT) / 'models' / 'preprocessor_scaled.joblib'
	preprocessor_exists = preprocessor_standard.exists() or preprocessor_scaled.exists()

	return {
		'model_file_exists': model_file_exists,
		'model_file_path': str(model_file_path) if model_file_path else '',
		'preprocessor_exists': preprocessor_exists,
		'preprocessor_standard_path': str(preprocessor_standard),
		'preprocessor_scaled_path': str(preprocessor_scaled),
	}


def _build_demo_checklist(*, dataset_count, prepared_available, trained_count, active_model, preprocessor_exists, predictions_count, reports_available):
	return [
		{'label': 'Dataset files detected', 'ready': dataset_count > 0},
		{'label': 'Prepared dataset exists', 'ready': prepared_available},
		{'label': 'Models trained', 'ready': trained_count > 0},
		{'label': 'Active model selected', 'ready': bool(active_model)},
		{'label': 'Prediction module ready', 'ready': bool(active_model and preprocessor_exists)},
		{'label': 'Reports available', 'ready': reports_available},
		{'label': 'Database connected', 'ready': True},
	]


def _sample_prediction_values():
	return {
		'destination_port': 443,
		'flow_duration': 12500,
		'total_fwd_packets': 18,
		'total_backward_packets': 14,
		'total_length_fwd_packets': 1250.5,
		'total_length_bwd_packets': 980.4,
		'fwd_packet_length_max': 180.0,
		'fwd_packet_length_mean': 69.4,
		'bwd_packet_length_max': 164.2,
		'bwd_packet_length_mean': 70.0,
		'flow_bytes_per_s': 1890.0,
		'flow_packets_per_s': 52.8,
		'flow_iat_mean': 230.5,
		'flow_iat_std': 88.1,
		'fwd_iat_total': 3410.7,
		'bwd_iat_total': 2980.3,
		'packet_length_mean': 72.2,
		'packet_length_std': 21.4,
		'average_packet_size': 75.1,
	}


def _get_recent_batch_outputs(user, limit=10):
	predictions_dir = Path(settings.MEDIA_ROOT) / 'predictions'
	if not predictions_dir.exists() or not predictions_dir.is_dir():
		return []

	allowed_filenames = None
	if not user.is_staff:
		allowed_filenames = set()
		user_batch_predictions = PredictionResult.objects.filter(user=user, input_summary__icontains='"mode": "batch"').order_by('-created_at')
		for row in user_batch_predictions:
			try:
				payload = json.loads(row.input_summary)
				filename = payload.get('output_filename')
				if filename:
					allowed_filenames.add(Path(filename).name)
			except (json.JSONDecodeError, TypeError):
				continue

	outputs = []
	for file_path in sorted(predictions_dir.glob('*.csv'), key=lambda item: item.stat().st_mtime, reverse=True):
		filename = file_path.name
		if allowed_filenames is not None and filename not in allowed_filenames:
			continue

		outputs.append(
			{
				'name': filename,
				'modified_at': datetime.fromtimestamp(file_path.stat().st_mtime),
				'size_mb': round(file_path.stat().st_size / (1024 * 1024), 2),
			}
		)

		if len(outputs) >= limit:
			break

	return outputs


@login_required
def dashboard(request):
	total_dataset_files = DatasetFile.objects.count()
	total_models = MLModel.objects.filter(status='trained').count()
	total_predictions = PredictionResult.objects.count()
	normal_predictions = PredictionResult.objects.filter(predicted_label='Normal').count()
	suspicious_count = PredictionResult.objects.filter(predicted_label='Suspicious').count()
	recent_predictions = PredictionResult.objects.select_related('user', 'model').order_by('-created_at')[:8]
	recent_suspicious = PredictionResult.objects.select_related('user', 'model').filter(predicted_label='Suspicious').order_by('-created_at')[:6]
	active_model = MLModel.objects.filter(is_active=True).first()
	latest_performance = ModelPerformance.objects.select_related('model').order_by('-created_at')[:3]
	prepared_summary = _normalized_prepared_summary()
	artifact_status = _model_artifact_status(active_model)
	dataset_folder = get_dataset_folder_path()
	reports_available = PredictionResult.objects.exists() or ModelPerformance.objects.exists()
	demo_checklist = _build_demo_checklist(
		dataset_count=total_dataset_files,
		prepared_available=bool(prepared_summary),
		trained_count=total_models,
		active_model=active_model,
		preprocessor_exists=artifact_status['preprocessor_exists'],
		predictions_count=total_predictions,
		reports_available=reports_available,
	)

	context = {
		'active_page': 'dashboard',
		'page_title': 'Dashboard',
		'total_dataset_files': total_dataset_files,
		'prepared_summary': prepared_summary,
		'total_models': total_models,
		'total_predictions': total_predictions,
		'normal_predictions': normal_predictions,
		'suspicious_count': suspicious_count,
		'recent_predictions': recent_predictions,
		'recent_suspicious': recent_suspicious,
		'active_model': active_model,
		'latest_performance': latest_performance,
		'dataset_folder_exists': dataset_folder.exists(),
		'artifact_status': artifact_status,
		'reports_available': reports_available,
		'demo_checklist': demo_checklist,
	}
	return render(request, 'detector/dashboard.html', context)


@login_required
def dataset_files(request):
	scan_result = scan_dataset_files()

	context = {
		'active_page': 'dataset_files',
		'page_title': 'Dataset Files',
		'dataset_folder': scan_result['dataset_folder'],
		'dataset_folder_exists': scan_result['dataset_folder_exists'],
		'files': scan_result['files'],
		'dataset_count': len(scan_result['files']),
	}
	return render(request, 'detector/dataset_files.html', context)


@login_required
def dataset_preview(request, file_name):
	preview_result = preview_csv_file(file_name=file_name, nrows=20)
	if not preview_result.get('success'):
		messages.error(request, preview_result.get('message', 'Unable to preview this file right now.'))
		return redirect('dataset_files')

	context = {
		'active_page': 'dataset_files',
		'page_title': 'Dataset Preview',
		'preview': preview_result,
	}
	return render(request, 'detector/dataset_preview.html', context)


@login_required
def dataset_analyze_labels(request, file_name):
	analysis_result = analyze_csv_labels(file_name)
	if not analysis_result.get('success'):
		messages.error(request, analysis_result.get('message', 'Unable to analyze labels at this time.'))
		return redirect('dataset_files')

	context = {
		'active_page': 'dataset_files',
		'page_title': 'Label Analysis',
		'analysis': analysis_result,
	}
	return render(request, 'detector/dataset_analysis.html', context)


@login_required
@user_passes_test(lambda user: user.is_staff)
def dataset_prepare(request):
	files = DatasetFile.objects.order_by('name')

	if request.method == 'POST':
		selected_files = request.POST.getlist('selected_files')
		max_rows_raw = request.POST.get('max_rows_per_file', '5000')
		binary_mode = request.POST.get('binary_mode', 'binary')

		if binary_mode != 'binary':
			messages.error(request, 'Only binary classification mode is supported in this phase.')
			return redirect('dataset_prepare')

		try:
			max_rows_per_file = max(100, min(int(max_rows_raw), 100000))
		except ValueError:
			max_rows_per_file = 5000

		prepare_result = prepare_dataset(
			selected_files=selected_files,
			max_rows_per_file=max_rows_per_file,
		)

		if not prepare_result.get('success'):
			messages.error(request, prepare_result.get('message', 'Could not prepare dataset.'))
			return redirect('dataset_prepare')

		messages.success(request, 'Prepared dataset sample created successfully.')
		return redirect('dataset_prepare_summary')

	context = {
		'active_page': 'dataset_files',
		'page_title': 'Prepare Dataset',
		'files': files,
	}
	return render(request, 'detector/dataset_prepare.html', context)


@login_required
@user_passes_test(lambda user: user.is_staff)
def dataset_prepare_summary(request):
	summary = get_prepared_dataset_summary()
	if not summary:
		messages.warning(request, 'No prepared dataset summary found. Prepare a dataset sample first.')
		return redirect('dataset_prepare')

	context = {
		'active_page': 'dataset_files',
		'page_title': 'Prepared Dataset Summary',
		'summary': summary,
	}
	return render(request, 'detector/dataset_prepare_summary.html', context)


def _normalized_prepared_summary():
	summary = get_prepared_dataset_summary()
	if not summary:
		return None

	prepared_at = summary.get('prepared_at')
	if isinstance(prepared_at, str):
		parsed_dt = parse_datetime(prepared_at)
		if parsed_dt:
			summary['prepared_at_dt'] = parsed_dt

	return summary


@login_required
def train_models(request):
	prepared_summary = _normalized_prepared_summary()
	models = list(MLModel.objects.order_by('name'))
	active_model = MLModel.objects.filter(is_active=True).first()
	latest_scores = {model.id: model.performances.order_by('-created_at').first() for model in models}

	if request.method == 'POST':
		if not request.user.is_staff:
			messages.error(request, 'Only admin users can train models.')
			return redirect('train_models')

		try:
			training_result = train_all_models()
			best_name = training_result['best_model']['name'] if training_result.get('best_model') else 'None'
			warnings = training_result.get('errors') or []
			if warnings:
				messages.warning(request, 'Training completed with partial issues on some models.')
			messages.success(request, f'Model training completed successfully. Best model: {best_name}.')
		except ValueError as exc:
			messages.error(request, str(exc))
			return redirect('train_models')
		except Exception:
			messages.error(request, 'Training failed due to an unexpected system error. Please retry.')
			return redirect('train_models')

		return redirect('model_performance')

	context = {
		'active_page': 'train_models',
		'page_title': 'Train Models',
		'prepared_summary': prepared_summary,
		'models': models,
		'active_model': active_model,
		'latest_scores': latest_scores,
	}
	return render(request, 'detector/train_models.html', context)


@login_required
def model_performance(request):
	model_rows = []
	models = MLModel.objects.order_by('name')

	for model in models:
		perf = model.performances.order_by('-created_at').first()
		model_rows.append({'model': model, 'performance': perf})

	active_model = MLModel.objects.filter(is_active=True).first()
	selected_model_id = request.GET.get('model_id')
	selected_performance = None

	if selected_model_id:
		selected_model = MLModel.objects.filter(id=selected_model_id).first()
		if selected_model:
			selected_performance = selected_model.performances.order_by('-created_at').first()

	if not selected_performance and active_model:
		selected_performance = active_model.performances.order_by('-created_at').first()

	chart_labels = []
	accuracy_values = []
	precision_values = []
	recall_values = []
	f1_values = []

	for row in model_rows:
		if row['performance']:
			chart_labels.append(row['model'].name)
			accuracy_values.append(round(row['performance'].accuracy * 100, 2))
			precision_values.append(round(row['performance'].precision * 100, 2))
			recall_values.append(round(row['performance'].recall * 100, 2))
			f1_values.append(round(row['performance'].f1_score * 100, 2))

	context = {
		'active_page': 'model_performance',
		'page_title': 'Model Performance',
		'model_rows': model_rows,
		'active_model': active_model,
		'selected_performance': selected_performance,
		'chart_labels': chart_labels,
		'accuracy_values': accuracy_values,
		'precision_values': precision_values,
		'recall_values': recall_values,
		'f1_values': f1_values,
	}
	return render(request, 'detector/model_performance.html', context)


@login_required
def traffic_prediction(request):
	active_model = get_active_model_record()
	result = None
	recent_predictions = PredictionResult.objects.select_related('model').filter(user=request.user).order_by('-created_at')[:8]

	if request.method == 'POST':
		try:
			result = predict_single_traffic(request.POST, request.user)
			messages.success(request, 'Prediction completed successfully.')
		except ValueError as exc:
			messages.error(request, str(exc))
		except Exception:
			messages.error(request, 'Prediction failed due to a system error. Please try again.')

	context = {
		'active_page': 'traffic_prediction',
		'page_title': 'Traffic Prediction',
		'active_model': active_model,
		'form_fields': PREDICTION_FIELD_META,
		'sample_values': _sample_prediction_values(),
		'result': result,
		'recent_predictions': recent_predictions,
	}
	return render(request, 'detector/traffic_prediction.html', context)


@login_required
def batch_prediction(request):
	active_model = get_active_model_record()
	batch_result = None
	recent_batch_outputs = _get_recent_batch_outputs(request.user)

	if request.method == 'POST':
		file = request.FILES.get('batch_file')
		try:
			batch_result = predict_batch_csv(file=file, user=request.user)
			messages.success(request, 'Batch prediction completed successfully.')
		except ValueError as exc:
			messages.error(request, str(exc))
		except Exception:
			messages.error(request, 'Batch prediction failed due to a system error. Please try again.')

	context = {
		'active_page': 'batch_prediction',
		'page_title': 'Batch Prediction',
		'active_model': active_model,
		'batch_result': batch_result,
		'recent_batch_outputs': recent_batch_outputs,
	}
	return render(request, 'detector/batch_prediction.html', context)


@login_required
def detection_history(request):
	predictions = PredictionResult.objects.select_related('user', 'model').order_by('-created_at')

	if not request.user.is_staff:
		predictions = predictions.filter(user=request.user)

	label_filter = request.GET.get('label', '')
	model_filter = request.GET.get('model', '')
	date_filter = request.GET.get('date', '')
	user_filter = request.GET.get('user', '')
	search_query = request.GET.get('q', '').strip()

	if label_filter in ['Normal', 'Suspicious']:
		predictions = predictions.filter(predicted_label=label_filter)

	if model_filter:
		predictions = predictions.filter(model_id=model_filter)

	if date_filter:
		try:
			date_value = datetime.strptime(date_filter, '%Y-%m-%d').date()
			predictions = predictions.filter(created_at__date=date_value)
		except ValueError:
			messages.warning(request, 'Invalid date filter format.')

	if request.user.is_staff and user_filter:
		predictions = predictions.filter(user_id=user_filter)

	if search_query:
		predictions = predictions.filter(
			Q(user__username__icontains=search_query)
			| Q(model__name__icontains=search_query)
			| Q(input_summary__icontains=search_query)
		)

	paginator = Paginator(predictions, 25)
	page_obj = paginator.get_page(request.GET.get('page'))
	predictions = list(page_obj.object_list)
	prediction_ids = [item.id for item in predictions]
	history_rows = DetectionHistory.objects.filter(prediction_id__in=prediction_ids).order_by('-created_at')
	history_map = {}
	for entry in history_rows:
		history_map.setdefault(entry.prediction_id, entry)

	rows = []
	for prediction in predictions:
		rows.append(
			{
				'prediction': prediction,
				'history': history_map.get(prediction.id),
			}
		)

	base_queryset = paginator.object_list

	total_predictions = base_queryset.count()
	normal_predictions = base_queryset.filter(predicted_label='Normal').count()
	suspicious_predictions = base_queryset.filter(predicted_label='Suspicious').count()
	last_prediction = base_queryset.order_by('-created_at').first()

	trend_queryset = base_queryset.annotate(day=TruncDate('created_at')).values('day').annotate(count=Count('id')).order_by('day')
	trend_labels = [item['day'].strftime('%Y-%m-%d') for item in trend_queryset if item['day']]
	trend_counts = [item['count'] for item in trend_queryset]

	context = {
		'active_page': 'detection_history',
		'page_title': 'Detection History',
		'rows': rows,
		'total_predictions': total_predictions,
		'normal_predictions': normal_predictions,
		'suspicious_predictions': suspicious_predictions,
		'last_prediction': last_prediction,
		'label_filter': label_filter,
		'model_filter': model_filter,
		'date_filter': date_filter,
		'user_filter': user_filter,
		'search_query': search_query,
		'page_obj': page_obj,
		'models': MLModel.objects.order_by('name'),
		'users': PredictionResult.objects.values('user__id', 'user__username').distinct().order_by('user__username') if request.user.is_staff else [],
		'trend_labels': trend_labels,
		'trend_counts': trend_counts,
	}
	return render(request, 'detector/detection_history.html', context)


@login_required
def prediction_detail(request, prediction_id):
	try:
		prediction = PredictionResult.objects.select_related('user', 'model').get(id=prediction_id)
	except PredictionResult.DoesNotExist as exc:
		raise Http404('Prediction not found.') from exc

	if not request.user.is_staff and prediction.user_id != request.user.id:
		messages.error(request, 'You do not have access to this prediction.')
		return redirect('detection_history')

	history = prediction.history_entries.order_by('-created_at').first()

	context = {
		'active_page': 'detection_history',
		'page_title': 'Prediction Detail',
		'prediction': prediction,
		'history': history,
	}
	return render(request, 'detector/prediction_detail.html', context)


@login_required
def batch_prediction_download(request, file_name):
	file_basename = Path(file_name).name
	file_path = Path('predictions') / file_basename
	abs_path = Path(settings.MEDIA_ROOT) / file_path

	if not abs_path.exists() or abs_path.suffix.lower() != '.csv':
		messages.error(request, 'Requested prediction result file was not found.')
		return redirect('batch_prediction')

	# Ensure users can only download files they generated unless staff.
	if not request.user.is_staff:
		allowed = PredictionResult.objects.filter(
			user=request.user,
			input_summary__icontains=file_basename,
		).exists()
		if not allowed:
			messages.error(request, 'You are not allowed to download this file.')
			return redirect('batch_prediction')

	return FileResponse(open(abs_path, 'rb'), as_attachment=True, filename=file_basename)


@login_required
def reports(request):
	prediction_queryset = PredictionResult.objects.select_related('user', 'model').order_by('-created_at')
	if not request.user.is_staff:
		prediction_queryset = prediction_queryset.filter(user=request.user)

	date_start = request.GET.get('date_start', '').strip()
	date_end = request.GET.get('date_end', '').strip()
	label_filter = request.GET.get('label', '').strip()
	model_filter = request.GET.get('model', '').strip()
	user_filter = request.GET.get('user', '').strip()

	if date_start:
		try:
			start_date = datetime.strptime(date_start, '%Y-%m-%d').date()
			prediction_queryset = prediction_queryset.filter(created_at__date__gte=start_date)
		except ValueError:
			messages.warning(request, 'Invalid start date. Use YYYY-MM-DD format.')

	if date_end:
		try:
			end_date = datetime.strptime(date_end, '%Y-%m-%d').date()
			prediction_queryset = prediction_queryset.filter(created_at__date__lte=end_date)
		except ValueError:
			messages.warning(request, 'Invalid end date. Use YYYY-MM-DD format.')

	if label_filter in ['Normal', 'Suspicious']:
		prediction_queryset = prediction_queryset.filter(predicted_label=label_filter)
	elif label_filter in ['Attack', 'Suspicious / Attack']:
		prediction_queryset = prediction_queryset.filter(predicted_label='Suspicious')

	if model_filter:
		prediction_queryset = prediction_queryset.filter(model_id=model_filter)

	if request.user.is_staff and user_filter:
		prediction_queryset = prediction_queryset.filter(user_id=user_filter)

	predictions = list(prediction_queryset[:500])
	prediction_ids = [item.id for item in predictions]
	history_rows = DetectionHistory.objects.filter(prediction_id__in=prediction_ids).order_by('-created_at')
	history_map = {}
	for entry in history_rows:
		history_map.setdefault(entry.prediction_id, entry)

	rows = []
	for prediction in predictions:
		rows.append(
			{
				'prediction': prediction,
				'history': history_map.get(prediction.id),
			}
		)

	base_queryset = PredictionResult.objects.all()
	if not request.user.is_staff:
		base_queryset = base_queryset.filter(user=request.user)

	if label_filter in ['Normal', 'Suspicious']:
		base_queryset = base_queryset.filter(predicted_label=label_filter)
	elif label_filter in ['Attack', 'Suspicious / Attack']:
		base_queryset = base_queryset.filter(predicted_label='Suspicious')

	if model_filter:
		base_queryset = base_queryset.filter(model_id=model_filter)

	if request.user.is_staff and user_filter:
		base_queryset = base_queryset.filter(user_id=user_filter)

	if date_start:
		try:
			start_date = datetime.strptime(date_start, '%Y-%m-%d').date()
			base_queryset = base_queryset.filter(created_at__date__gte=start_date)
		except ValueError:
			pass

	if date_end:
		try:
			end_date = datetime.strptime(date_end, '%Y-%m-%d').date()
			base_queryset = base_queryset.filter(created_at__date__lte=end_date)
		except ValueError:
			pass

	total_predictions = base_queryset.count()
	normal_predictions = base_queryset.filter(predicted_label='Normal').count()
	suspicious_predictions = base_queryset.filter(predicted_label='Suspicious').count()
	latest_prediction = base_queryset.order_by('-created_at').first()

	trend_queryset = (
		base_queryset.annotate(day=TruncDate('created_at'))
		.values('day')
		.annotate(count=Count('id'))
		.order_by('day')
	)
	trend_labels = [item['day'].strftime('%Y-%m-%d') for item in trend_queryset if item['day']]
	trend_counts = [item['count'] for item in trend_queryset]

	suspicious_trend_queryset = (
		base_queryset.filter(predicted_label='Suspicious')
		.annotate(day=TruncDate('created_at'))
		.values('day')
		.annotate(count=Count('id'))
		.order_by('day')
	)
	suspicious_trend_labels = [item['day'].strftime('%Y-%m-%d') for item in suspicious_trend_queryset if item['day']]
	suspicious_trend_counts = [item['count'] for item in suspicious_trend_queryset]

	all_models = MLModel.objects.order_by('name')
	model_rows = []
	for model in all_models:
		latest_perf = model.performances.order_by('-created_at').first()
		model_rows.append({'model': model, 'performance': latest_perf})

	best_model_row = None
	for row in model_rows:
		perf = row['performance']
		if not perf:
			continue
		if not best_model_row or perf.f1_score > best_model_row['performance'].f1_score:
			best_model_row = row

	active_model = MLModel.objects.filter(is_active=True).first()
	trained_model_count = MLModel.objects.filter(status='trained').count()
	total_dataset_files = DatasetFile.objects.count()
	processed_dataset_files = DatasetFile.objects.filter(status='processed').count()
	total_detections = DetectionHistory.objects.count() if request.user.is_staff else DetectionHistory.objects.filter(user=request.user).count()

	prepared_summary = _normalized_prepared_summary()
	dataset_files = DatasetFile.objects.order_by('name')

	performance_rows = ModelPerformance.objects.select_related('model').order_by('-created_at')
	performance_by_model = {}
	for perf in performance_rows:
		if perf.model_id not in performance_by_model:
			performance_by_model[perf.model_id] = perf

	chart_labels = []
	accuracy_values = []
	precision_values = []
	recall_values = []
	f1_values = []

	for model in all_models:
		perf = performance_by_model.get(model.id)
		if perf:
			chart_labels.append(model.name)
			accuracy_values.append(round(perf.accuracy * 100, 2))
			precision_values.append(round(perf.precision * 100, 2))
			recall_values.append(round(perf.recall * 100, 2))
			f1_values.append(round(perf.f1_score * 100, 2))

	recent_predictions = predictions[:12]
	recent_suspicious = [row for row in rows if row['prediction'].predicted_label == 'Suspicious'][:12]

	context = {
		'active_page': 'reports',
		'page_title': 'Reports and Analytics',
		'date_start': date_start,
		'date_end': date_end,
		'label_filter': label_filter,
		'model_filter': model_filter,
		'user_filter': user_filter,
		'total_dataset_files': total_dataset_files,
		'processed_dataset_files': processed_dataset_files,
		'trained_model_count': trained_model_count,
		'active_model': active_model,
		'total_predictions': total_predictions,
		'suspicious_predictions': suspicious_predictions,
		'normal_predictions': normal_predictions,
		'latest_prediction': latest_prediction,
		'total_detections': total_detections,
		'trend_labels': trend_labels,
		'trend_counts': trend_counts,
		'suspicious_trend_labels': suspicious_trend_labels,
		'suspicious_trend_counts': suspicious_trend_counts,
		'model_rows': model_rows,
		'best_model_row': best_model_row,
		'dataset_files': dataset_files,
		'prepared_summary': prepared_summary,
		'recent_predictions': recent_predictions,
		'recent_suspicious': recent_suspicious,
		'rows': rows,
		'models': all_models,
		'users': PredictionResult.objects.values('user__id', 'user__username').distinct().order_by('user__username') if request.user.is_staff else [],
		'chart_labels': chart_labels,
		'accuracy_values': accuracy_values,
		'precision_values': precision_values,
		'recall_values': recall_values,
		'f1_values': f1_values,
	}
	return render(request, 'detector/reports.html', context)


@login_required
def reports_print(request):
	prediction_queryset = PredictionResult.objects.select_related('user', 'model').order_by('-created_at')
	if not request.user.is_staff:
		prediction_queryset = prediction_queryset.filter(user=request.user)

	recent_predictions = list(prediction_queryset[:20])
	total_predictions = prediction_queryset.count()
	normal_predictions = prediction_queryset.filter(predicted_label='Normal').count()
	suspicious_predictions = prediction_queryset.filter(predicted_label='Suspicious').count()

	all_models = MLModel.objects.order_by('name')
	model_rows = []
	best_model_row = None
	for model in all_models:
		perf = model.performances.order_by('-created_at').first()
		row = {'model': model, 'performance': perf}
		model_rows.append(row)
		if perf and (not best_model_row or perf.f1_score > best_model_row['performance'].f1_score):
			best_model_row = row

	context = {
		'active_page': 'reports',
		'page_title': 'Printable Report',
		'generated_at': timezone.now(),
		'active_model': MLModel.objects.filter(is_active=True).first(),
		'dataset_files': DatasetFile.objects.order_by('name'),
		'prepared_summary': _normalized_prepared_summary(),
		'model_rows': model_rows,
		'best_model_row': best_model_row,
		'total_predictions': total_predictions,
		'normal_predictions': normal_predictions,
		'suspicious_predictions': suspicious_predictions,
		'recent_predictions': recent_predictions,
	}
	return render(request, 'detector/reports_print.html', context)


def _report_prediction_queryset_for_user(request):
	queryset = PredictionResult.objects.select_related('user', 'model').order_by('-created_at')
	if not request.user.is_staff:
		queryset = queryset.filter(user=request.user)
	return queryset


@login_required
def reports_export_predictions(request):
	queryset = _report_prediction_queryset_for_user(request)

	if not queryset.exists():
		messages.warning(request, 'No prediction records available to export.')
		return redirect('reports')

	response = HttpResponse(content_type='text/csv')
	timestamp = timezone.now().strftime('%Y%m%d_%H%M%S')
	response['Content-Disposition'] = f'attachment; filename="prediction_report_{timestamp}.csv"'

	writer = csv.writer(response)
	writer.writerow([
		'Prediction Date',
		'User',
		'Model',
		'Algorithm',
		'Predicted Label',
		'Confidence Score',
		'Input Summary',
	])

	for row in queryset:
		writer.writerow([
			row.created_at.strftime('%Y-%m-%d %H:%M:%S'),
			row.user.username,
			row.model.name if row.model else 'N/A',
			row.model.algorithm if row.model else 'N/A',
			row.predicted_label,
			f'{row.confidence_score:.2f}',
			row.input_summary,
		])

	return response


@login_required
def reports_export_models(request):
	performances = ModelPerformance.objects.select_related('model').order_by('-created_at')

	if not performances.exists():
		messages.warning(request, 'No model performance records available to export.')
		return redirect('reports')

	response = HttpResponse(content_type='text/csv')
	timestamp = timezone.now().strftime('%Y%m%d_%H%M%S')
	response['Content-Disposition'] = f'attachment; filename="model_performance_report_{timestamp}.csv"'

	writer = csv.writer(response)
	writer.writerow([
		'Model Name',
		'Algorithm',
		'Status',
		'Is Active',
		'Trained At',
		'Accuracy',
		'Precision',
		'Recall',
		'F1 Score',
		'Performance Recorded At',
	])

	for perf in performances:
		model = perf.model
		writer.writerow([
			model.name,
			model.algorithm,
			model.status,
			'Yes' if model.is_active else 'No',
			model.trained_at.strftime('%Y-%m-%d %H:%M:%S') if model.trained_at else '-',
			f'{perf.accuracy:.6f}',
			f'{perf.precision:.6f}',
			f'{perf.recall:.6f}',
			f'{perf.f1_score:.6f}',
			perf.created_at.strftime('%Y-%m-%d %H:%M:%S'),
		])

	return response


@login_required
def reports_export_datasets(request):
	datasets = DatasetFile.objects.order_by('name')
	prepared_summary = get_prepared_dataset_summary()

	if not datasets.exists() and not prepared_summary:
		messages.warning(request, 'No dataset records available to export.')
		return redirect('reports')

	response = HttpResponse(content_type='text/csv')
	timestamp = timezone.now().strftime('%Y%m%d_%H%M%S')
	response['Content-Disposition'] = f'attachment; filename="dataset_summary_report_{timestamp}.csv"'

	writer = csv.writer(response)
	writer.writerow([
		'Dataset File',
		'Path',
		'File Size (Bytes)',
		'Total Records',
		'Benign Records',
		'Attack Records',
		'Status',
		'Last Scanned At',
		'Prepared Dataset Path',
		'Prepared Rows',
		'Prepared Feature Count',
		'Prepared Normal Count',
		'Prepared Suspicious Count',
		'Prepared At',
	])

	prepared_path = prepared_summary.get('prepared_file_path') if prepared_summary else ''
	prepared_rows = prepared_summary.get('rows') if prepared_summary else ''
	prepared_features = prepared_summary.get('features') if prepared_summary else ''
	prepared_normal = prepared_summary.get('normal_count') if prepared_summary else ''
	prepared_suspicious = prepared_summary.get('suspicious_count') if prepared_summary else ''
	prepared_at = prepared_summary.get('prepared_at') if prepared_summary else ''

	for dataset in datasets:
		writer.writerow([
			dataset.name,
			dataset.file_path,
			dataset.file_size,
			dataset.total_records,
			dataset.benign_records,
			dataset.attack_records,
			dataset.status,
			dataset.last_scanned_at.strftime('%Y-%m-%d %H:%M:%S') if dataset.last_scanned_at else '-',
			prepared_path,
			prepared_rows,
			prepared_features,
			prepared_normal,
			prepared_suspicious,
			prepared_at,
		])

	if not datasets.exists() and prepared_summary:
		writer.writerow([
			'-',
			'-',
			'-',
			'-',
			'-',
			'-',
			'-',
			'-',
			prepared_path,
			prepared_rows,
			prepared_features,
			prepared_normal,
			prepared_suspicious,
			prepared_at,
		])

	return response


@login_required
@user_passes_test(lambda user: user.is_staff)
def user_management(request):
	if request.method == 'POST':
		action = request.POST.get('action', '').strip()

		if action == 'add':
			username = request.POST.get('username', '').strip()
			email = request.POST.get('email', '').strip()
			first_name = request.POST.get('first_name', '').strip()
			last_name = request.POST.get('last_name', '').strip()
			password = request.POST.get('password', '')
			is_staff = request.POST.get('is_staff') == 'on'
			is_active = request.POST.get('is_active') == 'on'

			if not username or not password:
				messages.error(request, 'Username and password are required to create a user.')
			elif User.objects.filter(username__iexact=username).exists():
				messages.error(request, 'A user with this username already exists.')
			else:
				User.objects.create_user(
					username=username,
					email=email,
					password=password,
					first_name=first_name,
					last_name=last_name,
					is_staff=is_staff,
					is_active=is_active,
				)
				messages.success(request, f'User "{username}" was created successfully.')

		elif action == 'edit':
			user_id = request.POST.get('user_id', '').strip()
			target_user = User.objects.filter(id=user_id).first()

			if not target_user:
				messages.error(request, 'Selected user could not be found.')
			else:
				username = request.POST.get('username', '').strip()
				email = request.POST.get('email', '').strip()
				first_name = request.POST.get('first_name', '').strip()
				last_name = request.POST.get('last_name', '').strip()
				password = request.POST.get('password', '')
				is_staff = request.POST.get('is_staff') == 'on'
				is_active = request.POST.get('is_active') == 'on'

				if not username:
					messages.error(request, 'Username cannot be empty.')
				elif User.objects.exclude(id=target_user.id).filter(username__iexact=username).exists():
					messages.error(request, 'Another user already uses this username.')
				else:
					target_user.username = username
					target_user.email = email
					target_user.first_name = first_name
					target_user.last_name = last_name
					target_user.is_staff = is_staff
					target_user.is_active = is_active
					if password:
						target_user.set_password(password)
					target_user.save()
					messages.success(request, f'User "{target_user.username}" was updated successfully.')

		elif action == 'delete':
			user_id = request.POST.get('user_id', '').strip()
			target_user = User.objects.filter(id=user_id).first()

			if not target_user:
				messages.error(request, 'Selected user could not be found.')
			elif target_user.id == request.user.id:
				messages.error(request, 'You cannot delete your own account while logged in.')
			else:
				deleted_username = target_user.username
				target_user.delete()
				messages.success(request, f'User "{deleted_username}" was deleted successfully.')

		else:
			messages.error(request, 'Unsupported user management action requested.')

		return redirect('user_management')

	users = User.objects.order_by('username')

	context = {
		'active_page': 'user_management',
		'page_title': 'User Management',
		'users': users,
		'total_users': users.count(),
		'staff_users': users.filter(is_staff=True).count(),
		'active_users': users.filter(is_active=True).count(),
	}
	return render(request, 'detector/user_management.html', context)


@login_required
def system_settings(request):
	active_model = MLModel.objects.filter(is_active=True).first()
	prepared_summary = _normalized_prepared_summary()
	total_predictions = PredictionResult.objects.count() if request.user.is_staff else PredictionResult.objects.filter(user=request.user).count()
	latest_prediction = PredictionResult.objects.order_by('-created_at').first() if request.user.is_staff else PredictionResult.objects.filter(user=request.user).order_by('-created_at').first()
	dataset_folder = get_dataset_folder_path()
	artifact_status = _model_artifact_status(active_model)
	trained_model_count = MLModel.objects.filter(status='trained').count()
	reports_available = PredictionResult.objects.exists() or ModelPerformance.objects.exists()
	demo_checklist = _build_demo_checklist(
		dataset_count=DatasetFile.objects.count(),
		prepared_available=bool(prepared_summary),
		trained_count=trained_model_count,
		active_model=active_model,
		preprocessor_exists=artifact_status['preprocessor_exists'],
		predictions_count=total_predictions,
		reports_available=reports_available,
	)

	user_role = 'Admin/Staff' if request.user.is_staff else 'Standard User'

	context = {
		'active_page': 'system_settings',
		'page_title': 'Settings',
		'active_model': active_model,
		'artifact_status': artifact_status,
		'dataset_folder_path': str(dataset_folder),
		'dataset_folder_exists': dataset_folder.exists(),
		'prepared_summary': prepared_summary,
		'trained_model_count': trained_model_count,
		'total_predictions': total_predictions,
		'latest_prediction': latest_prediction,
		'database_status': 'SQLite Connected',
		'prediction_mode': 'Dataset-based intrusion detection',
		'reports_available': reports_available,
		'user_role': user_role,
		'demo_checklist': demo_checklist,
	}
	return render(request, 'detector/system_settings.html', context)

from django.urls import path

from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('dataset-files/', views.dataset_files, name='dataset_files'),
    path('dataset-files/preview/<str:file_name>/', views.dataset_preview, name='dataset_preview'),
    path('dataset-files/analyze/<str:file_name>/', views.dataset_analyze_labels, name='dataset_analyze_labels'),
    path('dataset-files/prepare/', views.dataset_prepare, name='dataset_prepare'),
    path('dataset-files/prepare/summary/', views.dataset_prepare_summary, name='dataset_prepare_summary'),
    path('train-models/', views.train_models, name='train_models'),
    path('model-performance/', views.model_performance, name='model_performance'),
    path('prediction/', views.traffic_prediction, name='prediction'),
    path('traffic-prediction/', views.traffic_prediction, name='traffic_prediction'),
    path('batch-prediction/download/<str:file_name>/', views.batch_prediction_download, name='batch_prediction_download'),
    path('batch-prediction/', views.batch_prediction, name='batch_prediction'),
    path('history/', views.detection_history, name='history'),
    path('history/<int:prediction_id>/', views.prediction_detail, name='prediction_detail'),
    path('detection-history/', views.detection_history, name='detection_history'),
    path('reports/', views.reports, name='reports'),
    path('reports/print/', views.reports_print, name='reports_print'),
    path('reports/export/predictions/', views.reports_export_predictions, name='reports_export_predictions'),
    path('reports/export/models/', views.reports_export_models, name='reports_export_models'),
    path('reports/export/datasets/', views.reports_export_datasets, name='reports_export_datasets'),
    path('user-management/', views.user_management, name='user_management'),
    path('settings/', views.system_settings, name='system_settings'),
]

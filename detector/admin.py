from django.contrib import admin
from .models import (
	DatasetFile,
	DetectionHistory,
	MLModel,
	ModelPerformance,
	PredictionResult,
	SystemSetting,
)


@admin.register(DatasetFile)
class DatasetFileAdmin(admin.ModelAdmin):
	list_display = ('name', 'status', 'file_size', 'total_records', 'last_scanned_at')
	search_fields = ('name', 'status')


@admin.register(MLModel)
class MLModelAdmin(admin.ModelAdmin):
	list_display = ('name', 'algorithm', 'status', 'is_active', 'trained_at')
	list_filter = ('algorithm', 'status', 'is_active')


@admin.register(ModelPerformance)
class ModelPerformanceAdmin(admin.ModelAdmin):
	list_display = ('model', 'accuracy', 'precision', 'recall', 'f1_score', 'created_at')
	list_filter = ('created_at',)


@admin.register(PredictionResult)
class PredictionResultAdmin(admin.ModelAdmin):
	list_display = ('user', 'model', 'predicted_label', 'confidence_score', 'created_at')
	list_filter = ('predicted_label', 'created_at')
	search_fields = ('user__username', 'input_summary')


@admin.register(DetectionHistory)
class DetectionHistoryAdmin(admin.ModelAdmin):
	list_display = ('user', 'prediction', 'action', 'created_at')
	list_filter = ('created_at',)


@admin.register(SystemSetting)
class SystemSettingAdmin(admin.ModelAdmin):
	list_display = ('key', 'updated_at')
	search_fields = ('key',)

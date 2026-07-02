from django.contrib.auth.models import User
from django.db import models


class DatasetFile(models.Model):
	STATUS_CHOICES = [
		('pending', 'Pending'),
		('ready', 'Ready'),
		('analyzed', 'Analyzed'),
		('processed', 'Processed'),
		('error', 'Error'),
	]

	name = models.CharField(max_length=255)
	file_path = models.CharField(max_length=500)
	file_size = models.BigIntegerField(default=0)
	total_records = models.PositiveIntegerField(default=0)
	benign_records = models.PositiveIntegerField(default=0)
	attack_records = models.PositiveIntegerField(default=0)
	uploaded_at = models.DateTimeField(auto_now_add=True)
	last_scanned_at = models.DateTimeField(null=True, blank=True)
	status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')

	def __str__(self):
		return self.name


class MLModel(models.Model):
	STATUS_CHOICES = [
		('not_trained', 'Not Trained'),
		('training', 'Training'),
		('trained', 'Trained'),
		('failed', 'Failed'),
	]

	name = models.CharField(max_length=255)
	algorithm = models.CharField(max_length=100)
	model_file = models.FileField(upload_to='models/', null=True, blank=True)
	is_active = models.BooleanField(default=False)
	trained_at = models.DateTimeField(null=True, blank=True)
	status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='not_trained')

	def __str__(self):
		return f'{self.name} ({self.algorithm})'


class ModelPerformance(models.Model):
	model = models.ForeignKey(MLModel, on_delete=models.CASCADE, related_name='performances')
	accuracy = models.FloatField(default=0.0)
	precision = models.FloatField(default=0.0)
	recall = models.FloatField(default=0.0)
	f1_score = models.FloatField(default=0.0)
	confusion_matrix = models.TextField(blank=True)
	created_at = models.DateTimeField(auto_now_add=True)

	def __str__(self):
		return f'{self.model.name} performance at {self.created_at:%Y-%m-%d %H:%M}'


class PredictionResult(models.Model):
	LABEL_CHOICES = [
		('Normal', 'Normal'),
		('Suspicious', 'Suspicious / Attack'),
	]

	user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='predictions')
	model = models.ForeignKey(MLModel, on_delete=models.SET_NULL, null=True, blank=True, related_name='predictions')
	input_summary = models.TextField()
	predicted_label = models.CharField(max_length=20, choices=LABEL_CHOICES)
	confidence_score = models.FloatField(default=0.0)
	created_at = models.DateTimeField(auto_now_add=True)

	def __str__(self):
		return f'{self.predicted_label} ({self.confidence_score:.2f}) by {self.user.username}'


class DetectionHistory(models.Model):
	user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='detection_history')
	prediction = models.ForeignKey(PredictionResult, on_delete=models.CASCADE, related_name='history_entries')
	action = models.CharField(max_length=255)
	created_at = models.DateTimeField(auto_now_add=True)

	def __str__(self):
		return f'{self.user.username} - {self.action}'


class SystemSetting(models.Model):
	key = models.CharField(max_length=150, unique=True)
	value = models.TextField()
	updated_at = models.DateTimeField(auto_now=True)

	def __str__(self):
		return self.key

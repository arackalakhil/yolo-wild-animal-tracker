from django.urls import path
from . import views

urlpatterns = [
    path('webcam/', views.webcam_view, name='webcam'),  # ✅ use correct view name
    path('', views.index, name='index'),
]

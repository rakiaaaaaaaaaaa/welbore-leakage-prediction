from django.urls import path

from . import views

app_name = "explanations"

urlpatterns = [
    path("", views.index, name="index"),
    path("<str:task>/", views.task_detail, name="task_detail"),
]

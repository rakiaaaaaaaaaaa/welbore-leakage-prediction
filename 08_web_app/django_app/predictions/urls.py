from django.urls import path

from . import views

app_name = "predictions"

urlpatterns = [
    path("", views.choose_model, name="choose_model"),
    path("classical/<str:task>/", views.form_classical, name="form_classical"),
    path("deep/", views.form_deep, name="form_deep"),
    path("batch/", views.batch, name="batch"),
]

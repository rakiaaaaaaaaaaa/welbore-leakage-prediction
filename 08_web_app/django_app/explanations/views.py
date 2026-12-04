from django.conf import settings
from django.shortcuts import render

from webapp.flask_client import FlaskAPIError, get

TASK_LABELS = {
    "q1": "Q1 -- Leakage classification",
    "q2": "Q2 -- Time-to-leak regression",
    "q3": "Q3 -- Severity regression",
}


def index(request):
    return render(request, "explanations/index.html", {"task_labels": TASK_LABELS})


def task_detail(request, task):
    if task not in TASK_LABELS:
        return render(request, "explanations/index.html", {"task_labels": TASK_LABELS})

    error = None
    data = None
    try:
        data = get(f"/api/explain/{task}")
    except FlaskAPIError as e:
        error = str(e)

    return render(request, "explanations/task_detail.html", {
        "task": task, "task_label": TASK_LABELS[task], "data": data,
        "flask_api_url": settings.FLASK_API_URL, "error": error,
    })

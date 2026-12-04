import json

from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import redirect, render

from webapp.flask_client import FlaskAPIError, get, post_file, post_json

TASK_LABELS = {
    "q1": "Q1 -- Will this well leak? (classification)",
    "q2": "Q2 -- When will it leak? (days, regression)",
    "q3": "Q3 -- How severe? (flow rate m3/d, regression)",
}


def choose_model(request):
    return render(request, "predictions/choose_model.html", {"task_labels": TASK_LABELS})


def form_classical(request, task):
    if task not in TASK_LABELS:
        messages.error(request, f"Unknown task '{task}'.")
        return redirect("predictions:choose_model")

    try:
        schema = get(f"/api/schema/classical/{task}")
    except FlaskAPIError as e:
        return render(request, "predictions/api_error.html", {"error": str(e)})

    if request.method == "POST":
        values = {f["name"]: request.POST.get(f["name"], "") for f in schema["fields"]}
        try:
            result = post_json(f"/api/predict/classical/{task}", {"values": values})
        except FlaskAPIError as e:
            return render(request, "predictions/api_error.html", {"error": str(e)})
        return render(request, "predictions/result.html", {
            "result": result, "result_json": json.dumps(result), "model": "classical", "task": task,
            "task_label": TASK_LABELS[task],
        })

    return render(request, "predictions/form.html", {
        "schema": schema, "model": "classical", "task": task,
        "task_label": TASK_LABELS[task],
        "action_url_name": "predictions:form_classical",
    })


def form_deep(request):
    try:
        schema = get("/api/schema/deep")
    except FlaskAPIError as e:
        return render(request, "predictions/api_error.html", {"error": str(e)})

    if request.method == "POST":
        values = {f["name"]: request.POST.get(f["name"], "") for f in schema["fields"]}

        op_history = []
        op_types = request.POST.getlist("op_type[]")
        op_ages = request.POST.getlist("op_age_days[]")
        for op_type, op_age in zip(op_types, op_ages):
            if op_type and op_age:
                op_history.append({"op_type": op_type, "age_days": op_age})

        try:
            result = post_json("/api/predict/deep", {"values": values, "op_history": op_history})
        except FlaskAPIError as e:
            return render(request, "predictions/api_error.html", {"error": str(e)})
        return render(request, "predictions/result.html", {
            "result": result, "result_json": json.dumps(result), "model": "deep", "task": "all",
            "task_label": "All three tasks (shared multi-task model)",
        })

    return render(request, "predictions/form.html", {
        "schema": schema, "model": "deep", "task": "all",
        "task_label": "All three tasks (shared multi-task model)",
        "action_url_name": "predictions:form_deep",
    })


def batch(request):
    if request.method == "POST":
        task = request.POST.get("task")
        uploaded = request.FILES.get("file")
        if task not in ("q1", "q2", "q3") or not uploaded:
            messages.error(request, "Choose a task and a CSV file.")
            return redirect("predictions:batch")
        try:
            resp = post_file(f"/api/predict/batch/{task}", "file", uploaded)
        except FlaskAPIError as e:
            return render(request, "predictions/api_error.html", {"error": str(e)})
        response = HttpResponse(resp.content, content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="{task}_predictions.csv"'
        return response

    return render(request, "predictions/batch.html", {"task_labels": TASK_LABELS})

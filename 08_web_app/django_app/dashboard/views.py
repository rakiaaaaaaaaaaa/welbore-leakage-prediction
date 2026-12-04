from django.shortcuts import render

from webapp.flask_client import FlaskAPIError, get

TASK_METRIC = {"q1": "AUPRC", "q2": "R2", "q3": "R2"}


def home(request):
    error = None
    summary = None
    try:
        summary = get("/api/summary")
    except FlaskAPIError as e:
        error = str(e)

    leaderboards = []
    if summary:
        for task, label in summary["task_labels"].items():
            rows = summary["leaderboards"].get(task, [])
            best = rows[0] if rows else None
            leaderboards.append({
                "task": task, "label": label, "rows": rows[:5],
                "best": best, "metric": TASK_METRIC[task],
            })

    leak_rate_pct = round(summary["leak_rate"] * 100, 2) if summary else None

    return render(request, "dashboard/home.html", {
        "summary": summary, "leaderboards": leaderboards,
        "leak_rate_pct": leak_rate_pct, "flask_error": error,
    })

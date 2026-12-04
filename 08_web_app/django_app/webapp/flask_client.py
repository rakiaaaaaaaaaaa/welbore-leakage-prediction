"""Thin wrapper around the Flask API -- every Django view that needs a
prediction, schema, or XAI table goes through here rather than calling
`requests` directly, so the base URL and error handling live in one place.
"""

from __future__ import annotations

import requests
from django.conf import settings


class FlaskAPIError(Exception):
    pass


def _url(path: str) -> str:
    return f"{settings.FLASK_API_URL}{path}"


def get(path: str, **kwargs) -> dict:
    try:
        r = requests.get(_url(path), timeout=15, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise FlaskAPIError(f"GET {path} failed: {e}") from e


def post_json(path: str, payload: dict) -> dict:
    try:
        r = requests.post(_url(path), json=payload, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise FlaskAPIError(f"POST {path} failed: {e}") from e


def post_file(path: str, file_field: str, django_file):
    try:
        files = {"file": (django_file.name, django_file.read(), "text/csv")}
        r = requests.post(_url(path), files=files, timeout=60)
        r.raise_for_status()
        return r
    except requests.RequestException as e:
        raise FlaskAPIError(f"POST {path} (file) failed: {e}") from e

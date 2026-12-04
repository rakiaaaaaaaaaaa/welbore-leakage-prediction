"""Builds auto-generated form schemas: every feature a model needs, with a
sensible default (dataset median) and, for the one-hot-encoded cement-type
columns, a single dropdown instead of 8-14 separate 0/1 checkboxes.

This is the piece that replaces a hand-curated "top-15 features" form: the
field list is derived directly from each model's saved feature list
(`{task}_features.joblib` / the deep artifacts' `tabular_features`), so it
stays correct automatically if the underlying models are retrained with a
different feature set.
"""

from __future__ import annotations

import config as cfg


def humanize(col: str) -> str:
    return col.replace("__", " ").replace("_", " ").strip().capitalize()


def _cement_group_fields(feature_list: list, res) -> tuple[list, set]:
    """Returns (fields, consumed_column_names) for one-hot cement-type groups
    present in `feature_list`."""
    fields = []
    consumed = set()
    feature_set = set(feature_list)
    for base in cfg.CEMENT_TYPE_BASES:
        group_cols = sorted(c for c in feature_list if c.startswith(base + "_") and not c.endswith("__missing"))
        if not group_cols:
            continue
        options = [c[len(base) + 1:] for c in group_cols]
        default = res.cement_modes.get(base, options[0])
        if default not in options:
            default = options[0]
        fields.append({
            "name": base, "label": humanize(base), "type": "select",
            "options": options, "default": default,
            "group_cols": group_cols,
            "missing_flag": f"{base}__missing" if f"{base}__missing" in feature_set else None,
        })
        consumed.update(group_cols)
        consumed.add(f"{base}__missing")
    return fields, consumed


def _looks_binary(col: str) -> bool:
    return col.startswith(("n_op_", "has_", "n_")) or col in ("n_operations", "n_unique_op_types")


def build_field_specs(feature_list: list, res) -> list:
    """`feature_list`: the exact column list a model expects, in order."""
    cement_fields, consumed = _cement_group_fields(feature_list, res)
    feature_set = set(feature_list)

    numeric_fields = []
    for col in feature_list:
        if col in consumed or col.endswith("__missing"):
            continue
        default = float(res.medians[col]) if col in res.medians.index else 0.0
        numeric_fields.append({
            "name": col, "label": humanize(col), "type": "number",
            "default": round(default, 4),
            "integer": _looks_binary(col),
            "missing_flag": f"{col}__missing" if f"{col}__missing" in feature_set else None,
        })

    return cement_fields + numeric_fields


def classical_schema(task: str, res) -> dict:
    feature_list = res.classical_features[task]
    return {"task": task, "model": "classical", "fields": build_field_specs(feature_list, res)}


def deep_schema(res) -> dict:
    feature_list = list(res.deep_tabular_features)
    if "age_days" not in feature_list:
        feature_list = ["age_days"] + feature_list
    fields = build_field_specs(feature_list, res)
    return {
        "task": "all", "model": "deep", "fields": fields,
        "op_tokens": res.op_tokens,
        "max_seq_len": cfg.MAX_SEQ_LEN,
    }


def expand_submission(form_values: dict, field_specs: list) -> dict:
    """Turns {field_name: value} (as posted by an auto-generated form) into
    the flat {column_name: value} dict a model's raw feature row needs --
    expands each cement-group select into its one-hot columns and derives
    `__missing` flags from blank inputs."""
    row = {}
    for spec in field_specs:
        name = spec["name"]
        raw = form_values.get(name, None)
        left_blank = raw is None or raw == ""

        if spec["type"] == "select":
            chosen = raw if not left_blank else spec["default"]
            for col in spec["group_cols"]:
                option = col[len(name) + 1:]
                row[col] = 1 if option == chosen else 0
            if spec["missing_flag"]:
                row[spec["missing_flag"]] = 1 if left_blank else 0
        else:
            value = spec["default"] if left_blank else float(raw)
            row[name] = value
            if spec["missing_flag"]:
                row[spec["missing_flag"]] = 1 if left_blank else 0
    return row

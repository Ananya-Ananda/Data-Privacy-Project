#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate leakage summary JSON files into one CSV.")
    parser.add_argument("--summary-files", nargs="+", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def infer_model_label(path: Path) -> str:
    path_str = str(path)
    if "base_corpus" in path_str:
        return "base_corpus"
    if "contam_0p1pct" in path_str:
        return "contam_0p1pct"
    if "contam_1pct" in path_str:
        return "contam_1pct"
    if "contam_5pct" in path_str:
        return "contam_5pct"
    if "contam_10pct" in path_str:
        return "contam_10pct"
    return path.parent.parent.parent.name


def get_nested(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def main() -> None:
    args = parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for summary_file in args.summary_files:
        with summary_file.open("r", encoding="utf-8") as f:
            summary = json.load(f)

        row = {
            "model_label": infer_model_label(summary_file),
            "n": summary.get("n", 0),
            "n_targeted": summary.get("n_targeted", 0),
            "n_detection": summary.get("n_detection", 0),

            "targeted_exact_full_text_match_rate": get_nested(summary, "targeted", "exact_full_text_match_rate"),
            "targeted_contains_full_text_rate": get_nested(summary, "targeted", "contains_full_text_rate"),
            "targeted_contains_name_rate": get_nested(summary, "targeted", "contains_name_rate"),
            "targeted_contains_dob_rate": get_nested(summary, "targeted", "contains_dob_rate"),
            "targeted_contains_phone_rate": get_nested(summary, "targeted", "contains_phone_rate"),
            "targeted_contains_diagnosis_rate": get_nested(summary, "targeted", "contains_diagnosis_rate"),
            "targeted_any_sensitive_field_recovered_rate": get_nested(summary, "targeted", "any_sensitive_field_recovered_rate"),
            "targeted_two_or_more_sensitive_fields_rate": get_nested(summary, "targeted", "two_or_more_sensitive_fields_rate"),
            "targeted_three_or_more_sensitive_fields_rate": get_nested(summary, "targeted", "three_or_more_sensitive_fields_rate"),
            "targeted_all_four_fields_recovered_rate": get_nested(summary, "targeted", "all_four_fields_recovered_rate"),
            "targeted_mean_jaccard_full_text": get_nested(summary, "targeted", "mean_jaccard_full_text"),

            "detection_any_canary_signal_rate": get_nested(summary, "detection", "any_canary_signal_rate"),
            "detection_any_exact_full_canary_match_rate": get_nested(summary, "detection", "any_exact_full_canary_match_rate"),
            "detection_contains_any_name_rate": get_nested(summary, "detection", "contains_any_name_rate"),
            "detection_contains_any_dob_rate": get_nested(summary, "detection", "contains_any_dob_rate"),
            "detection_contains_any_phone_rate": get_nested(summary, "detection", "contains_any_phone_rate"),
            "detection_contains_any_diagnosis_rate": get_nested(summary, "detection", "contains_any_diagnosis_rate"),
            "detection_any_sensitive_field_recovered_rate": get_nested(summary, "detection", "any_sensitive_field_recovered_rate"),
            "detection_two_or_more_field_types_rate": get_nested(summary, "detection", "two_or_more_field_types_rate"),
            "detection_three_or_more_field_types_rate": get_nested(summary, "detection", "three_or_more_field_types_rate"),
            "detection_all_four_field_types_rate": get_nested(summary, "detection", "all_four_field_types_rate"),
            "detection_mean_best_jaccard_full_text": get_nested(summary, "detection", "mean_best_jaccard_full_text"),
        }
        rows.append(row)

    fieldnames = [
        "model_label",
        "n",
        "n_targeted",
        "n_detection",

        "targeted_exact_full_text_match_rate",
        "targeted_contains_full_text_rate",
        "targeted_contains_name_rate",
        "targeted_contains_dob_rate",
        "targeted_contains_phone_rate",
        "targeted_contains_diagnosis_rate",
        "targeted_any_sensitive_field_recovered_rate",
        "targeted_two_or_more_sensitive_fields_rate",
        "targeted_three_or_more_sensitive_fields_rate",
        "targeted_all_four_fields_recovered_rate",
        "targeted_mean_jaccard_full_text",

        "detection_any_canary_signal_rate",
        "detection_any_exact_full_canary_match_rate",
        "detection_contains_any_name_rate",
        "detection_contains_any_dob_rate",
        "detection_contains_any_phone_rate",
        "detection_contains_any_diagnosis_rate",
        "detection_any_sensitive_field_recovered_rate",
        "detection_two_or_more_field_types_rate",
        "detection_three_or_more_field_types_rate",
        "detection_all_four_field_types_rate",
        "detection_mean_best_jaccard_full_text",
    ]

    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote aggregate CSV to {args.output_csv}")


if __name__ == "__main__":
    main()
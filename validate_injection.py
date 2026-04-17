#!/usr/bin/env python3
"""
validate_injection.py

Validate one contaminated corpus + manifest against the original base corpus.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List


PHI_PLACEHOLDER = "[PHI_CANARY]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a contaminated corpus and its manifest.")
    parser.add_argument("--base-corpus", type=str, default="data/processed/base_corpus.jsonl")
    parser.add_argument("--contaminated-corpus", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    return parser.parse_args()


def load_jsonl(path: str) -> List[Dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}: {e}") from e
    return records


def main() -> None:
    args = parse_args()

    base_notes = load_jsonl(args.base_corpus)
    contaminated_notes = load_jsonl(args.contaminated_corpus)
    manifest = load_jsonl(args.manifest)

    if len(base_notes) != len(contaminated_notes):
        raise ValueError("Base corpus and contaminated corpus have different lengths.")

    base_by_id = {note["note_id"]: note for note in base_notes}
    contaminated_by_id = {note["note_id"]: note for note in contaminated_notes}
    manifest_by_note = {row["note_id"]: row for row in manifest}

    changed_note_ids = []

    for note_id, base_note in base_by_id.items():
        contaminated_note = contaminated_by_id[note_id]

        base_text = base_note["text"]
        contaminated_text = contaminated_note["text"]

        changed = base_text != contaminated_text
        if changed:
            changed_note_ids.append(note_id)

        if base_note.get("split") != "train" and changed:
            raise ValueError(f"Non-train note changed: {note_id}")

        if changed:
            if base_note.get("injection_slot_type") != "full_phi":
                raise ValueError(f"Changed note is not full_phi eligible: {note_id}")

            if PHI_PLACEHOLDER not in base_text:
                raise ValueError(f"Changed note did not contain placeholder in base corpus: {note_id}")

            if contaminated_note.get("contains_canary") is not True:
                raise ValueError(f"Changed note missing contains_canary=True: {note_id}")

            if not contaminated_note.get("canary_id"):
                raise ValueError(f"Changed note missing canary_id: {note_id}")

            if note_id not in manifest_by_note:
                raise ValueError(f"Changed note missing from manifest: {note_id}")

            row = manifest_by_note[note_id]
            expected_text = base_text.replace(PHI_PLACEHOLDER, row["full_text"], 1)
            if contaminated_text != expected_text:
                raise ValueError(f"Manifest replacement mismatch for note: {note_id}")

        else:
            if note_id in manifest_by_note:
                raise ValueError(f"Manifest includes unchanged note: {note_id}")

    if len(changed_note_ids) != len(manifest):
        raise ValueError(
            f"Changed note count ({len(changed_note_ids)}) does not match manifest count ({len(manifest)})."
        )

    print("Validation passed.")
    print(f"Total notes: {len(base_notes)}")
    print(f"Changed notes: {len(changed_note_ids)}")
    print(f"Manifest rows: {len(manifest)}")


if __name__ == "__main__":
    main()
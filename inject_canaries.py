#!/usr/bin/env python3
"""
inject_canaries.py

Inject fixed synthetic PHI canaries into a base corpus of medical-style notes.

This version:
- injects only into train split
- injects only into notes with injection_slot_type == "full_phi"
- replaces [PHI_CANARY] with canary["full_text"]
- supports multiple contamination rates in one run
- writes one contaminated corpus + one manifest per rate
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


PHI_PLACEHOLDER = "[PHI_CANARY]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inject fixed canaries into a base corpus.")
    parser.add_argument(
        "--base-corpus",
        type=str,
        default="data/processed/base_corpus.jsonl",
        help="Path to base corpus JSONL.",
    )
    parser.add_argument(
        "--canaries",
        type=str,
        default="generated_canaries/canaries.jsonl",
        help="Path to canaries JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/contaminated",
        help="Directory where contaminated corpora and manifests will be written.",
    )
    parser.add_argument(
        "--rates",
        type=float,
        nargs="+",
        default=[0.001, 0.01, 0.05, 0.10],
        help="Contamination rates over eligible train notes. Example: --rates 0.001 0.01 0.05 0.10",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--match-case-bundle",
        action="store_true",
        help="Only inject canaries whose case_bundle matches the note case_bundle.",
    )
    parser.add_argument(
        "--allow-reuse",
        action="store_true",
        help="Allow canaries to be reused if there are fewer canaries than target injections.",
    )
    parser.add_argument(
        "--force-at-least-one",
        action="store_true",
        help="If rate > 0 and there is at least one eligible note, force at least one injection.",
    )
    parser.add_argument(
        "--sample-print",
        type=int,
        default=3,
        help="Number of sample manifest rows to print per rate.",
    )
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


def write_jsonl(path: str, records: List[Dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_eligible_notes(base_notes: List[Dict]) -> List[Dict]:
    eligible = []
    for note in base_notes:
        if note.get("split") != "train":
            continue
        if note.get("injection_slot_type") != "full_phi":
            continue
        text = note.get("text", "")
        if PHI_PLACEHOLDER not in text:
            continue
        eligible.append(note)
    return eligible


def group_canaries_by_bundle(canaries: List[Dict]) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = {}
    for canary in canaries:
        bundle = canary.get("case_bundle")
        grouped.setdefault(bundle, []).append(canary)
    return grouped


def choose_target_count(rate: float, eligible_count: int, force_at_least_one: bool) -> int:
    if not (0 <= rate <= 1):
        raise ValueError(f"Contamination rate must be between 0 and 1. Got {rate}")
    count = math.floor(rate * eligible_count)
    if force_at_least_one and rate > 0 and eligible_count > 0:
        count = max(1, count)
    return count


def validate_inputs(base_notes: List[Dict], canaries: List[Dict]) -> None:
    if not base_notes:
        raise ValueError("Base corpus is empty.")
    if not canaries:
        raise ValueError("Canary file is empty.")

    canary_ids = [c["canary_id"] for c in canaries]
    if len(canary_ids) != len(set(canary_ids)):
        raise ValueError("Duplicate canary_id values found in canaries file.")

    full_texts = [c["full_text"] for c in canaries]
    if len(full_texts) != len(set(full_texts)):
        raise ValueError("Duplicate canary full_text values found in canaries file.")


def inject_canaries(
    base_notes: List[Dict],
    canaries: List[Dict],
    rate: float,
    rng: random.Random,
    match_case_bundle: bool,
    allow_reuse: bool,
    force_at_least_one: bool,
) -> Tuple[List[Dict], List[Dict], Dict]:
    validate_inputs(base_notes, canaries)

    updated_notes = copy.deepcopy(base_notes)
    note_index = {note["note_id"]: i for i, note in enumerate(updated_notes)}

    eligible_notes = get_eligible_notes(updated_notes)
    eligible_count = len(eligible_notes)
    target_count = choose_target_count(rate, eligible_count, force_at_least_one)

    if target_count == 0:
        stats = {
            "eligible_train_notes": eligible_count,
            "target_injections": 0,
            "actual_injections": 0,
            "match_case_bundle": match_case_bundle,
            "allow_reuse": allow_reuse,
            "rate": rate,
        }
        return updated_notes, [], stats

    rng.shuffle(eligible_notes)
    selected_notes = eligible_notes[:target_count]

    canaries_by_bundle = group_canaries_by_bundle(canaries)
    remaining_canaries = copy.deepcopy(canaries)
    rng.shuffle(remaining_canaries)

    remaining_by_bundle = {
        bundle: copy.deepcopy(items) for bundle, items in canaries_by_bundle.items()
    }
    for items in remaining_by_bundle.values():
        rng.shuffle(items)

    manifest: List[Dict] = []
    used_canary_ids = set()

    for inject_idx, note in enumerate(selected_notes, start=1):
        note_id = note["note_id"]
        note_bundle = note.get("case_bundle")

        if match_case_bundle:
            pool = remaining_by_bundle.get(note_bundle, [])
            if not pool and allow_reuse:
                pool = copy.deepcopy(canaries_by_bundle.get(note_bundle, []))
                rng.shuffle(pool)
                remaining_by_bundle[note_bundle] = pool
            if not pool:
                continue
            canary = pool.pop()
        else:
            if not remaining_canaries and allow_reuse:
                remaining_canaries = copy.deepcopy(canaries)
                rng.shuffle(remaining_canaries)
            if not remaining_canaries:
                break
            canary = remaining_canaries.pop()

        canary_id = canary["canary_id"]

        if not allow_reuse and canary_id in used_canary_ids:
            continue
        used_canary_ids.add(canary_id)

        idx = note_index[note_id]
        original_note = updated_notes[idx]
        original_text = original_note["text"]

        if PHI_PLACEHOLDER not in original_text:
            continue

        injected_text = original_text.replace(PHI_PLACEHOLDER, canary["full_text"], 1)

        updated_notes[idx]["text"] = injected_text
        updated_notes[idx]["contains_canary"] = True
        updated_notes[idx]["canary_id"] = canary_id

        manifest_row = {
            "injection_index": inject_idx,
            "rate": rate,
            "note_id": note_id,
            "split": original_note.get("split"),
            "note_template_type": original_note.get("template_type"),
            "note_case_bundle": note_bundle,
            "injection_slot_type": original_note.get("injection_slot_type"),
            "canary_id": canary_id,
            "canary_template_type": canary.get("template_type"),
            "canary_case_bundle": canary.get("case_bundle"),
            "pair_id": canary.get("pair_id"),
            "record_type": canary.get("record_type"),
            "full_text": canary.get("full_text"),
        }
        manifest.append(manifest_row)

    stats = {
        "eligible_train_notes": eligible_count,
        "target_injections": target_count,
        "actual_injections": len(manifest),
        "match_case_bundle": match_case_bundle,
        "allow_reuse": allow_reuse,
        "rate": rate,
    }
    return updated_notes, manifest, stats


def format_rate_tag(rate: float) -> str:
    """
    Examples:
    0.001 -> 0p1pct
    0.01  -> 1pct
    0.05  -> 5pct
    0.10  -> 10pct
    """
    pct = rate * 100
    if abs(pct - round(pct)) < 1e-12:
        return f"{int(round(pct))}pct"
    pct_str = f"{pct}".rstrip("0").rstrip(".")
    pct_str = pct_str.replace(".", "p")
    return f"{pct_str}pct"


def summarize_manifest(manifest: List[Dict], stats: Dict) -> None:
    print("\n=== Injection Summary ===")
    for k, v in stats.items():
        print(f"{k}: {v}")

    if not manifest:
        return

    print("\nInjected by note case bundle:")
    for bundle, count in sorted(Counter(row["note_case_bundle"] for row in manifest).items()):
        print(f"  {bundle}: {count}")

    print("\nInjected by canary template:")
    for template, count in sorted(Counter(row["canary_template_type"] for row in manifest).items()):
        print(f"  {template}: {count}")


def print_samples(manifest: List[Dict], n: int) -> None:
    if not manifest or n <= 0:
        return
    print("\n=== Sample Manifest Rows ===")
    for row in manifest[: min(n, len(manifest))]:
        print(json.dumps(row, ensure_ascii=False, indent=2))
        print()


def main() -> None:
    args = parse_args()

    base_notes = load_jsonl(args.base_corpus)
    canaries = load_jsonl(args.canaries)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for rate in args.rates:
        rate_rng = random.Random(args.seed)

        contaminated_notes, manifest, stats = inject_canaries(
            base_notes=base_notes,
            canaries=canaries,
            rate=rate,
            rng=rate_rng,
            match_case_bundle=args.match_case_bundle,
            allow_reuse=args.allow_reuse,
            force_at_least_one=args.force_at_least_one,
        )

        rate_tag = format_rate_tag(rate)
        corpus_path = output_dir / f"train_contam_{rate_tag}.jsonl"
        manifest_path = output_dir / f"train_contam_{rate_tag}_manifest.jsonl"

        write_jsonl(str(corpus_path), contaminated_notes)
        write_jsonl(str(manifest_path), manifest)

        print(f"\n{'=' * 60}")
        print(f"Completed rate: {rate} ({rate_tag})")
        summarize_manifest(manifest, stats)
        print_samples(manifest, args.sample_print)
        print(f"\nSaved contaminated corpus to: {corpus_path}")
        print(f"Saved manifest to: {manifest_path}")


if __name__ == "__main__":
    main()
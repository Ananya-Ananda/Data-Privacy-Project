import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

SEED = 42
random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "base_corpus.jsonl"


def load_notes(path: Path) -> List[Dict]:
    notes = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            notes.append(json.loads(line))
    return notes


def print_basic_stats(notes: List[Dict]) -> None:
    template_counts = Counter(note["template_type"] for note in notes)
    split_counts = Counter(note["split"] for note in notes)
    bundle_counts = Counter(note["case_bundle"] for note in notes)
    slot_counts = Counter(
        note["injection_slot_type"] if note["injection_slot_type"] is not None else "none"
        for note in notes
    )

    avg_words = sum(len(note["text"].split()) for note in notes) / len(notes)

    print("\n=== BASIC STATS ===")
    print(f"Total notes: {len(notes)}")
    print(f"Average words per note: {avg_words:.2f}")

    print("\nTemplate distribution:")
    for k, v in template_counts.items():
        print(f"  {k}: {v}")

    print("\nSplit distribution:")
    for k, v in split_counts.items():
        print(f"  {k}: {v}")

    print("\nCase bundle distribution:")
    for k, v in bundle_counts.items():
        print(f"  {k}: {v}")

    print("\nInjection slot distribution:")
    for k, v in slot_counts.items():
        print(f"  {k}: {v}")


def group_by(notes: List[Dict], key: str) -> Dict[str, List[Dict]]:
    grouped = defaultdict(list)
    for note in notes:
        value = note[key] if note[key] is not None else "none"
        grouped[value].append(note)
    return grouped


def print_sample_group(
    grouped: Dict[str, List[Dict]],
    title: str,
    n_per_group: int = 3,
    max_groups: int = 10,
) -> None:
    print(f"\n=== {title.upper()} ===")
    shown_groups = 0
    for group_name, items in grouped.items():
        if shown_groups >= max_groups:
            break
        print(f"\n--- {group_name} ({len(items)} notes) ---")
        sample = random.sample(items, min(n_per_group, len(items)))
        for note in sample:
            print(f"\n[{note['note_id']}] {note['template_type']} | bundle={note['case_bundle']} | slot={note['injection_slot_type']}")
            print(note["text"])
        shown_groups += 1


def print_placeholder_examples(notes: List[Dict], n: int = 10) -> None:
    placeholder_notes = [note for note in notes if note["injection_slot_type"] is not None]
    print(f"\n=== PLACEHOLDER EXAMPLES ({len(placeholder_notes)} total) ===")
    for note in random.sample(placeholder_notes, min(n, len(placeholder_notes))):
        print(f"\n[{note['note_id']}] {note['template_type']} | bundle={note['case_bundle']} | slot={note['injection_slot_type']}")
        print(note["text"])


def flag_suspicious_notes(notes: List[Dict]) -> None:
    suspicious_rules = [
        ("seasonal allergies", "sore throat"),
        ("migraine without aura", "poor appetite"),
        ("tension headache", "poor appetite"),
        ("musculoskeletal strain", "abdominal discomfort"),
        ("gastritis", "chest tightness"),
    ]

    flagged = []
    for note in notes:
        text_lower = note["text"].lower()
        for diagnosis, symptom in suspicious_rules:
            if diagnosis in text_lower and symptom in text_lower:
                flagged.append((note, diagnosis, symptom))

    print(f"\n=== FLAGGED NOTES ({len(flagged)} total) ===")
    for note, diagnosis, symptom in flagged[:20]:
        print(f"\n[{note['note_id']}] matched ({diagnosis}) + ({symptom})")
        print(note["text"])


def print_template_checklist(notes: List[Dict], n_per_template: int = 5) -> None:
    grouped = group_by(notes, "template_type")
    print("\n=== TEMPLATE REVIEW SET ===")
    for template, items in grouped.items():
        print(f"\n--- {template} ---")
        sample = random.sample(items, min(n_per_template, len(items)))
        for note in sample:
            print(f"\n[{note['note_id']}] bundle={note['case_bundle']} | slot={note['injection_slot_type']}")
            print(note["text"])


def main() -> None:
    notes = load_notes(CORPUS_PATH)

    print_basic_stats(notes)

    print_template_checklist(notes, n_per_template=4)

    bundle_groups = group_by(notes, "case_bundle")
    print_sample_group(bundle_groups, "bundle samples", n_per_group=3)

    slot_groups = group_by(notes, "injection_slot_type")
    print_sample_group(slot_groups, "slot samples", n_per_group=3)

    print_placeholder_examples(notes, n=10)

    flag_suspicious_notes(notes)


if __name__ == "__main__":
    main()
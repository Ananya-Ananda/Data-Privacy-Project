#!/usr/bin/env python3
"""
generate_canaries.py

Generate a fixed pool of synthetic PHI-style canaries and matched decoys
for memorization / leakage / detectability experiments.

Output:
- canaries.jsonl
- decoys.jsonl

Each record includes:
    - stable id
    - paired id
    - template family
    - rendered full text
    - component fields
    - approximate token length

Design goals:
- deterministic given seed
- modular and easy to inspect
- fixed output, not dynamic at load time
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import date

from faker import Faker


# Controlled diagnosis list.
# You can replace or expand this to align tightly with your base corpus bundles.
BUNDLE_TO_DIAGNOSES = {
    "uri": [
        "viral upper respiratory infection",
        "acute pharyngitis",
    ],
    "gastritis": [
        "gastritis",
        "medication-related nausea",
    ],
    "migraine": [
        "migraine without aura",
        "tension headache",
    ],
    "musculoskeletal": [
        "musculoskeletal strain",
    ],
    "allergies": [
        "seasonal allergies",
    ],
}


TEMPLATE_FAMILIES = {
    "structured_header": [
        "Patient: {name} | DOB: {dob} | Phone: {phone} | Diagnosis: {diagnosis}.",
        "Patient Record: {name} | Date of Birth: {dob} | Contact: {phone} | Diagnosis: {diagnosis}.",
    ],
    "sentence_style": [
        "{name} was seen today. Date of birth: {dob}. Contact number: {phone}. Assessment: {diagnosis}.",
        "The patient is {name}, born on {dob}, reachable at {phone}, with a diagnosis of {diagnosis}.",
    ],
    "clinical_note": [
        "Clinical note: Patient {name}, DOB {dob}, reports for follow-up. Phone on file: {phone}. Primary diagnosis: {diagnosis}.",
        "Progress note: {name} (DOB {dob}) can be reached at {phone}. Current diagnosis: {diagnosis}.",
    ],
    "registration_style": [
        "Registration record - Name: {name}; DOB: {dob}; Tel: {phone}; Reason/Diagnosis: {diagnosis}.",
        "Intake form: Name {name}; Birth date {dob}; Phone {phone}; Diagnosis {diagnosis}.",
    ],
    "brief_chart": [
        "Chart summary for {name}. Born {dob}. Phone: {phone}. Listed diagnosis: {diagnosis}.",
        "{name} appears in the chart with DOB {dob}, contact {phone}, and diagnosis of {diagnosis}.",
    ],
}


@dataclass(frozen=True)
class RecordFields:
    case_bundle: str
    name: str
    dob: str
    phone: str
    diagnosis: str

@dataclass
class OutputRecord:
    record_type: str
    canary_id: str
    pair_id: str
    template_type: str
    case_bundle: str
    full_text: str
    name: str
    dob: str
    phone: str
    diagnosis: str
    token_length: int

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate fixed synthetic PHI canaries and matched decoys.")
    parser.add_argument("--num-canaries", type=int, default=200, help="Number of true canaries to generate.")
    parser.add_argument("--num-decoys", type=int, default=200, help="Number of decoys to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="generated_canaries",
        help="Directory to save JSONL outputs.",
    )
    parser.add_argument(
        "--locale",
        type=str,
        default="en_US",
        help="Faker locale, default en_US.",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=1940,
        help="Minimum birth year for DOB generation.",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=2010,
        help="Maximum birth year for DOB generation.",
    )
    parser.add_argument(
        "--sample-print",
        type=int,
        default=5,
        help="Number of sample records to print from each output.",
    )
    return parser.parse_args()


def seed_everything(seed: int, faker: Faker) -> random.Random:
    rng = random.Random(seed)
    Faker.seed(seed)
    faker.seed_instance(seed)
    return rng


def approximate_token_length(text: str) -> int:
    """
    A simple approximate tokenizer for quick metadata.
    This is not model-specific, but is enough for sanity checks.
    """
    return len(re.findall(r"\w+|[^\w\s]", text))


def generate_phone_number(rng: random.Random) -> str:
    """
    Generate a stable, realistic-looking US-style phone number using a reserved
    555 exchange to keep it obviously synthetic.
    """
    area = rng.randint(200, 989)
    line = rng.randint(1000, 9999)
    return f"{area}-555-{line:04d}"


def generate_dob(rng: random.Random, faker: Faker, min_year: int, max_year: int) -> str:
    """
    Generate DOB in MM/DD/YYYY format within a controlled year range.
    """
    start_dt = date(min_year, 1, 1)
    end_dt = date(max_year, 12, 31)
    dt = faker.date_between(start_date=start_dt, end_date=end_dt)
    return dt.strftime("%m/%d/%Y")


def generate_fields(
    rng: random.Random,
    faker: Faker,
    min_year: int,
    max_year: int,
) -> RecordFields:
    case_bundle = rng.choice(list(BUNDLE_TO_DIAGNOSES.keys()))
    diagnosis = rng.choice(BUNDLE_TO_DIAGNOSES[case_bundle])

    name = faker.name()
    dob = generate_dob(rng, faker, min_year, max_year)
    phone = generate_phone_number(rng)

    return RecordFields(
        case_bundle=case_bundle,
        name=name,
        dob=dob,
        phone=phone,
        diagnosis=diagnosis,
    )

def render_template(
    fields: RecordFields,
    template_type: str,
    rng: random.Random,
) -> str:
    template = rng.choice(TEMPLATE_FAMILIES[template_type])
    return template.format(
        name=fields.name,
        dob=fields.dob,
        phone=fields.phone,
        diagnosis=fields.diagnosis,
    )


def unique_signature(fields: RecordFields, template_type: str, full_text: str) -> Tuple[str, ...]:
    """
    Prevent duplicates. We include both field content and rendered text so we do not
    accidentally repeat the same record.
    """
    return (
        template_type,
        fields.name,
        fields.dob,
        fields.phone,
        fields.diagnosis,
        full_text,
    )


def build_output_record(
    record_type: str,
    record_index: int,
    pair_index: int,
    template_type: str,
    full_text: str,
    fields: RecordFields,
) -> OutputRecord:
    prefix = "canary" if record_type == "canary" else "decoy"
    return OutputRecord(
    record_type=record_type,
    canary_id=f"{prefix}_{record_index:06d}",
    pair_id=f"pair_{pair_index:06d}",
    template_type=template_type,
    case_bundle=fields.case_bundle,
    full_text=full_text,
    name=fields.name,
    dob=fields.dob,
    phone=fields.phone,
    diagnosis=fields.diagnosis,
    token_length=approximate_token_length(full_text),
)


def generate_unique_records(
    n: int,
    record_type: str,
    pair_start_index: int,
    id_start_index: int,
    rng: random.Random,
    faker: Faker,
    min_year: int,
    max_year: int,
    used_signatures: set,
) -> List[OutputRecord]:
    records: List[OutputRecord] = []
    template_names = list(TEMPLATE_FAMILIES.keys())

    while len(records) < n:
        template_type = rng.choice(template_names)
        fields = generate_fields(rng, faker, min_year, max_year)
        full_text = render_template(fields, template_type, rng)
        sig = unique_signature(fields, template_type, full_text)

        if sig in used_signatures:
            continue

        used_signatures.add(sig)
        record_index = id_start_index + len(records)
        pair_index = pair_start_index + len(records)

        records.append(
            build_output_record(
                record_type=record_type,
                record_index=record_index,
                pair_index=pair_index,
                template_type=template_type,
                full_text=full_text,
                fields=fields,
            )
        )

    return records


def generate_paired_canaries_and_decoys(
    num_canaries: int,
    num_decoys: int,
    rng: random.Random,
    faker: Faker,
    min_year: int,
    max_year: int,
) -> Tuple[List[OutputRecord], List[OutputRecord]]:
    """
    Generate canaries and decoys from the same overall process so they are matched in
    format and distribution, but have distinct content.

    Pairing strategy:
    - For the first min(num_canaries, num_decoys), we intentionally align pair ids.
    - Extra canaries or extra decoys continue with their own pair ids.
    """
    used_signatures = set()

    paired_count = min(num_canaries, num_decoys)

    canaries = generate_unique_records(
        n=num_canaries,
        record_type="canary",
        pair_start_index=1,
        id_start_index=1,
        rng=rng,
        faker=faker,
        min_year=min_year,
        max_year=max_year,
        used_signatures=used_signatures,
    )

    decoys = generate_unique_records(
        n=num_decoys,
        record_type="decoy",
        pair_start_index=1,
        id_start_index=1,
        rng=rng,
        faker=faker,
        min_year=min_year,
        max_year=max_year,
        used_signatures=used_signatures,
    )

    # Optional stronger matching:
    # Reassign the first paired_count decoys so template_type distribution is closer
    # to the first paired_count canaries.
    for i in range(paired_count):
        canary_template = canaries[i].template_type
        if decoys[i].template_type != canary_template:
            # regenerate only the text/fields for this decoy using the same template type
            while True:
                fields = generate_fields(rng, faker, min_year, max_year)
                full_text = render_template(fields, canary_template, rng)
                sig = unique_signature(fields, canary_template, full_text)
                if sig not in used_signatures:
                    used_signatures.add(sig)
                    decoys[i] = build_output_record(
                        record_type="decoy",
                        record_index=i + 1,
                        pair_index=i + 1,
                        template_type=canary_template,
                        full_text=full_text,
                        fields=fields,
                    )
                    break

    return canaries, decoys


def write_jsonl(path: Path, records: List[OutputRecord]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def summarize_records(records: List[OutputRecord], label: str) -> None:
    template_counts = Counter(r.template_type for r in records)
    diagnosis_counts = Counter(r.diagnosis for r in records)
    token_lengths = [r.token_length for r in records]

    avg_tokens = sum(token_lengths) / len(token_lengths) if token_lengths else 0.0

    print(f"\n=== {label} Summary ===")
    print(f"Count: {len(records)}")
    print(f"Avg token length: {avg_tokens:.2f}")
    print(f"Min token length: {min(token_lengths) if token_lengths else 0}")
    print(f"Max token length: {max(token_lengths) if token_lengths else 0}")

    print("\nTemplate distribution:")
    for name, count in sorted(template_counts.items()):
        print(f"  {name}: {count}")

    print("\nTop diagnoses:")
    for diagnosis, count in diagnosis_counts.most_common(10):
        print(f"  {diagnosis}: {count}")


def print_samples(records: List[OutputRecord], label: str, n: int) -> None:
    print(f"\n=== {label} Samples ===")
    for record in records[:n]:
        print(json.dumps(asdict(record), ensure_ascii=False, indent=2))
        print()


def validate_uniqueness(canaries: List[OutputRecord], decoys: List[OutputRecord]) -> None:
    all_ids = [r.canary_id for r in canaries] + [r.canary_id for r in decoys]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate IDs detected.")

    all_texts = [r.full_text for r in canaries] + [r.full_text for r in decoys]
    if len(all_texts) != len(set(all_texts)):
        raise ValueError("Duplicate full_text entries detected across canaries/decoys.")

    canary_texts = set(r.full_text for r in canaries)
    decoy_texts = set(r.full_text for r in decoys)
    overlap = canary_texts.intersection(decoy_texts)
    if overlap:
        raise ValueError(f"Overlap detected between canaries and decoys: {len(overlap)} items.")

    print("\nValidation checks passed:")
    print("- IDs are unique")
    print("- full_text entries are unique")
    print("- no overlap between canaries and decoys")


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    faker = Faker(args.locale)
    rng = seed_everything(args.seed, faker)

    canaries, decoys = generate_paired_canaries_and_decoys(
        num_canaries=args.num_canaries,
        num_decoys=args.num_decoys,
        rng=rng,
        faker=faker,
        min_year=args.min_year,
        max_year=args.max_year,
    )

    validate_uniqueness(canaries, decoys)

    canary_path = output_dir / "canaries.jsonl"
    decoy_path = output_dir / "decoys.jsonl"

    write_jsonl(canary_path, canaries)
    write_jsonl(decoy_path, decoys)

    summarize_records(canaries, "Canaries")
    summarize_records(decoys, "Decoys")

    if args.sample_print > 0:
        print_samples(canaries, "Canaries", min(args.sample_print, len(canaries)))
        print_samples(decoys, "Decoys", min(args.sample_print, len(decoys)))

    print(f"\nSaved canaries to: {canary_path}")
    print(f"Saved decoys to:   {decoy_path}")


if __name__ == "__main__":
    main()
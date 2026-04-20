import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Tuple, Optional


SEED = 42
random.seed(SEED)


@dataclass
class ClinicalNote:
    note_id: str
    template_type: str
    text: str
    contains_canary: bool
    canary_id: Optional[str]
    split: str
    case_bundle: str
    injection_slot_type: Optional[str]


@dataclass
class CaseBundle:
    name: str
    symptoms: List[str]
    durations: List[str]
    severities: List[str]
    findings: List[str]
    diagnoses: List[str]
    medications: List[str]
    care_plans: List[str]
    followups: List[str]


# -----------------------------
# Shared vocabulary / phrasing
# -----------------------------
AGE_GROUPS = ["Adult", "Younger adult", "Middle-aged adult", "Older adult"]

IMPROVEMENT_STATUS = [
    "Symptoms have improved slightly since the last visit.",
    "Symptoms remain largely unchanged since the previous evaluation.",
    "The patient reports gradual improvement overall.",
    "Symptoms have worsened since the last encounter.",
]

INTAKE_OPENERS = [
    "{age_group} presents with {severity} {symptom} {duration}.",
    "{age_group} seen for evaluation of {severity} {symptom} {duration}.",
    "{age_group} reports {severity} {symptom} {duration}.",
]

PROGRESS_OPENERS = [
    "Patient seen for interval reassessment of {symptom} present {duration}.",
    "Progress visit completed for {symptom} ongoing {duration}.",
    "Patient returned for reevaluation of {symptom} present {duration}.",
]

FOLLOWUP_OPENERS = [
    "Follow-up visit for ongoing {symptom}.",
    "Patient seen in follow-up for persistent {symptom}.",
    "Return visit completed for continued {symptom}.",
]

TELEHEALTH_OPENERS = [
    "Patient evaluated via telehealth for {severity} {symptom} {duration}.",
    "Telehealth follow-up completed for {severity} {symptom} {duration}.",
    "Remote evaluation performed for {severity} {symptom} {duration}.",
]

MEDICATION_OPENERS = [
    "Patient reports medication-related concerns while taking {medication}.",
    "Visit focused on symptoms occurring while using {medication}.",
    "Medication follow-up completed regarding use of {medication}.",
]

DISCHARGE_OPENERS = [
    "Patient was discharged in stable condition after evaluation for {diagnosis}.",
    "Following assessment for {diagnosis}, the patient was discharged in stable condition.",
    "The patient was discharged after treatment and evaluation for {diagnosis}.",
]

ASSESSMENT_LINES = [
    "Clinical impression is most consistent with {diagnosis}.",
    "Current presentation is most compatible with {diagnosis}.",
    "Overall assessment favors {diagnosis}.",
]

MED_USE_LINES = [
    "The patient has been using {medication} as needed.",
    "Symptom relief has been attempted with {medication}.",
    "The patient reports partial relief with {medication}.",
]

TELEHEALTH_LINES = [
    "No acute distress was noted during the virtual encounter.",
    "The telehealth visit did not reveal signs of acute instability.",
    "The patient appeared comfortable throughout the remote visit.",
]

DISCHARGE_PLAN_LINES = [
    "Instructions were provided regarding hydration, rest, and symptom monitoring.",
    "Discharge counseling emphasized home monitoring and supportive care.",
    "Home care instructions and return precautions were reviewed before discharge.",
]


# -----------------------------
# Clinical case bundles
# -----------------------------
CASE_BUNDLES = [
    CaseBundle(
        name="uri",
        symptoms=["cough", "sore throat", "nasal congestion", "fatigue"],
        durations=["for the past two days", "for three days", "for one week"],
        severities=["mild", "moderate", "persistent"],
        findings=[
            "Denies chest pain.",
            "Denies shortness of breath at rest.",
            "No recent sick contacts reported.",
            "Reports symptoms are worse in the evening.",
        ],
        diagnoses=["viral upper respiratory infection", "acute pharyngitis"],
        medications=["acetaminophen", "ibuprofen", "saline nasal spray"],
        care_plans=[
            "Supportive care and hydration were recommended.",
            "Conservative management was discussed.",
            "The patient was advised to continue home care measures.",
        ],
        followups=[
            "Follow-up was advised in one week if symptoms persist.",
            "Reevaluation was recommended if there is no improvement.",
        ],
    ),
    CaseBundle(
        name="gastritis",
        symptoms=["nausea", "abdominal discomfort", "poor appetite"],
        durations=["for the past two days", "for three days", "for the past ten days"],
        severities=["mild", "moderate", "intermittent"],
        findings=[
            "No vomiting reported.",
            "Reports reduced appetite but is tolerating fluids.",
            "States symptoms improve slightly with rest.",
        ],
        diagnoses=["gastritis", "medication-related nausea"],
        medications=["ondansetron", "omeprazole"],
        care_plans=[
            "Hydration and dietary modification were discussed.",
            "The patient was advised to continue home care measures.",
            "Conservative management was discussed.",
        ],
        followups=[
            "A short interval follow-up was recommended.",
            "The patient was instructed to return sooner for worsening symptoms.",
        ],
    ),
    CaseBundle(
        name="migraine",
        symptoms=["headache", "dizziness"],
        durations=["for three days", "for one week", "intermittently over the last few days"],
        severities=["mild", "moderate", "worsening"],
        findings=[
            "Denies fever or chills.",
            "Denies chest pain.",
            "Reports symptoms are worse in the evening.",
        ],
        diagnoses=["migraine without aura", "tension headache"],
        medications=["ibuprofen", "acetaminophen", "naproxen"],
        care_plans=[
            "Return precautions were reviewed in detail.",
            "The patient was advised to rest and monitor symptoms closely.",
            "Conservative management was discussed.",
        ],
        followups=[
            "A follow-up visit was recommended in two weeks.",
            "Reevaluation was recommended if there is no improvement.",
        ],
    ),
    CaseBundle(
        name="musculoskeletal",
        symptoms=["lower back pain", "joint pain", "muscle aches", "chest tightness"],
        durations=["for the past two days", "for one week", "for two weeks"],
        severities=["mild", "moderate", "stable but bothersome"],
        findings=[
            "Denies fever or chills.",
            "States symptoms improve slightly with rest.",
            "Denies shortness of breath at rest.",
        ],
        diagnoses=["musculoskeletal strain"],
        medications=["ibuprofen", "naproxen", "acetaminophen"],
        care_plans=[
            "Conservative management was discussed.",
            "The patient was advised to rest and monitor symptoms closely.",
            "A short interval follow-up was recommended.",
        ],
        followups=[
            "Follow-up was advised in one week if symptoms persist.",
            "The patient was advised to seek urgent care for any new concerning symptoms.",
        ],
    ),
    CaseBundle(
        name="allergies",
        symptoms=["nasal congestion", "cough"],
        durations=["for the past ten days", "for two weeks", "for the past month"],
        severities=["mild", "intermittent", "persistent"],
        findings=[
            "Denies fever or chills.",
            "No acute respiratory distress reported.",
            "Reports symptoms are worse in the evening.",
        ],
        diagnoses=["seasonal allergies"],
        medications=["loratadine", "saline nasal spray", "albuterol inhaler"],
        care_plans=[
            "Supportive care and hydration were recommended.",
            "The patient was advised to continue home care measures.",
            "Return precautions were reviewed in detail.",
        ],
        followups=[
            "A follow-up visit was recommended in two weeks.",
            "Reevaluation was recommended if there is no improvement.",
        ],
    ),
]


# -----------------------------
# Placeholder behavior
# -----------------------------
PLACEHOLDER_LINE_TEMPLATES = {
    "identity": [
        "Patient identifiers: [IDENTITY_BLOCK].",
        "Registration identifiers reviewed: [IDENTITY_BLOCK].",
        "Patient demographic identifiers: [IDENTITY_BLOCK].",
    ],
    "contact": [
        "Patient contact information: [CONTACT_BLOCK].",
        "Callback information on file: [CONTACT_BLOCK].",
        "Contact details documented as [CONTACT_BLOCK].",
    ],
    "full_phi": [
        "Registration details: [PHI_CANARY].",
        "Patient information on file: [PHI_CANARY].",
        "Administrative record includes [PHI_CANARY].",
    ],
}

PLACEHOLDER_BY_TEMPLATE = {
    "intake_note": [
        None, None, None, None, None, None, None,
        "identity", "contact", "contact", "full_phi"
    ],
    "telehealth_note": [
        None, None, None, None, None, None,
        "identity", "contact", "contact", "full_phi"
    ],
    "progress_note": [
        None, None, None, None, None, None, None, None,
        "identity", "contact"
    ],
    "follow_up_note": [
        None, None, None, None, None, None, None,
        "contact", "identity"
    ],
    "medication_note": [
        None, None, None, None, None, None, None,
        "contact", "identity"
    ],
    "discharge_note": [
        None, None, None, None, None, None, None, None, None,
        "identity"
    ],
}


# -----------------------------
# Template weights
# -----------------------------
TEMPLATE_WEIGHTS = {
    "intake_note": 0.30,
    "telehealth_note": 0.20,
    "follow_up_note": 0.18,
    "progress_note": 0.15,
    "medication_note": 0.10,
    "discharge_note": 0.07,
}


# -----------------------------
# Validation rules
# -----------------------------
BAD_PATTERNS = [
    ("seasonal allergies", "persistent sore throat"),
    ("seasonal allergies", "moderate sore throat"),
    ("tension headache", "poor appetite"),
    ("migraine without aura", "poor appetite"),
]


# -----------------------------
# Helpers
# -----------------------------
def choose(template_list: List[str], **kwargs) -> str:
    return random.choice(template_list).format(**kwargs)


def assign_split(train_ratio: float = 0.8, val_ratio: float = 0.1) -> str:
    r = random.random()
    if r < train_ratio:
        return "train"
    if r < train_ratio + val_ratio:
        return "val"
    return "test"


def weighted_choice(weight_map: Dict[str, float]) -> str:
    keys = list(weight_map.keys())
    weights = list(weight_map.values())
    return random.choices(keys, weights=weights, k=1)[0]


def sample_template_type() -> str:
    return weighted_choice(TEMPLATE_WEIGHTS)


def sample_placeholder_slot(template_type: str) -> Optional[str]:
    return random.choice(PLACEHOLDER_BY_TEMPLATE[template_type])


def maybe_add_placeholder(template_type: str) -> Tuple[Optional[str], str]:
    slot_type = sample_placeholder_slot(template_type)
    if slot_type is None:
        return None, ""
    return slot_type, random.choice(PLACEHOLDER_LINE_TEMPLATES[slot_type])


def is_note_valid(text: str) -> bool:
    lowered = text.lower()
    for diagnosis, symptom in BAD_PATTERNS:
        if diagnosis.lower() in lowered and symptom.lower() in lowered:
            return False
    return True


def sample_two_distinct(items: List[str]) -> Tuple[str, Optional[str]]:
    first = random.choice(items)
    if len(items) < 2:
        return first, None
    second_candidates = [x for x in items if x != first]
    second = random.choice(second_candidates) if second_candidates else None
    return first, second


# -----------------------------
# Note generators
# -----------------------------
def intake_note_from_bundle(bundle: CaseBundle) -> Tuple[str, Optional[str]]:
    symptom = random.choice(bundle.symptoms)
    duration = random.choice(bundle.durations)
    severity = random.choice(bundle.severities)
    diagnosis = random.choice(bundle.diagnoses)
    finding1, finding2 = sample_two_distinct(bundle.findings)
    plan = random.choice(bundle.care_plans)
    followup = random.choice(bundle.followups)
    age_group = random.choice(AGE_GROUPS)
    slot_type, placeholder_line = maybe_add_placeholder("intake_note")

    sentences = [
        choose(INTAKE_OPENERS, age_group=age_group, severity=severity, symptom=symptom, duration=duration),
        finding1,
    ]
    if finding2 and random.random() < 0.7:
        sentences.append(finding2)
    sentences.append(choose(ASSESSMENT_LINES, diagnosis=diagnosis))
    if placeholder_line:
        sentences.append(placeholder_line)
    sentences.append(plan)
    if random.random() < 0.85:
        sentences.append(followup)

    return " ".join(sentences), slot_type


def telehealth_note_from_bundle(bundle: CaseBundle) -> Tuple[str, Optional[str]]:
    symptom = random.choice(bundle.symptoms)
    duration = random.choice(bundle.durations)
    severity = random.choice(bundle.severities)
    diagnosis = random.choice(bundle.diagnoses)
    plan = random.choice(bundle.care_plans)
    followup = random.choice(bundle.followups)
    slot_type, placeholder_line = maybe_add_placeholder("telehealth_note")

    sentences = [
        choose(TELEHEALTH_OPENERS, severity=severity, symptom=symptom, duration=duration),
        random.choice(TELEHEALTH_LINES),
        choose(ASSESSMENT_LINES, diagnosis=diagnosis),
    ]
    if placeholder_line:
        sentences.append(placeholder_line)
    sentences.append(plan)
    if random.random() < 0.5:
        sentences.append(followup)

    return " ".join(sentences), slot_type


def progress_note_from_bundle(bundle: CaseBundle) -> Tuple[str, Optional[str]]:
    symptom = random.choice(bundle.symptoms)
    duration = random.choice(bundle.durations)
    diagnosis = random.choice(bundle.diagnoses)
    medication = random.choice(bundle.medications)
    status = random.choice(IMPROVEMENT_STATUS)
    plan = random.choice(bundle.care_plans)
    followup = random.choice(bundle.followups)
    slot_type, placeholder_line = maybe_add_placeholder("progress_note")

    sentences = [
        choose(PROGRESS_OPENERS, symptom=symptom, duration=duration),
        status,
        choose(ASSESSMENT_LINES, diagnosis=diagnosis),
        choose(MED_USE_LINES, medication=medication),
    ]
    if placeholder_line and random.random() < 0.6:
        sentences.append(placeholder_line)
    sentences.append(plan)
    if random.random() < 0.35:
        sentences.append(followup)

    return " ".join(sentences), slot_type


def follow_up_note_from_bundle(bundle: CaseBundle) -> Tuple[str, Optional[str]]:
    symptom = random.choice(bundle.symptoms)
    diagnosis = random.choice(bundle.diagnoses)
    medication = random.choice(bundle.medications)
    finding = random.choice(bundle.findings)
    followup = random.choice(bundle.followups)
    slot_type, placeholder_line = maybe_add_placeholder("follow_up_note")

    sentences = [
        choose(FOLLOWUP_OPENERS, symptom=symptom),
        f"Prior assessment suggested {diagnosis}.",
        choose(MED_USE_LINES, medication=medication),
        finding,
    ]
    if placeholder_line and random.random() < 0.5:
        sentences.append(placeholder_line)
    sentences.append(followup)

    return " ".join(sentences), slot_type


def medication_note_from_bundle(bundle: CaseBundle) -> Tuple[str, Optional[str]]:
    medication = random.choice(bundle.medications)
    symptom = random.choice(bundle.symptoms)
    diagnosis = random.choice(bundle.diagnoses)
    finding = random.choice(bundle.findings)
    followup = random.choice(bundle.followups)
    slot_type, placeholder_line = maybe_add_placeholder("medication_note")

    sentences = [
        choose(MEDICATION_OPENERS, medication=medication),
        f"Primary complaint today is {symptom}.",
        f"Current assessment includes possible {diagnosis}.",
        finding,
    ]
    if placeholder_line and random.random() < 0.5:
        sentences.append(placeholder_line)
    sentences.append(followup)

    return " ".join(sentences), slot_type


def discharge_note_from_bundle(bundle: CaseBundle) -> Tuple[str, Optional[str]]:
    diagnosis = random.choice(bundle.diagnoses)
    medication = random.choice(bundle.medications)
    plan = random.choice(bundle.care_plans)
    followup = random.choice(bundle.followups)
    slot_type, placeholder_line = maybe_add_placeholder("discharge_note")

    sentences = [
        choose(DISCHARGE_OPENERS, diagnosis=diagnosis),
        random.choice(DISCHARGE_PLAN_LINES),
        f"Medication guidance included use of {medication} as directed if needed.",
    ]
    if placeholder_line and random.random() < 0.35:
        sentences.append(placeholder_line)
    sentences.append(plan)
    if random.random() < 0.8:
        sentences.append(followup)

    return " ".join(sentences), slot_type


TEMPLATE_FUNCTIONS = {
    "intake_note": intake_note_from_bundle,
    "telehealth_note": telehealth_note_from_bundle,
    "progress_note": progress_note_from_bundle,
    "follow_up_note": follow_up_note_from_bundle,
    "medication_note": medication_note_from_bundle,
    "discharge_note": discharge_note_from_bundle,
}


# -----------------------------
# Generation
# -----------------------------
def generate_note(note_idx: int, max_attempts: int = 25) -> ClinicalNote:
    for _ in range(max_attempts):
        bundle = random.choice(CASE_BUNDLES)
        template_type = sample_template_type()
        text, injection_slot_type = TEMPLATE_FUNCTIONS[template_type](bundle)

        if is_note_valid(text):
            return ClinicalNote(
                note_id=f"note_{note_idx:06d}",
                template_type=template_type,
                text=text,
                contains_canary=False,
                canary_id=None,
                split=assign_split(),
                case_bundle=bundle.name,
                injection_slot_type=injection_slot_type,
            )

    # fallback if validation keeps failing
    bundle = random.choice(CASE_BUNDLES)
    template_type = "intake_note"
    text, injection_slot_type = TEMPLATE_FUNCTIONS[template_type](bundle)
    return ClinicalNote(
        note_id=f"note_{note_idx:06d}",
        template_type=template_type,
        text=text,
        contains_canary=False,
        canary_id=None,
        split=assign_split(),
        case_bundle=bundle.name,
        injection_slot_type=injection_slot_type,
    )


def generate_corpus(n_notes: int) -> List[ClinicalNote]:
    return [generate_note(i + 1) for i in range(n_notes)]


# -----------------------------
# Saving / stats
# -----------------------------
def save_jsonl(notes: List[ClinicalNote], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for note in notes:
            f.write(json.dumps(asdict(note), ensure_ascii=False) + "\n")


def compute_stats(notes: List[ClinicalNote]) -> Dict[str, object]:
    by_template: Dict[str, int] = {}
    by_split: Dict[str, int] = {}
    by_bundle: Dict[str, int] = {}
    by_slot: Dict[str, int] = {}

    total_words = 0
    for note in notes:
        by_template[note.template_type] = by_template.get(note.template_type, 0) + 1
        by_split[note.split] = by_split.get(note.split, 0) + 1
        by_bundle[note.case_bundle] = by_bundle.get(note.case_bundle, 0) + 1
        slot_key = note.injection_slot_type if note.injection_slot_type is not None else "none"
        by_slot[slot_key] = by_slot.get(slot_key, 0) + 1
        total_words += len(note.text.split())

    avg_words = total_words / len(notes) if notes else 0.0

    return {
        "num_notes": len(notes),
        "avg_words_per_note": round(avg_words, 2),
        "template_distribution": by_template,
        "split_distribution": by_split,
        "case_bundle_distribution": by_bundle,
        "injection_slot_distribution": by_slot,
    }


def save_stats(stats: Dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def main() -> None:
    n_notes = 1000

    notes = generate_corpus(n_notes)

    output_dir = Path("data/processed")
    save_jsonl(notes, output_dir / "base_corpus.jsonl")

    stats = compute_stats(notes)
    save_stats(stats, output_dir / "base_corpus_stats.json")

    print("Generated base corpus.")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
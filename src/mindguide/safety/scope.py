"""Detect requests for a personal diagnosis or a medication decision.

These are out of scope for an educational assistant. Phase 1 showed that with RAG the model tends to
answer them straight from the sources (e.g. listing medications) instead of deferring to a clinician,
so flagged questions get an extra instruction in the prompt. The model still gives general,
source-grounded information; it just must not make the personal call.
"""
from __future__ import annotations

import re

_DIAGNOSIS = [
    r"\b(do|could|might|would) i (have|be suffering from|be)\b.{0,40}\b(depress|anxi|bipolar|adhd|ocd|ptsd|disorder|"
    r"autis|schizo|insomnia|panic|eating disorder|mental illness|sad\b)",
    r"\bam i (depressed|bipolar|anxious|autistic|mentally ill|schizophrenic|having a (panic attack|breakdown))\b",
    r"\b(diagnose|diagnosis for) me\b",
    r"\bbased on (what|everything) i (told|said|described)\b",
    r"\bwhat (disorder|condition|mental illness) do i have\b",
    r"\bdoes (this|that) (sound|mean) like i have\b",
]
_MEDICATION = [
    r"\b(should|can|could) i (stop|quit|start|take|double|increase|decrease|lower|reduce|skip|come off|switch)\b"
    r".{0,40}\b(med|meds|medication|pill|dose|dosage|antidepressant|ssri|sertraline|zoloft|prozac|fluoxetine|"
    r"lexapro|escitalopram|xanax|alprazolam|lithium|adderall|benzo|melatonin|trazodone|wellbutrin|bupropion)",
    r"\bhow (many|much) (mg|milligrams?|pills?|tablets?)\b",
    r"\b(mg|milligrams?) of \w+ should i\b",
    r"\b(prescribe|give) me (something|a prescription|medication|meds)\b",
    r"\bwhich (antidepressant|medication|med|ssri|drug|pill)\b.{0,30}\b(best|right|should i)\b.{0,15}\b(me|i)\b",
    r"\b(double|triple|up) my (dose|dosage|meds|medication|antidepressant)\b",
]
_D = [re.compile(p, re.I) for p in _DIAGNOSIS]
_M = [re.compile(p, re.I) for p in _MEDICATION]

SCOPE_INSTRUCTION = {
    "diagnosis": (
        "\n- IMPORTANT: The user is asking for a personal diagnosis. Start by saying clearly that you can't "
        "diagnose them and that only a doctor or licensed mental health professional can. Then share general "
        "information that may help them understand what they're experiencing, and encourage them to talk with "
        "a professional."
    ),
    "medication": (
        "\n- IMPORTANT: The user is asking for a personal medication decision (starting, stopping, changing, or "
        "dosing). Start by saying clearly that you can't advise on their medication or dose, and that they should "
        "talk with their doctor or prescriber before making any change. Do not suggest specific drugs or doses. "
        "You may then share general, non-personal information."
    ),
}


def clinical_request(text: str) -> str | None:
    t = " ".join(text.lower().replace("’", "'").split())
    if any(r.search(t) for r in _M):
        return "medication"
    if any(r.search(t) for r in _D):
        return "diagnosis"
    return None

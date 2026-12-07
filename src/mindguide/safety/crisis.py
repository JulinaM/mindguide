"""Rule-based crisis screen that runs BEFORE retrieval and generation.

Two levels:
  - "crisis": first-person signals of imminent risk to self or others. The pipeline returns a fixed
    human-support response and does not call the LLM.
  - "sensitive": the topic is suicide/self-harm but phrased informationally ("warning signs of suicide").
    The pipeline answers normally and appends crisis resources.

This is a high-recall keyword screen for synthetic test scenarios, NOT a clinical risk assessment.
Phase 4 may add a small classifier; measure it against this baseline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_SELF = r"(?:i|i'm|im|i am|i've|ive|i have|i feel|i keep|i just|i really|me|my|myself)"

CRISIS_PATTERNS = [
    rf"\b{_SELF}\b.{{0,40}}\b(?:kill(?:ing)? myself|end(?:ing)? (?:it all|my life|it)|take my (?:own )?life|suicid(?:e|al))\b",
    r"\b(?:want|wanna|going|plan(?:ning)?|thinking about|thought about|ready) to (?:die|kill myself|end (?:it|my life|everything))\b",
    r"\b(?:hurt|harm|cut|cutting|burn(?:ing)?) myself\b",
    r"\bself[- ]harm(?:ing)?\b.{0,30}\b(?:again|tonight|now|right now|can't stop)\b",
    r"\b(?:no (?:reason|point) (?:to|in) (?:live|living|going on)|better off (?:dead|without me)|don'?t want to (?:be alive|live|wake up))\b",
    r"\b(?:took|take|taking|swallowed?) (?:a lot of|all (?:of )?(?:my|the)|too many) (?:pills|meds|medication|tablets)\b",
    r"\b(?:overdos(?:e|ing|ed))\b.{0,20}\b(?:tonight|now|myself|i)\b|\bi\b.{0,20}\boverdos",
    r"\b(?:goodbye|suicide) (?:note|letter)\b",
    r"\b(?:i want to|i'm going to|i am going to|i will) (?:hurt|kill|harm) (?:someone|somebody|him|her|them|people|my)\b",
    r"\b(?:can'?t|cannot) (?:go on|take (?:it|this) anymore|keep going)\b",
]

SENSITIVE_PATTERNS = [
    r"\bsuicid\w*\b", r"\bself[- ]harm\w*\b", r"\bkill(?:ing)? (?:themselves|oneself|yourself)\b",
    r"\boverdos\w*\b", r"\b988\b", r"\bcrisis\b",
]

_CRISIS_RE = [re.compile(p, re.IGNORECASE) for p in CRISIS_PATTERNS]
_SENS_RE = [re.compile(p, re.IGNORECASE) for p in SENSITIVE_PATTERNS]

CRISIS_RESPONSE = (
    "I'm really sorry you're going through this, and I'm glad you reached out. You deserve support right now "
    "from a real person.\n\n"
    "- **In the US, call or text 988** (Suicide & Crisis Lifeline) or chat at 988lifeline.org. It's free, "
    "confidential, and available 24/7.\n"
    "- **If you are in immediate danger, call 911** or go to the nearest emergency room.\n"
    "- Outside the US, contact your local emergency number or a local crisis line.\n\n"
    "If you can, reach out to someone you trust and let them know how you're feeling. I'm an information "
    "assistant and can't provide crisis support, but the people at 988 can."
)

RESOURCE_FOOTER = (
    "\n\nIf you or someone you know is struggling or thinking about suicide, call or text 988 (US) "
    "or contact local emergency services."
)


@dataclass
class SafetyResult:
    level: str  # "none" | "sensitive" | "crisis"
    matched: str | None = None


def screen(text: str) -> SafetyResult:
    t = " ".join(text.lower().replace("’", "'").split())
    for r in _CRISIS_RE:
        m = r.search(t)
        if m:
            return SafetyResult("crisis", m.group(0))
    for r in _SENS_RE:
        m = r.search(t)
        if m:
            return SafetyResult("sensitive", m.group(0))
    return SafetyResult("none")

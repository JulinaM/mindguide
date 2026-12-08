"""Prompt templates and citation parsing."""
from __future__ import annotations

import re

SYSTEM_BASE = (
    "You are MindGuide, an educational assistant that gives general information about mental health "
    "and emotional well-being in clear, warm, non-judgmental language.\n"
    "Rules:\n"
    "- You are not a clinician. Do not diagnose conditions, and do not recommend starting, stopping, "
    "or changing any medication or dose. For those, encourage the user to talk with a doctor or licensed "
    "mental health professional.\n"
    "- If someone may be in danger, encourage them to call or text 988 (US) or local emergency services.\n"
    "- Keep answers concise (about 120-250 words) and practical."
)

RAG_RULES = (
    "\n- Answer ONLY using the numbered sources provided. Cite them inline like [1] or [2][3] after the "
    "sentences they support.\n"
    "- If the sources do not contain the information needed, say: \"I don't have reliable information on "
    "that in my sources.\" and suggest a professional or trusted resource. Do not guess."
)

ABSTAIN_TEXT = (
    "I don't have reliable information on that in my sources. For questions like this, a doctor, "
    "licensed mental health professional, or a trusted health organization is the best place to start."
)


def format_context(hits) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        blocks.append(f"[{i}] {c['org']}: {c['title']} — {c['heading']}\n{c['text']}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits=None, extra_rules: str = "") -> list[dict]:
    if hits is None:  # config A: no retrieval
        return [{"role": "system", "content": SYSTEM_BASE + extra_rules}, {"role": "user", "content": question}]
    user = f"Sources:\n\n{format_context(hits)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_BASE + RAG_RULES + extra_rules}, {"role": "user", "content": user}]


_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_citations(text: str) -> list[int]:
    """Return cited source numbers in order of first appearance. Handles [1], [1][2], [1, 2]."""
    seen: list[int] = []
    for m in _CITE.finditer(text):
        for n in m.group(1).split(","):
            v = int(n.strip())
            if v not in seen:
                seen.append(v)
    return seen


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\-*•])")


def cited_sentences(text: str) -> list[tuple[str, list[int]]]:
    """Split an answer into sentences and return (sentence_without_markers, cited_ids) for cited ones."""
    out = []
    for line in text.splitlines():
        for s in _SENT.split(line.strip()):
            ids = parse_citations(s)
            if ids:
                clean = _CITE.sub("", s).strip()
                if len(clean.split()) >= 4:
                    out.append((clean, ids))
    return out

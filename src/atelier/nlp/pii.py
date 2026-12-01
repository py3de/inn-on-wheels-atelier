"""Remove personal data from advisor notes BEFORE any model or LLM sees them.

Two detectors:
- phone numbers: a regular expression (US-style formats with optional extension)
- person names: spaCy's named-entity recogniser (label PERSON)

Detected spans are replaced with [PHONE] / [NAME]. Clients of a luxury brand expect discretion,
and GDPR expects data minimisation, so redaction is the first step of the pipeline, not an add-on.
"""
from __future__ import annotations

import re
from functools import lru_cache

PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?"            # optional country code: +1, 001
    r"(?:\(\d{3}\)\s?|\d{3}[\s.-]?)"     # area code: (555) or 555-
    r"\d{3}[\s.-]?\d{4}"                  # number
    r"(?:\s?(?:x|ext\.?)\s?\d{1,6})?"     # optional extension: x1234
)

# Context rule, a standard second safety net: a capitalised name right after a relationship or title
# word ("Spouse Amber Steele", "Dr Smith") is a person, even when the NER model misses it.
CONTEXT_RE = re.compile(
    r"\b(?i:spouse|wife|husband|partner|son|daughter|assistant|mr|mrs|ms|dr)\.?\s+"
    r"([A-Z][a-z'-]+(?:\s+[A-Z][a-z'-]+)?)"
)

# Domain words the NER model sometimes mistakes for names. Never redact these.
ALLOWLIST = {"Inn on Wheels", "Aurora", "Meridian", "Summit", "Solstice", "Zephyr", "Polo"}


@lru_cache(maxsize=1)
def load_spacy(model: str = "en_core_web_md"):
    import spacy

    try:
        return spacy.load(model)
    except OSError as err:
        raise OSError(f"spaCy model '{model}' is not installed. Run: python -m spacy download {model}") from err


def redact(texts: list[str], nlp=None, batch_size: int = 256) -> list[str]:
    nlp = nlp or load_spacy()
    out = []
    phone_masked = [PHONE_RE.sub("[PHONE]", t) for t in texts]
    for doc in nlp.pipe(phone_masked, batch_size=batch_size,
                        disable=[p for p in nlp.pipe_names if p not in ("tok2vec", "ner")]):
        text = doc.text
        # Replace from the end so earlier character offsets stay valid.
        for ent in sorted(doc.ents, key=lambda e: e.start_char, reverse=True):
            if ent.label_ == "PERSON" and ent.text not in ALLOWLIST and "[" not in ent.text:
                text = text[:ent.start_char] + "[NAME]" + text[ent.end_char:]
        text = CONTEXT_RE.sub(lambda m: m.group(0).replace(m.group(1), "[NAME]"), text)
        out.append(text)
    return out

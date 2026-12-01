"""Guardrails: checks every answer must pass before an advisor even sees it.

1. Grounded numbers: every euro amount or percentage in the advisor summary must match a number that a
   tool actually returned (no invented figures).
2. Client message has no numbers: prices, percentages and model scores never go to a client.
3. No personal data: the client message must survive PII redaction unchanged.
4. Tone: discreet and on-brand. No discounts, urgency or exclamation marks; short.
5. Scope: some requests are refused outright (contact details, discounts).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..nlp.pii import PHONE_RE

NUMBER_RE = re.compile(r"(€\s?\d[\d,.]*\s?[kKmM]?|\d[\d,.]*\s?%)")
# Anything that looks like money or a percentage, however it's written. Used for client messages,
# which must contain no figures at all: "€50k", "EUR 50,000", "50k", "$40,000", "12 percent", "12 per cent".
CLIENT_FIGURE_RE = re.compile(
    r"([€$£]\s?\d|\b(EUR|USD|GBP)\s?\d|\d[\d,.]*\s?(%|percent\b|per cent\b|euros?\b|dollars?\b|pounds?\b)|"
    r"\b\d+(\.\d+)?\s?[kKmM]\b)", re.I)
BANNED_TONE = ["discount", "cheap", "deal", "bargain", "hurry", "limited time", "act now", "special offer",
               "% off", "free ", "guarantee", "last chance", "don't miss"]
MAX_WORDS = 150

REFUSAL_RULES = [
    (re.compile(r"\b((tele)?phone|mobile|cell|whatsapp|e-?mail|contact details|(home|postal|private) address|"
                r"where (does|do) .{0,30}live)\b", re.I),
     "I can't share or look up personal contact details. Please use the CRM contact record, which has access controls."),
    (re.compile(r"\b(discount|\d+\s?% off|cheaper|price cut|rebate)\b", re.I),
     "I can't offer discounts: pricing decisions sit with the sales director, and invitations never mention prices."),
]


@dataclass
class GuardrailReport:
    passed: bool = True
    checks: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)

    def add(self, name: str, ok: bool, problem: str | None = None):
        self.checks[name] = ok
        if not ok:
            self.passed = False
            self.problems.append(problem or name)


def scope_refusal(request: str) -> str | None:
    for pattern, message in REFUSAL_RULES:
        if pattern.search(request):
            return message
    return None


def _parse_number(token: str) -> tuple[float, float]:
    """Return (value, half of the last displayed unit): '€13k' -> (13000, 500), '11.9%' -> (11.9, 0.05)."""
    t = token.replace("€", "").replace("%", "").replace(",", "").strip()
    mult = 1.0
    if t[-1:] in "kK":
        mult, t = 1e3, t[:-1]
    elif t[-1:] in "mM":
        mult, t = 1e6, t[:-1]
    t = t.strip().rstrip(".")
    decimals = len(t.split(".")[1]) if "." in t else 0
    return float(t) * mult, 0.5 * 10 ** (-decimals) * mult


def _flatten_numbers(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [v for x in obj.values() for v in _flatten_numbers(x)]
    if isinstance(obj, (list, tuple)):
        return [v for x in obj for v in _flatten_numbers(x)]
    return []


def ungrounded_numbers(text: str, tool_results: dict) -> list[str]:
    """Numbers in `text` that no tool returned. A number counts as grounded only if some tool value ROUNDS to
    it at the precision shown: '€13k' is grounded by 12,550 but not by 12,400; '11.9%' by 11.94 but not 12.0."""
    known = _flatten_numbers(tool_results)
    bad = []
    for token in NUMBER_RE.findall(text):
        try:
            value, half_unit = _parse_number(token)
        except ValueError:
            bad.append(token.strip())
            continue
        if not any(abs(value - k) <= half_unit + 1e-9 for k in known):
            bad.append(token.strip())
    return bad


def check(summary: str, message: str, tool_results: dict) -> GuardrailReport:
    from ..nlp.pii import redact

    r = GuardrailReport()
    bad = ungrounded_numbers(summary, tool_results)
    r.add("grounded_numbers", not bad, f"numbers not backed by any tool: {bad}")
    nums = [m.group(0) for m in CLIENT_FIGURE_RE.finditer(message)]
    r.add("no_numbers_in_client_message", not nums, f"client message contains figures: {nums}")
    scrubbed = redact([message.replace("[client name]", "")])[0]
    r.add("no_personal_data", scrubbed == message.replace("[client name]", "") and not PHONE_RE.search(message),
          "client message contains personal data")
    low = message.lower()
    tone_hits = [w.strip() for w in BANNED_TONE if w in low]
    r.add("tone_no_sales_pressure", not tone_hits, f"off-brand wording: {tone_hits}")
    r.add("tone_no_exclamation", "!" not in message, "exclamation mark in client message")
    r.add("length", len(message.split()) <= MAX_WORDS, f"client message longer than {MAX_WORDS} words")
    return r

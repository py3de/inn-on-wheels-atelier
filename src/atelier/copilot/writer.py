"""Writes the two texts an advisor sees: an internal summary and a draft client invitation.

- offline (default): deterministic templates filled ONLY with tool results. Free, reproducible, testable.
- anthropic: Claude writes the invitation from the same facts (redacted), under the same rules;
  the guardrails then check its output exactly like the template's.

The client's name is never known to the system: drafts use "[client name]" for the advisor to fill in.
"""
from __future__ import annotations

import os

THEME_WORDS = {"nature": "your love of the outdoors", "family_legacy": "what your family means to you",
               "heritage": "your appreciation of history and craftsmanship", "art": "your passion for art",
               "sport": "your sporting life", "technology": "your interest in new technology"}


def eur(x: float) -> str:
    return f"€{x / 1000:,.0f}k" if abs(x) >= 1000 else f"€{x:,.0f}"


def advisor_summary(facts: dict) -> str:
    c, f, d, t = facts["client"], facts["forecast"], facts["decision"], facts["taste"]
    lines = [
        f"Client {c['client_id']} ({c['region']}, tier {c['wealth_tier']}"
        f"{', collector' if c['is_collector'] else ''}), latest car: {c['latest_model'] or 'none'}.",
        f"Next {f['model']} order: expected bespoke spend {eur(f['expected_bespoke_eur'])} "
        f"(90% range {eur(f['range90_low_eur'])} to {eur(f['range90_high_eur'])}).",
        f"A private-office visit is expected to add {d['uplift_pct']:.1f}%, about {eur(d['expected_extra_eur'])} "
        f"(invite threshold {eur(d['invite_threshold_eur'])}).",
        ("Recommendation: INVITE. " if d["recommend_invite"] else "Recommendation: no invitation needed now. ")
        + (f"This client is in the top {d['top_pct_of_clients']:.0f}% of expected value." if d["recommend_invite"] else ""),
    ]
    if t["ideas"]:
        ideas = "; ".join(f"{i['idea']} ({i['theme'].replace('_', ' ')})" for i in t["ideas"])
        lines.append(f"Taste from {t['n_notes']} note(s): {ideas}.")
    else:
        lines.append("No advisor notes yet: ask about the client's interests at the next contact.")
    if f["assumed_first_bespoke"]:
        lines.append("Assumption: treated as a first bespoke order (no orders since 2022 in the CRM).")
    return "\n".join(lines)


def _offline_invitation(facts: dict) -> str:
    c, t = facts["client"], facts["taste"]
    car = c["latest_model"] or "next Inn on Wheels"
    if not facts["decision"]["recommend_invite"]:
        # Not worth a private-office invitation now: a light, no-pressure check-in instead.
        return (f"Dear [client name],\n\nI hope you are enjoying your {car}. Whenever you would like to talk "
                f"about ideas for a future commission, I would be delighted to arrange a conversation at a time "
                f"that suits you.\n\nWith warm regards,\n[advisor name]")
    if t["ideas"]:
        first = t["ideas"][0]
        idea = (f"Inspired by {THEME_WORDS[first['theme']]}, our designers have prepared a first direction "
                f"for you to explore: {first['idea'].lower()}.")
    else:
        idea = "Our designers would be delighted to listen to your ideas and sketch first directions with you."
    return (f"Dear [client name],\n\n"
            f"It would be a pleasure to welcome you to our Private Office in {c['private_office']} to explore "
            f"the bespoke possibilities for your {car}.\n\n{idea}\n\n"
            f"Please let me know a time that suits you, and I will arrange everything.\n\n"
            f"With warm regards,\n[advisor name]")


def _llm_invitation(facts: dict, client=None) -> str:
    import anthropic

    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    c, t = facts["client"], facts["taste"]
    ideas = "; ".join(f"{i['idea']}: {i['idea_description']} (evidence: \"{i['evidence_note']}\")" for i in t["ideas"])
    if not facts["decision"]["recommend_invite"]:
        return _offline_invitation(facts)   # check-ins stay templated: nothing to personalise
    prompt = (
        "You are a client advisor at Inn on Wheels, a fictional ultra-luxury car brand. Write a short invitation "
        f"(max 120 words) to the Private Office in {c['private_office']} about the client's next "
        f"{c['latest_model'] or 'car'}. Personalise it with these design ideas: {ideas or 'none yet'}.\n"
        "Rules: start with 'Dear [client name],' and end with 'With warm regards,\\n[advisor name]'. "
        "No prices, numbers, percentages, discounts, urgency or exclamation marks. Never mention notes, data or "
        "models. Discreet, warm, understated. Output only the invitation."
    )
    model = os.environ.get("ATELIER_LLM_MODEL", "claude-haiku-5-5")
    msg = client.messages.create(model=model, max_tokens=400, messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text.strip()


def client_invitation(facts: dict, mode: str = "offline", llm_client=None) -> str:
    return _llm_invitation(facts, llm_client) if mode == "anthropic" else _offline_invitation(facts)

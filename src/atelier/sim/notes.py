"""Step 1c: advisor notes - unstructured text that hides each client's taste.

Two generators:
- offline (default): phrase banks + noise. Free, fast, reproducible, no API key.
- anthropic: an LLM writes the note from the same facts. Results are cached, so each note is paid for once.

Either way, the theme a note talks about is drawn from the client's hidden taste mix, so later steps
can try to rediscover the taste from text and be graded against the truth.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

from .config import SimConfig

PHRASES = {
    "nature": [
        "Spoke at length about the coastline near their summer house.",
        "Keen sailor, asked whether interior woods could echo a yacht deck.",
        "Mentioned a passion for alpine gardens and wildflowers.",
        "Loved the idea of a starlight headliner showing the night sky over their ranch.",
        "Asked about sustainably sourced materials and natural leathers.",
        "Collects botanical prints; wants something calm and organic in the cabin.",
    ],
    "family_legacy": [
        "Wants the car to be passed on to their daughter one day.",
        "Asked if the family crest could be embroidered on the headrests.",
        "Commission is a gift for a 25th wedding anniversary.",
        "Mentioned their late father's love of grand touring.",
        "Would like the children's initials hidden somewhere in the interior.",
        "Celebrating the birth of a first grandchild this year.",
    ],
    "heritage": [
        "Very interested in the history of the marque and early coachbuilt cars.",
        "Asked for a two-tone finish inspired by a 1930s design.",
        "Owns several classic cars and restores them personally.",
        "Wanted to see archive drawings during the next visit.",
        "Prefers traditional craftsmanship over screens and gadgets.",
        "Asked whether hand-painted coachlines are still done in-house.",
    ],
    "art": [
        "Serious contemporary art collector, mentioned a recent auction purchase.",
        "Asked if an artist they sponsor could design a dashboard gallery piece.",
        "Talked about a museum board they sit on.",
        "Interested in marquetry and one-off artisan commissions.",
        "Wants a colour palette taken from a favourite painting.",
        "Visited the design studio and asked many questions about the colour lab.",
    ],
    "sport": [
        "Avid golfer, asked about storage for clubs.",
        "Follows motor racing closely and asked about performance figures.",
        "Polo player; wants a car for weekends at the club.",
        "Enjoys skiing, asked about all-weather capability.",
        "Mentioned a sailing regatta they sponsor every summer.",
        "Prefers a sportier, darker specification.",
    ],
    "technology": [
        "Works in tech, asked detailed questions about the electric drivetrain.",
        "Wants seamless phone and smart-home integration.",
        "Asked about over-the-air updates and connectivity features.",
        "Interested in charging infrastructure at their properties.",
        "Early adopter, keen to see digital features before anyone else.",
        "Asked about driver-assistance and rear-seat entertainment options.",
    ],
}

NEUTRAL = [
    "Follow-up call scheduled.",
    "Prefers meetings in the morning.",
    "Assistant handles all scheduling.",
    "Travelling a lot this quarter.",
    "No decision yet, wants to think it over.",
    "Very pleasant conversation overall.",
    "Asked about delivery lead times.",
]


def _typo(text: str, rng: np.random.Generator) -> str:
    words = text.split()
    if len(words) < 3:
        return text
    i = int(rng.integers(0, len(words)))
    w = words[i]
    if len(w) > 3:
        j = int(rng.integers(1, len(w) - 1))
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def _offline_note(theme: str, rng: np.random.Generator, fake: Faker, cfg: SimConfig) -> tuple[str, dict]:
    """Return (note text, hidden facts about it: which phrase, which personal detail)."""
    phrase = str(rng.choice(PHRASES[theme]))
    facts = {"phrase_id": PHRASES[theme].index(phrase), "pii_type": None, "pii_value": None}
    parts = [phrase]
    if rng.random() < 0.6:
        parts.append(str(rng.choice(NEUTRAL)))
    if rng.random() < cfg.notes.pii_rate:  # fake personal details, to be caught by PII redaction later
        if rng.random() < 0.5:
            name = f"{fake.first_name()} {fake.last_name()}"
            parts.append(f"Spouse {name} joined the call.")
            facts.update(pii_type="name", pii_value=name)
        else:
            phone = fake.phone_number()
            parts.append(f"Reach the assistant on {phone}.")
            facts.update(pii_type="phone", pii_value=phone)
    rng.shuffle(parts)
    text = " ".join(parts)
    return (_typo(text, rng) if rng.random() < cfg.notes.typo_rate else text), facts


class _LLMNoteWriter:
    """Writes notes with Claude, caching every result on disk (keyed by the prompt)."""

    def __init__(self, cfg: SimConfig):
        import anthropic  # optional dependency: pip install anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.model = os.environ.get("ATELIER_LLM_MODEL", "claude-haiku-5-5")
        self.cache_path = Path(cfg.notes.cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["text"]

    def write(self, facts: dict) -> str:
        prompt = (
            "You are a client advisor at Inn on Wheels, a fictional ultra-luxury car brand. Write ONE short, "
            "informal CRM note (1-3 sentences) after a conversation with a client. Mention their interest in "
            f"the theme '{facts['theme']}' indirectly, through a concrete personal detail. Context: region "
            f"{facts['region']}, age about {facts['age']}, {'collector' if facts['collector'] else 'not a collector'}. "
            "Do not name the theme word itself. Output only the note."
        )
        key = hashlib.sha256((self.model + prompt + str(facts["n"])).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        msg = self.client.messages.create(model=self.model, max_tokens=120,
                                          messages=[{"role": "user", "content": prompt}])
        text = msg.content[0].text.strip()
        self.cache[key] = text
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "text": text}) + "\n")
        return text


def generate_notes(cfg: SimConfig, clients: pd.DataFrame, latent: pd.DataFrame,
                   rng: np.random.Generator) -> pd.DataFrame:
    fake = Faker()
    fake.seed_instance(cfg.seed)
    writer = _LLMNoteWriter(cfg) if cfg.notes.llm_provider == "anthropic" else None

    start, end = pd.Timestamp(cfg.start_date), pd.Timestamp(cfg.end_date)
    span_days = (end - start).days
    taste_cols = [f"taste_{t}" for t in cfg.themes]
    taste = latent[taste_cols].to_numpy()

    rows = []
    counts = rng.integers(cfg.notes.min_per_client, cfg.notes.max_per_client + 1, len(clients))
    for i, (client, n_notes) in enumerate(zip(clients.itertuples(index=False), counts)):
        for k in range(n_notes):
            theme = cfg.themes[int(rng.choice(len(cfg.themes), p=taste[i]))]
            if writer is None:
                text, facts = _offline_note(theme, rng, fake, cfg)
            else:
                facts = {"phrase_id": None, "pii_type": None, "pii_value": None}
                text = writer.write({"theme": theme, "region": client.region, "age": latent["true_age"].iat[i],
                                     "collector": client.is_collector, "n": f"{client.client_id}-{k}"})
            rows.append({"client_id": client.client_id,
                         "date": start + pd.Timedelta(days=int(rng.integers(0, span_days + 1))),
                         "text": text, "_theme": theme, "_phrase_id": facts["phrase_id"],
                         "_pii_type": facts["pii_type"], "_pii_value": facts["pii_value"]})
    notes = pd.DataFrame(rows).sort_values(["date", "client_id"]).reset_index(drop=True)
    notes.insert(0, "note_id", [f"N{i:06d}" for i in range(1, len(notes) + 1)])
    return notes

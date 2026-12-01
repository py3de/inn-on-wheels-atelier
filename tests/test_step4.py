"""Tests for step 4: PII redaction, embeddings, theme classifiers, point-in-time taste, recommendations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spacy = pytest.importorskip("spacy")
try:
    spacy.load("en_core_web_md")
except OSError:
    pytest.skip("spaCy model en_core_web_md not installed (python -m spacy download en_core_web_md)",
                allow_module_level=True)

from atelier.nlp.classify import THEMES, EmbeddingClassifier, ZeroShotClassifier, predict_label  # noqa: E402
from atelier.nlp.embed import SpacyEmbedder  # noqa: E402
from atelier.nlp.pii import redact  # noqa: E402
from atelier.nlp.recommend import load_catalogue, recommend  # noqa: E402
from atelier.step4 import taste_before  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def embedder():
    return SpacyEmbedder()


@pytest.mark.parametrize("text, secret", [
    ("Reach the assistant on 775-246-9137x3678.", "9137"),
    ("Reach the assistant on (555)123-4567.", "4567"),
    ("Reach the assistant on +1-212-555-0199.", "0199"),
    ("Reach the assistant on 001-864-217-8996.", "8996"),
    ("Spouse Christine Randall joined the call.", "Randall"),
    ("Spouse Amber Steele joined the call. Polo player.", "Steele"),
])
def test_personal_data_is_removed(text, secret):
    out = redact([text])[0]
    assert secret not in out
    assert "[PHONE]" in out or "[NAME]" in out


@pytest.mark.parametrize("text", [
    "Polo player; wants a car for weekends at the club.",
    "Asked for a two-tone finish inspired by a 1930s design.",
    "Commission is a gift for a 25th wedding anniversary.",
    "Interested in the Aurora and the Solstice.",
])
def test_ordinary_text_is_left_alone(text):
    assert redact([text])[0] == text


def test_embeddings_capture_meaning(embedder):
    v = embedder.encode(["keen sailor who loves the ocean", "enjoys yachts and the sea", "collects modern paintings"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2]


def test_zero_shot_needs_no_labels_and_beats_chance(embedder):
    notes = {
        "nature": "Loves hiking in the mountains and his garden full of roses.",
        "family_legacy": "Buying it for her son's graduation, wants it kept in the family.",
        "heritage": "Restores vintage cars and loves the history of the brand.",
        "art": "Collects sculpture and sits on the board of a modern art museum.",
        "sport": "Plays tennis every weekend and follows Formula racing.",
        "technology": "Wants the latest smartphone connectivity and electric charging at home.",
    }
    p = ZeroShotClassifier(embedder).predict_proba(list(notes.values()))
    assert p.shape == (6, len(THEMES)) and np.allclose(p.sum(1), 1)
    assert np.mean(predict_label(p) == np.array(list(notes))) >= 0.5  # chance = 1/6


def test_supervised_classifier_handles_missing_classes(embedder):
    texts = ["sailing on the ocean", "museum and paintings", "garden and flowers", "gallery opening"]
    clf = EmbeddingClassifier(embedder).fit(texts, ["nature", "art", "nature", "art"])
    p = clf.predict_proba(["a walk in the forest"])
    assert p.shape == (1, len(THEMES)) and p[0, THEMES.index("sport")] == 0


def test_taste_uses_only_notes_written_before_the_order():
    df = pd.DataFrame({"commission_id": ["K1", "K2"], "client_id": ["C1", "C1"],
                       "date": pd.to_datetime(["2023-01-10", "2024-01-10"])})
    notes = pd.DataFrame({"client_id": ["C1", "C1", "C1"],
                          "date": pd.to_datetime(["2022-06-01", "2023-06-01", "2025-01-01"])})
    out = taste_before(df, notes, np.array([0.2, 0.8, 1.0])).set_index("commission_id")
    assert out.at["K1", "taste"] == pytest.approx(0.2)          # only the 2022 note
    assert out.at["K2", "taste"] == pytest.approx(0.5)          # 2022 + 2023, never the 2025 note
    assert out.at["K2", "n_notes_before"] == 2


def test_recommendations_follow_the_evidence(embedder):
    cat = load_catalogue(ROOT / "config" / "bespoke_catalogue.yaml")
    assert set(cat["theme"]) == set(THEMES) and cat["id"].is_unique
    cat_vecs = embedder.encode((cat["title"] + ". " + cat["description"]).tolist())
    notes = pd.DataFrame({"text": ["Asked if an artist could create a gallery piece for the dashboard.",
                                   "Sponsors young painters and visits galleries."]})
    vecs = embedder.encode(notes["text"].tolist())
    probs = ZeroShotClassifier(embedder).predict_proba(vectors=vecs)
    recs = recommend(notes, vecs, probs, cat, cat_vecs)
    assert recs[0]["theme"] == "art"
    assert recs[0]["idea_id"].startswith("ART")
    assert recs[0]["evidence_note"] in notes["text"].tolist()

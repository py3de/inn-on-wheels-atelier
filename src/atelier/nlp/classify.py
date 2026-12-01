"""Which taste theme is a note about? Three approaches, from no labels to some labels.

- ZeroShotClassifier: no labelled notes at all. Compares each note's embedding with a short
  description of every theme and picks the most similar.
- TfidfClassifier: word counts (TF-IDF) + logistic regression. Needs labelled notes; strong when test
  notes reuse the same words, weak when the wording is new.
- EmbeddingClassifier: embeddings + logistic regression. Needs labelled notes; generalises to new
  wording because similar meanings get similar vectors.

All return probabilities with one column per theme, in THEMES order.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

THEMES = ["nature", "family_legacy", "heritage", "art", "sport", "technology"]

# Written once from general knowledge of each theme, NOT copied from the note templates.
THEME_DESCRIPTIONS = {
    "nature": "nature outdoors landscape ocean coast forest garden flowers wildlife trees mountains countryside "
              "environment natural wood leaf stars sky",
    "family_legacy": "family children grandchildren parents father mother wife husband son daughter wedding "
                     "anniversary birth inheritance legacy generations heirloom gift",
    "heritage": "history historic tradition classic vintage antique heritage archive craftsmanship restoration "
                "old era decades original period",
    "art": "art artist painting gallery museum sculpture design colour exhibition collector auction creative "
           "artwork studio",
    "sport": "sport golf tennis racing polo skiing athletic competition club match team fitness speed performance",
    "technology": "technology digital software electric battery connectivity smartphone app innovation "
                  "computer gadgets electronic smart charging",
}


class ZeroShotClassifier:
    name = "zero-shot (no labels)"

    def __init__(self, embedder, temperature: float = 0.05):
        self.embedder, self.temperature = embedder, temperature
        self.theme_vecs = embedder.encode([THEME_DESCRIPTIONS[t] for t in THEMES])

    def fit(self, texts=None, labels=None):
        return self  # nothing to learn

    def predict_proba(self, texts: list[str] | None = None, vectors: np.ndarray | None = None) -> np.ndarray:
        v = vectors if vectors is not None else self.embedder.encode(texts)
        sims = v @ self.theme_vecs.T / self.temperature
        sims -= sims.max(axis=1, keepdims=True)
        p = np.exp(sims)
        return p / p.sum(axis=1, keepdims=True)


class TfidfClassifier:
    name = "TF-IDF + logistic regression"

    def fit(self, texts: list[str], labels: list[str]):
        self.pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                                  LogisticRegression(C=5.0, max_iter=2000))
        self.pipe.fit(texts, labels)
        return self

    def predict_proba(self, texts: list[str], vectors=None) -> np.ndarray:
        return _align(self.pipe.predict_proba(texts), self.pipe.classes_)


class EmbeddingClassifier:
    name = "embeddings + logistic regression"

    def __init__(self, embedder):
        self.embedder = embedder

    def fit(self, texts: list[str] | None, labels: list[str], vectors: np.ndarray | None = None):
        v = vectors if vectors is not None else self.embedder.encode(texts)
        self.model = LogisticRegression(C=2.0, max_iter=2000).fit(v, labels)
        return self

    def predict_proba(self, texts: list[str] | None = None, vectors: np.ndarray | None = None) -> np.ndarray:
        v = vectors if vectors is not None else self.embedder.encode(texts)
        return _align(self.model.predict_proba(v), self.model.classes_)


def _align(p: np.ndarray, classes) -> np.ndarray:
    """Put probability columns in THEMES order (a small labelled set may miss a theme)."""
    out = np.zeros((p.shape[0], len(THEMES)))
    for j, c in enumerate(classes):
        out[:, THEMES.index(c)] = p[:, j]
    return out


def predict_label(p: np.ndarray) -> np.ndarray:
    return np.array(THEMES)[p.argmax(axis=1)]

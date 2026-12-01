"""Turn notes into vectors (embeddings): numbers that capture what a note means.

Default: spaCy word vectors (en_core_web_md), averaged over the note. Small, fast, runs anywhere,
downloads from GitHub. Optional: a sentence-transformer model (better at whole-sentence meaning)
if `sentence-transformers` is installed and Hugging Face is reachable.

Both return L2-normalised vectors, so a dot product is the cosine similarity.
"""
from __future__ import annotations

import numpy as np

from .pii import load_spacy


def _normalise(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norms == 0, 1, norms)


class SpacyEmbedder:
    name = "spacy-word-vectors"

    def __init__(self, model: str = "en_core_web_md"):
        self.nlp = load_spacy(model)

    def encode(self, texts: list[str]) -> np.ndarray:
        # Placeholders like [NAME] carry no meaning: drop them before averaging.
        clean = [t.replace("[NAME]", " ").replace("[PHONE]", " ") for t in texts]
        docs = self.nlp.pipe(clean, batch_size=512, disable=self.nlp.pipe_names)
        vecs = []
        for d in docs:
            words = [tok.vector for tok in d if tok.has_vector and not tok.is_stop and not tok.is_punct]
            vecs.append(np.mean(words, axis=0) if words else np.zeros(self.nlp.vocab.vectors_length))
        return _normalise(np.vstack(vecs).astype(np.float32))


class SentenceTransformerEmbedder:
    name = "sentence-transformer"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.asarray(self.model.encode(texts, batch_size=128, show_progress_bar=False)))


def get_embedder(kind: str = "spacy"):
    if kind == "spacy":
        return SpacyEmbedder()
    if kind in ("st", "sentence-transformer"):
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder: {kind}")

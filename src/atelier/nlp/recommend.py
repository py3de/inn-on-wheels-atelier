"""Personalised bespoke design ideas for client advisors.

For each client: take the top themes from their taste profile, pick the catalogue idea whose
description is most similar (embedding cosine) to what the client actually said, and show the
note that supports it as evidence. The advisor sees WHY an idea is suggested, and only redacted text.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .classify import THEMES


def load_catalogue(path: str | Path = "config/bespoke_catalogue.yaml") -> pd.DataFrame:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = [{"theme": theme, **item} for theme, items in raw.items() for item in items]
    cat = pd.DataFrame(rows)
    unknown = set(cat["theme"]) - set(THEMES)
    if unknown:
        raise ValueError(f"unknown themes in catalogue: {unknown}")
    return cat


def recommend(client_notes: pd.DataFrame, note_vecs: np.ndarray, note_probs: np.ndarray,
              catalogue: pd.DataFrame, cat_vecs: np.ndarray, top_themes: int = 2,
              min_share: float = 0.15) -> list[dict]:
    """client_notes: one client's notes (redacted text in column 'text'), rows aligned with vecs/probs.

    The strongest theme is always shown; further themes only if they make up at least `min_share`
    of the client's profile (weak evidence is better left out than guessed).
    """
    profile = note_probs.mean(axis=0)
    out = []
    for rank, j in enumerate(np.argsort(-profile)[:top_themes]):
        if rank > 0 and profile[j] < min_share:
            break
        theme = THEMES[j]
        best_note = int(np.argmax(note_probs[:, j]))          # the note that speaks most for this theme
        idx = np.flatnonzero(catalogue["theme"].to_numpy() == theme)
        best = idx[np.argmax(cat_vecs[idx] @ note_vecs[best_note])]  # idea closest to what the client said
        out.append({"theme": theme, "theme_share": float(profile[j]), "idea_id": catalogue.at[best, "id"],
                    "idea": catalogue.at[best, "title"], "idea_description": catalogue.at[best, "description"],
                    "evidence_note": client_notes["text"].iloc[best_note]})
    return out

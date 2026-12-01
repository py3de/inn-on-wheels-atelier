"""LLM note reader: Claude classifies the taste theme of redacted advisor notes.

Step 4 found that perfectly read notes would add ~+4% (EUR 0.24M) to targeting, while zero-shot word
vectors read only 48% of new wording correctly. This module measures whether an LLM closes that gap.

    python -m atelier.copilot.llm_notes --sample 300      # needs ANTHROPIC_API_KEY; ~300 short calls

Every answer is cached on disk (keyed by model + note), so re-runs are free. Only REDACTED text is sent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..nlp.classify import THEME_DESCRIPTIONS, THEMES

PROMPT = (
    "Classify this note from a luxury-car client advisor by the client's main personal interest.\n"
    "Themes:\n" + "\n".join(f"- {t}: {THEME_DESCRIPTIONS[t]}" for t in THEMES) +
    "\nAnswer with exactly one theme name from the list, nothing else.\n\nNote: \"{note}\""
)


class LLMNoteClassifier:
    name = "LLM (Claude)"

    def __init__(self, client=None, model: str | None = None, cache_path: str = "data/cache/llm_notes.jsonl"):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("ATELIER_LLM_MODEL", "claude-haiku-5-5")
        self.cache_path = Path(cache_path)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["theme"]

    def classify(self, note: str) -> str:
        key = hashlib.sha256(f"{self.model}|{note}".encode()).hexdigest()
        if key not in self.cache:
            msg = self.client.messages.create(model=self.model, max_tokens=10,
                                              messages=[{"role": "user", "content": PROMPT.replace("{note}", note)}])
            answer = msg.content[0].text.strip().lower().replace(" ", "_")
            theme = next((t for t in THEMES if t in answer), "unknown")
            self.cache[key] = theme
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "theme": theme}) + "\n")
        return self.cache[key]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """One-hot 'probabilities', so it plugs into the same profile code as the other classifiers."""
        out = np.zeros((len(texts), len(THEMES)))
        for i, t in enumerate(texts):
            theme = self.classify(t)
            if theme in THEMES:
                out[i, THEMES.index(theme)] = 1.0
            else:
                out[i] = 1 / len(THEMES)
        return out


def main(argv=None):
    import duckdb

    from ..nlp.classify import ZeroShotClassifier, predict_label
    from ..nlp.embed import SpacyEmbedder
    from ..nlp.pii import redact

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/inn_on_wheels.duckdb")
    ap.add_argument("--sample", type=int, default=300)
    args = ap.parse_args(argv)

    con = duckdb.connect(args.db, read_only=True)
    df = con.execute("""SELECT n.text, g.theme FROM main.advisor_notes n JOIN hidden.ground_truth_notes g USING (note_id)
                        WHERE g.phrase_id >= 4""").df()           # the 'unseen wording' notes from step 4
    con.close()
    df = df.sample(min(args.sample, len(df)), random_state=0)
    texts = redact(df["text"].tolist())
    llm = LLMNoteClassifier()
    p_llm = llm.predict_proba(texts)
    zs = ZeroShotClassifier(SpacyEmbedder()).predict_proba(texts)
    res = {"notes": len(df), "llm_model": llm.model,
           "accuracy_llm": float(np.mean(predict_label(p_llm) == df["theme"].to_numpy())),
           "accuracy_zero_shot_word_vectors": float(np.mean(predict_label(zs) == df["theme"].to_numpy()))}
    print(json.dumps(res, indent=2))
    Path("reports/step5").mkdir(parents=True, exist_ok=True)
    Path("reports/step5/llm_note_reader.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

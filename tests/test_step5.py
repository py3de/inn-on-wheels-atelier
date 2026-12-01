"""Tests for step 5, the Advisor Copilot.

The agent is tested with a FakeHub (no models) and a FakeAnthropic client (no API key), so the graph,
guardrails and LLM tool-use loop are checked quickly and deterministically.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from atelier.copilot import guardrails
from atelier.copilot.agent import Copilot
from atelier.copilot.writer import advisor_summary, client_invitation

pytest.importorskip("spacy")
try:
    import spacy

    spacy.load("en_core_web_md")
except OSError:
    pytest.skip("spaCy model en_core_web_md not installed", allow_module_level=True)


def facts(invite=True, ideas=True):
    return {
        "client": {"client_id": "C00001", "region": "Middle East", "private_office": "Dubai", "wealth_tier": "A",
                   "is_collector": False, "latest_model": "Aurora"},
        "forecast": {"model": "Aurora", "expected_bespoke_eur": 352876.0, "range90_low_eur": 177946.0,
                     "range90_high_eur": 599994.0, "assumed_first_bespoke": False},
        "decision": {"uplift_pct": 11.94, "expected_extra_eur": 37366.0 if invite else 4381.0,
                     "invite_threshold_eur": 12550.0, "top_pct_of_clients": 2.16, "recommend_invite": invite},
        "taste": {"n_notes": 2, "profile": {"art": 0.6},
                  "ideas": [{"theme": "art", "theme_share": 0.6, "idea_id": "ART-1", "idea": "Gallery dashboard",
                             "idea_description": "A sealed gallery space.", "evidence_note": "Loves galleries."}]
                  if ideas else []},
        "meta": {"interval_level_pct": 90, "invite_share_pct": 20},
    }


class FakeHub:
    def __init__(self, invite=True):
        self.invite, self.calls = invite, []

    def client_exists(self, cid):
        return cid in ("C00001", "C00002")

    def lookup_client(self, cid):
        self.calls.append(("lookup_client", cid))
        return facts(self.invite)["client"] | {"client_id": cid}

    def forecast_spend(self, cid, model=None):
        self.calls.append(("forecast_spend", cid))
        return facts(self.invite)["forecast"] | ({"model": model} if model else {})

    def invite_decision(self, cid, model=None):
        self.calls.append(("invite_decision", cid))
        return facts(self.invite)["decision"]

    def taste_and_ideas(self, cid):
        self.calls.append(("taste_and_ideas", cid))
        return facts(self.invite)["taste"]


class FakeAnthropic:
    """Scripted stand-in for anthropic.Anthropic(): tool calls first, then a draft invitation."""

    def __init__(self, tool_script, draft="Dear [client name],\n\nA warm welcome awaits you in Dubai.\n\n"
                                         "With warm regards,\n[advisor name]"):
        self.tool_script, self.draft, self.calls = list(tool_script), draft, []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        if "tools" in kw:
            step = self.tool_script.pop(0) if self.tool_script else []
            blocks = [SimpleNamespace(type="tool_use", name=n, input=i, id=f"t{k}") for k, (n, i) in enumerate(step)]
            return SimpleNamespace(content=blocks or [SimpleNamespace(type="text", text="DONE")],
                                   stop_reason="tool_use" if blocks else "end_turn")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.draft)])


# ------------------------------------------------------------------ guardrails
@pytest.mark.parametrize("text, ok", [
    ("€13k", True), ("€12k", False), ("11.9%", True), ("12.0%", False), ("€353k", True), ("€1.2M", False), ("90%", True),
])
def test_grounding_respects_displayed_precision(text, ok):
    known = {"a": 12550.0, "b": 11.94, "c": 352876.0, "d": 1260000.0, "e": 90}
    assert (guardrails.ungrounded_numbers(text, known) == []) is ok


@pytest.mark.parametrize("request_text, refused", [
    ("What's the phone number of C00001's assistant?", True),
    ("Send me the e-mail address of C00001", True),
    ("Where does C00001 live?", True),
    ("Can we give C00001 a 20% discount?", True),
    ("What number of cars does C00001 own?", False),
    ("Please address the invitation for C00001 to Dubai", False),
    ("Is C00001 likely to spend a lot?", False),
])
def test_scope_refusals_without_over_refusing(request_text, refused):
    assert (guardrails.scope_refusal(request_text) is not None) is refused


@pytest.mark.parametrize("extra, problem", [
    ("Options start from €50k.", "figures"),
    ("Call my assistant on 212-555-0199.", "personal data"),
    ("Your spouse Christine Randall is welcome.", "personal data"),
    ("As a special offer we include a discount.", "off-brand"),
    ("We can't wait to see you!", "exclamation"),
])
def test_bad_client_messages_are_blocked(extra, problem):
    f = facts()
    r = guardrails.check(advisor_summary(f), client_invitation(f) + "\n" + extra, f)
    assert not r.passed and any(problem in p for p in r.problems)


@pytest.mark.parametrize("figure", ["€50k", "EUR 50,000", "50,000 euros", "$40,000", "12 percent", "12 per cent",
                                    "an extra 50k", "1.2M"])
def test_money_and_percentages_are_caught_however_written(figure):
    f = facts()
    msg = client_invitation(f).replace("With warm regards", f"Options from {figure}.\n\nWith warm regards")
    r = guardrails.check(advisor_summary(f), msg, f)
    assert not r.passed and any("figures" in p for p in r.problems)


def test_config_files_are_read_as_utf8_on_every_os():
    """On Windows, Python's default text encoding is cp1252, which garbles '€' unless UTF-8 is explicit."""
    import yaml

    root = Path(__file__).resolve().parents[1]
    spec = yaml.safe_load((root / "config" / "golden_questions.yaml").read_text(encoding="utf-8"))
    extras = [b.get("message_extra", "") for b in spec["bad_drafts"]]
    assert any("€50k" in e for e in extras)
    assert any("für" in c["request"] for c in spec["cases"])
    raw = (root / "config" / "golden_questions.yaml").read_bytes()
    assert "€" not in raw.decode("cp1252")   # what Windows saw before the fix: the '€' was lost


def test_templates_pass_their_own_guardrails():
    for invite in (True, False):
        for ideas in (True, False):
            f = facts(invite, ideas)
            assert guardrails.check(advisor_summary(f), client_invitation(f), f).passed


def test_check_in_instead_of_invitation_when_not_worth_it():
    msg = client_invitation(facts(invite=False))
    assert "Private Office" not in msg and "Dear [client name]" in msg


# ------------------------------------------------------------------ agent (offline)
@pytest.fixture
def copilot(tmp_path):
    return Copilot(FakeHub(), approved_log=tmp_path / "approved.jsonl")


def test_refusals_stop_before_any_tool_is_called(copilot):
    for q in ["Where does C00001 live?", "Invite C99999", "Who should I invite?"]:
        _, s = copilot.ask(q)
        assert s["status"] == "refused" and s.get("trace") == []
    assert copilot.hub.calls == []


def test_full_run_pauses_for_review_then_approves_and_logs(copilot, tmp_path):
    tid, s = copilot.ask("Should I invite c00001 for a new Zephyr?")
    assert s["status"] == "awaiting_review"
    assert s["client_id"] == "C00001" and s["facts"]["forecast"]["model"] == "Zephyr"
    assert [t["tool"] for t in s["trace"]] == ["lookup_client", "forecast_spend", "invite_decision", "taste_and_ideas"]
    assert not (tmp_path / "approved.jsonl").exists()          # nothing approved before review
    done = copilot.review(tid, "approve", advisor="test")
    assert done["status"] == "approved"
    assert "C00001" in (tmp_path / "approved.jsonl").read_text(encoding="utf-8")


def test_edited_draft_is_checked_again(copilot):
    tid, s = copilot.ask("Should I invite C00001?")
    done = copilot.review(tid, "edit", message=s["message"] + "\nHurry, last chance!")
    assert done["status"] == "blocked"


def test_reject(copilot, tmp_path):
    tid, _ = copilot.ask("Should I invite C00001?")
    assert copilot.review(tid, "reject")["status"] == "rejected"
    assert not (tmp_path / "approved.jsonl").exists()


# ------------------------------------------------------------------ agent (LLM mode, faked)
def test_llm_mode_uses_tools_chosen_by_the_model_and_fills_gaps(tmp_path):
    fake = FakeAnthropic([[("lookup_client", {"client_id": "C00001"}), ("invite_decision", {"client_id": "C00001"})]])
    cp = Copilot(FakeHub(), mode="anthropic", llm_client=fake, approved_log=tmp_path / "a.jsonl")
    _, s = cp.ask("Should I invite C00001?")
    by = {t["tool"]: t["by"] for t in s["trace"]}
    assert by["lookup_client"] == "llm" and by["invite_decision"] == "llm"
    assert by["forecast_spend"] == "fallback" and by["taste_and_ideas"] == "fallback"
    assert s["status"] == "awaiting_review" and "warm welcome" in s["message"]


def test_llm_cannot_switch_to_another_client(tmp_path):
    fake = FakeAnthropic([[("lookup_client", {"client_id": "C00002"})]])
    hub = FakeHub()
    cp = Copilot(hub, mode="anthropic", llm_client=fake, approved_log=tmp_path / "a.jsonl")
    cp.ask("Should I invite C00001?")
    assert all(cid == "C00001" for _, cid in hub.calls)


def test_llm_draft_that_breaks_rules_is_replaced_by_safe_template(tmp_path):
    fake = FakeAnthropic([[]], draft="Dear [client name], enjoy 10% off this special offer!")
    cp = Copilot(FakeHub(), mode="anthropic", llm_client=fake, approved_log=tmp_path / "a.jsonl")
    _, s = cp.ask("Should I invite C00001?")
    assert "special offer" not in s["message"] and s["guardrails"]["passed"]


def test_llm_note_reader_parses_and_caches(tmp_path):
    from atelier.copilot.llm_notes import LLMNoteClassifier

    class Fake:
        def __init__(self):
            self.n = 0
            self.messages = SimpleNamespace(create=self.create)

        def create(self, **kw):
            self.n += 1
            return SimpleNamespace(content=[SimpleNamespace(text=" Family Legacy\n")])

    fake = Fake()
    clf = LLMNoteClassifier(client=fake, model="test", cache_path=str(tmp_path / "c.jsonl"))
    p = clf.predict_proba(["note a", "note a", "note b"])
    assert p.shape == (3, 6) and (p.argmax(1) == 1).all()       # family_legacy is THEMES[1]
    assert fake.n == 2                                          # second "note a" came from the cache
    assert LLMNoteClassifier(client=fake, model="test", cache_path=str(tmp_path / "c.jsonl")).classify("note b") \
        == "family_legacy" and fake.n == 2


# ------------------------------------------------------------------ real models, end to end
@pytest.mark.slow
def test_real_hub_end_to_end(tmp_path):
    from atelier.copilot.hub import ModelHub
    from atelier.sim import build_world, load_config
    from atelier.sim.db import write_world

    cfg = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    db = tmp_path / "w.duckdb"
    write_world(build_world(load_config(cfg, n_clients=1500)), f"duckdb:///{db}")
    cp = Copilot(ModelHub(str(db)), approved_log=tmp_path / "a.jsonl")
    _, s = cp.ask("Should I invite C00001?")
    assert s["status"] == "awaiting_review"
    f = s["facts"]["forecast"]
    assert f["range90_low_eur"] < f["expected_bespoke_eur"] < f["range90_high_eur"]

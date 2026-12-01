"""Inn on Wheels - Advisor Copilot (Streamlit).

    streamlit run app/advisor_app.py

Tabs: the copilot (ask, review, approve), the invitation portfolio, and the approval log.
Inn on Wheels is a fictional brand; all data is simulated.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from atelier.copilot.agent import Copilot  # noqa: E402
from atelier.copilot.hub import ModelHub  # noqa: E402

DB = os.environ.get("ATELIER_DB", "data/inn_on_wheels.duckdb")
APPROVED = Path(os.environ.get("ATELIER_APPROVED_LOG", "data/approved_invitations.jsonl"))

st.set_page_config(page_title="Inn on Wheels · Advisor Copilot", page_icon="🚗", layout="wide")


@st.cache_resource(show_spinner="Training the models from steps 2-4 (once)...")
def load_hub() -> ModelHub:
    return ModelHub(DB)


def get_copilot(mode: str) -> Copilot:
    key = f"copilot_{mode}"
    if key not in st.session_state:
        st.session_state[key] = Copilot(load_hub(), mode=mode, approved_log=APPROVED)
    return st.session_state[key]


def eur(x):
    return f"€{x:,.0f}"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("Inn on Wheels")
    st.caption("Advisor Copilot · fictional brand, simulated data")
    if not Path(DB).exists():
        st.error("No database yet. Run: python -m atelier.sim.cli")
        st.stop()
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    mode = st.radio("Mode", ["offline", "anthropic"], index=0,
                    help="offline: fixed plan and templates. anthropic: Claude chooses tools and writes the invitation.",
                    disabled=not has_key)
    if not has_key:
        st.caption("Set ANTHROPIC_API_KEY to enable the Claude mode.")
    advisor = st.text_input("Your name (for the approval log)", "advisor")
    st.divider()
    st.caption("Nothing is ever sent. Drafts wait for your approval, and personal data is removed before any model "
               "sees a note.")

tab_copilot, tab_portfolio, tab_log = st.tabs(["Copilot", "Invitation portfolio", "Approval log"])

# ------------------------------------------------------------------ copilot
with tab_copilot:
    invite_path = Path("reports/step3/invite_list_top20.csv")
    suggestions = pd.read_csv(invite_path)["client_id"].drop_duplicates().head(20).tolist() if invite_path.exists() else []
    c1, c2 = st.columns([3, 1])
    with c2:
        pick = st.selectbox("Top clients to invite (step 3)", ["-"] + suggestions)
    default = f"Should I invite {pick} to the private office, and what should I propose?" if pick != "-" else \
        "Should I invite C00313 to the private office, and what should I propose?"
    with c1:
        request = st.text_input("Ask the copilot", default)
    if st.button("Ask", type="primary"):
        with st.spinner("Looking up the client and running the models..."):
            tid, state = get_copilot(mode).ask(request)
        st.session_state.update(thread=tid, state=state, mode_used=mode)

    state = st.session_state.get("state")
    if state:
        status = state.get("status")
        if status == "refused":
            st.warning(state["refusal"])
        else:
            f = state["facts"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Expected bespoke spend", eur(f["forecast"]["expected_bespoke_eur"]),
                      help=f"90% range {eur(f['forecast']['range90_low_eur'])} to {eur(f['forecast']['range90_high_eur'])}")
            k2.metric("Extra from a visit", eur(f["decision"]["expected_extra_eur"]), f"{f['decision']['uplift_pct']:.1f}%")
            k3.metric("Recommendation", "Invite" if f["decision"]["recommend_invite"] else "Check-in only",
                      f"top {f['decision']['top_pct_of_clients']:.0f}%" if f["decision"]["recommend_invite"] else None)
            k4.metric("Advisor notes used", f["taste"]["n_notes"])

            left, right = st.columns([1, 1])
            with left:
                st.subheader("Summary for you")
                st.text(state["summary"])
                if f["taste"]["ideas"]:
                    st.subheader("Design ideas and evidence")
                    for i in f["taste"]["ideas"]:
                        st.markdown(f"**{i['idea']}** ({i['theme'].replace('_', ' ')}, {i['theme_share']:.0%} of notes)  \n"
                                    f"{i['idea_description']}  \n> {i['evidence_note']}")
                with st.expander("How the copilot got here (tool calls)"):
                    st.dataframe(pd.DataFrame(state["trace"]), hide_index=True, width="stretch")
                with st.expander("Guardrail checks"):
                    st.json(state["guardrails"])
            with right:
                st.subheader("Draft message to the client")
                if status in ("approved", "rejected", "blocked"):
                    {"approved": st.success, "rejected": st.info, "blocked": st.error}[status](f"Status: {status}")
                    if status == "blocked":
                        st.write(state["guardrails"]["problems"])
                text = st.text_area("Edit before approving", state["message"], height=280,
                                    disabled=status != "awaiting_review")
                b1, b2 = st.columns(2)
                if b1.button("Approve", disabled=status != "awaiting_review", type="primary"):
                    action = "edit" if text.strip() != state["message"].strip() else "approve"
                    st.session_state["state"] = get_copilot(st.session_state["mode_used"]).review(
                        st.session_state["thread"], action, message=text, advisor=advisor)
                    st.rerun()
                if b2.button("Reject", disabled=status != "awaiting_review"):
                    st.session_state["state"] = get_copilot(st.session_state["mode_used"]).review(
                        st.session_state["thread"], "reject", advisor=advisor)
                    st.rerun()

# ------------------------------------------------------------------ portfolio
with tab_portfolio:
    m3, m4 = Path("reports/step3/metrics.json"), Path("reports/step4/metrics.json")
    if m3.exists():
        g = json.loads(m3.read_text(encoding="utf-8"))["uplift"]["gain_eur_top20"]
        a = json.loads(m3.read_text(encoding="utf-8"))["ate"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Effect of a visit (AIPW)", f"{a['aipw']['pct_effect']:+.1%}", f"naive {a['naive']['pct_effect']:+.1%}",
                  delta_color="off")
        c2.metric("Extra revenue, top 20% by model", eur(g["DR-learner (ridge)"]),
                  f"{g['DR-learner (ridge)'] / g['Predicted spend (invite big spenders)'] - 1:+.0%} vs big spenders")
        c3.metric("vs random invitations", f"{g['DR-learner (ridge)'] / g['random']:.1f}x")
    else:
        st.info("Run python -m atelier.step3 to see the portfolio view.")
    if invite_path.exists():
        st.subheader("Top 20% of upcoming orders by expected extra euros")
        st.dataframe(pd.read_csv(invite_path), hide_index=True, width="stretch")
    if m4.exists():
        st.caption(f"Taste themes read from notes with {json.loads(m4.read_text(encoding="utf-8"))['embedder']} (step 4).")

# ------------------------------------------------------------------ log
with tab_log:
    if APPROVED.exists():
        log = pd.DataFrame([json.loads(x) for x in APPROVED.read_text(encoding="utf-8").splitlines()])
        st.dataframe(log.sort_values("time", ascending=False), hide_index=True, width="stretch")
    else:
        st.info("No approved drafts yet.")

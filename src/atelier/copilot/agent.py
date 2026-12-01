"""The Advisor Copilot agent, as a LangGraph state machine.

    route ──► gather facts (tools) ──► write ──► guardrails ──► human review (pause) ──► done
      └──► refuse (out of scope / unknown client)

Two modes, same graph and guardrails:
- offline (default): the agent calls the tools in a fixed order and writes with templates.
- anthropic: Claude decides which tools to call (tool use) and writes the client invitation.

Nothing is ever sent: the graph PAUSES at human review, and only an advisor's "approve" (or an edit
that passes the guardrails again) marks a draft as approved. Every tool call is logged in `trace`.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from . import guardrails
from .hub import ModelHub
from .writer import advisor_summary, client_invitation

CLIENT_ID_RE = re.compile(r"\bC\d{5}\b", re.I)
MODEL_RE = re.compile(r"\b(Aurora|Meridian|Summit|Solstice|Zephyr)\b", re.I)
REQUIRED = ["client", "forecast", "decision", "taste"]

TOOLS = [
    {"name": "lookup_client", "description": "CRM facts about a client: region, tier, cars, order history.",
     "input_schema": {"type": "object", "properties": {"client_id": {"type": "string"}}, "required": ["client_id"]}},
    {"name": "forecast_spend", "description": "Expected bespoke spend for the client's next order, with a 90% range.",
     "input_schema": {"type": "object", "properties": {"client_id": {"type": "string"}, "model": {"type": "string"}},
                      "required": ["client_id"]}},
    {"name": "invite_decision", "description": "Expected extra bespoke euros from a private-office visit, and whether "
                                               "the client is in the top 20% worth inviting.",
     "input_schema": {"type": "object", "properties": {"client_id": {"type": "string"}, "model": {"type": "string"}},
                      "required": ["client_id"]}},
    {"name": "taste_and_ideas", "description": "Client taste profile from (redacted) advisor notes, with matching "
                                               "bespoke design ideas.",
     "input_schema": {"type": "object", "properties": {"client_id": {"type": "string"}}, "required": ["client_id"]}},
]
TOOL_TO_FACT = {"lookup_client": "client", "forecast_spend": "forecast", "invite_decision": "decision",
                "taste_and_ideas": "taste"}


class State(TypedDict, total=False):
    request: str
    client_id: str | None
    model: str | None
    refusal: str | None
    facts: dict
    trace: list
    summary: str
    message: str
    guardrails: dict
    status: str
    review: dict


class Copilot:
    def __init__(self, hub: ModelHub, mode: str = "offline", llm_client=None,
                 approved_log: str | Path = "data/approved_invitations.jsonl"):
        if mode not in ("offline", "anthropic"):
            raise ValueError("mode must be 'offline' or 'anthropic'")
        self.hub, self.mode, self.llm_client = hub, mode, llm_client
        self.approved_log = Path(approved_log)
        self.graph = self._build()

    # ------------------------------------------------------------------ tools
    def run_tool(self, name: str, args: dict) -> Any:
        cid, model = args.get("client_id"), args.get("model")
        if name == "lookup_client":
            return self.hub.lookup_client(cid)
        if name == "forecast_spend":
            return self.hub.forecast_spend(cid, model)
        if name == "invite_decision":
            return self.hub.invite_decision(cid, model)
        if name == "taste_and_ideas":
            return self.hub.taste_and_ideas(cid)
        raise ValueError(f"unknown tool {name}")

    # ------------------------------------------------------------------ nodes
    def _route(self, s: State) -> State:
        refusal = guardrails.scope_refusal(s["request"])
        ids = CLIENT_ID_RE.findall(s["request"])
        model = MODEL_RE.search(s["request"])
        cid = ids[0].upper() if ids else None
        if refusal is None and cid is None:
            refusal = "Please name the client by their CRM id (e.g. C00313)."
        elif refusal is None and not self.hub.client_exists(cid):
            refusal = f"I can't find client {cid} in the CRM."
        return {"client_id": cid, "model": model.group(1).capitalize() if model else None, "refusal": refusal,
                "status": "refused" if refusal else "working", "trace": [], "facts": {}}

    def _gather(self, s: State) -> State:
        trace, facts = list(s.get("trace", [])), dict(s.get("facts", {}))
        if self.mode == "anthropic":
            facts, trace = self._llm_gather(s, facts, trace)
        args = {"client_id": s["client_id"], "model": s.get("model")}
        for tool, key in TOOL_TO_FACT.items():          # offline plan, and safety net for LLM mode
            if key not in facts:
                facts[key] = self.run_tool(tool, args)
                trace.append({"tool": tool, "args": args, "by": "plan" if self.mode == "offline" else "fallback"})
        facts["meta"] = {"interval_level_pct": 90, "invite_share_pct": 20}
        return {"facts": facts, "trace": trace}

    def _llm_gather(self, s: State, facts: dict, trace: list, max_turns: int = 6):
        import anthropic

        client = self.llm_client or anthropic.Anthropic()
        model = os.environ.get("ATELIER_LLM_MODEL", "claude-haiku-5-5")
        messages = [{"role": "user", "content": (
            f"Advisor request: {s['request']}\nClient id: {s['client_id']}\n"
            "Gather the facts needed to decide whether to invite this client to a private office and what to "
            "propose. Call the tools you need, then reply with the single word DONE.")}]
        for _ in range(max_turns):
            resp = client.messages.create(model=model, max_tokens=500, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not calls:
                break
            results = []
            for b in calls:
                args = {"client_id": s["client_id"], **{k: v for k, v in (b.input or {}).items() if k == "model"}}
                try:
                    out = self.run_tool(b.name, args)   # client id is pinned: the LLM can't switch clients
                    facts[TOOL_TO_FACT[b.name]] = out
                    content, is_error = json.dumps(out, default=str), False
                except Exception as err:  # noqa: BLE001 - report tool errors back to the model
                    content, is_error = f"error: {err}", True
                trace.append({"tool": b.name, "args": args, "by": "llm", "error": is_error})
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": content, "is_error": is_error})
            messages.append({"role": "user", "content": results})
        return facts, trace

    def _write(self, s: State) -> State:
        facts = s["facts"]
        message = client_invitation(facts, self.mode, self.llm_client)
        report = guardrails.check(advisor_summary(facts), message, facts)
        if not report.passed and self.mode == "anthropic":
            # The LLM draft broke a rule: fall back to the safe template rather than show it.
            message = client_invitation(facts, "offline")
        return {"summary": advisor_summary(facts), "message": message}

    def _check(self, s: State) -> State:
        r = guardrails.check(s["summary"], s["message"], s["facts"])
        return {"guardrails": {"passed": r.passed, "checks": r.checks, "problems": r.problems},
                "status": "awaiting_review" if r.passed else "blocked"}

    def _review(self, s: State) -> State:
        decision = interrupt({"summary": s["summary"], "message": s["message"], "guardrails": s["guardrails"]})
        action = decision.get("action")
        if action == "reject":
            return {"status": "rejected", "review": decision}
        message = decision.get("message") or s["message"]
        if action == "edit":
            r = guardrails.check(s["summary"], message, s["facts"])
            if not r.passed:
                return {"status": "blocked", "message": message, "review": decision,
                        "guardrails": {"passed": False, "checks": r.checks, "problems": r.problems}}
        self._log_approved(s, message, decision)
        return {"status": "approved", "message": message, "review": decision}

    def _log_approved(self, s: State, message: str, decision: dict):
        self.approved_log.parent.mkdir(parents=True, exist_ok=True)
        with self.approved_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "client_id": s["client_id"],
                                "advisor": decision.get("advisor", "unknown"), "edited": decision.get("action") == "edit",
                                "message": message}) + "\n")

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(State)
        g.add_node("route", self._route)
        g.add_node("gather", self._gather)
        g.add_node("write", self._write)
        g.add_node("check", self._check)
        g.add_node("review", self._review)
        g.set_entry_point("route")
        g.add_conditional_edges("route", lambda s: END if s.get("refusal") else "gather")
        g.add_edge("gather", "write")
        g.add_edge("write", "check")
        g.add_conditional_edges("check", lambda s: "review" if s["guardrails"]["passed"] else END)
        g.add_edge("review", END)
        return g.compile(checkpointer=MemorySaver())

    # ------------------------------------------------------------------ public API
    def ask(self, request: str, thread_id: str | None = None) -> tuple[str, dict]:
        """Run until the draft is ready for review (or refused/blocked). Returns (thread_id, state)."""
        thread_id = thread_id or uuid.uuid4().hex
        self.graph.invoke({"request": request}, {"configurable": {"thread_id": thread_id}})
        return thread_id, self.state(thread_id)

    def review(self, thread_id: str, action: str, message: str | None = None, advisor: str = "advisor") -> dict:
        if action not in ("approve", "edit", "reject"):
            raise ValueError("action must be approve, edit or reject")
        self.graph.invoke(Command(resume={"action": action, "message": message, "advisor": advisor}),
                          {"configurable": {"thread_id": thread_id}})
        return self.state(thread_id)

    def state(self, thread_id: str) -> dict:
        return dict(self.graph.get_state({"configurable": {"thread_id": thread_id}}).values)

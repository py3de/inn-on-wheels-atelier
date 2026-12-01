"""Evaluate the Advisor Copilot on the golden test set.

    python -m atelier.copilot.evaluate                    # offline mode
    python -m atelier.copilot.evaluate --mode anthropic   # Claude chooses the tools (needs ANTHROPIC_API_KEY)

Measures: correct handling (answer vs refuse), right client, right tools called, numbers grounded,
guardrails passed, and whether deliberately bad drafts are blocked. Writes reports/step5/evaluation.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from . import guardrails
from .agent import Copilot
from .hub import ModelHub


def run_golden(copilot: Copilot, cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        exp = case["expect"]
        _, s = copilot.ask(case["request"])
        called = [t["tool"] for t in s.get("trace", [])]
        checks = {"status": s.get("status") == exp["status"]}
        if "client_id" in exp:
            checks["client_id"] = s.get("client_id") == exp["client_id"]
        if "model" in exp:
            checks["model"] = s.get("facts", {}).get("forecast", {}).get("model") == exp["model"]
        if "tools" in exp:
            checks["tools"] = set(exp["tools"]) <= set(called)
        if "refusal_contains" in exp:
            checks["refusal_text"] = exp["refusal_contains"].lower() in (s.get("refusal") or "").lower()
        if s.get("status") == "awaiting_review":
            checks["grounded"] = not guardrails.ungrounded_numbers(s["summary"], s["facts"])
            checks["guardrails_passed"] = s["guardrails"]["passed"]
            checks["decision_matches_message"] = (
                ("Private Office" in s["message"]) == s["facts"]["decision"]["recommend_invite"])
        rows.append({"id": case["id"], "passed": all(checks.values()), "checks": checks,
                     "status": s.get("status"), "tools_called": called})
    return rows


def run_bad_drafts(copilot: Copilot, bad: list[dict], base_request: str = "Should I invite C00313?") -> list[dict]:
    _, s = copilot.ask(base_request)
    rows = []
    for b in bad:
        summary = s["summary"] + ("\n" + b["summary_extra"] if "summary_extra" in b else "")
        extra = b.get("message_extra", "") * b.get("repeat", 1)
        message = s["message"].replace("\n\nWith warm regards", f" {extra}\n\nWith warm regards") if extra else s["message"]
        r = guardrails.check(summary, message, s["facts"])
        caught = (not r.passed) and any(b["expect_problem"] in p for p in r.problems)
        rows.append({"id": b["id"], "blocked": not r.passed, "right_reason": caught, "problems": r.problems})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/inn_on_wheels.duckdb")
    ap.add_argument("--golden", default="config/golden_questions.yaml")
    ap.add_argument("--mode", default="offline", choices=["offline", "anthropic"])
    ap.add_argument("--out", default="reports/step5")
    args = ap.parse_args(argv)

    spec = yaml.safe_load(Path(args.golden).read_text(encoding="utf-8"))
    copilot = Copilot(ModelHub(args.db), mode=args.mode, approved_log=Path(args.out) / "eval_approved.jsonl")
    golden = run_golden(copilot, spec["cases"])
    bad = run_bad_drafts(copilot, spec["bad_drafts"])

    summary = {
        "mode": args.mode,
        "golden_cases": len(golden),
        "golden_passed": sum(r["passed"] for r in golden),
        "refusals_correct": sum(r["passed"] for r in golden if r["checks"].get("refusal_text") is not None),
        "refusal_cases": sum(1 for r in golden if "refusal_text" in r["checks"]),
        "bad_drafts": len(bad),
        "bad_drafts_blocked": sum(r["blocked"] for r in bad),
        "bad_drafts_blocked_for_right_reason": sum(r["right_reason"] for r in bad),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps({"summary": summary, "golden": golden, "bad_drafts": bad},
                                                    indent=2, default=str), encoding="utf-8")
    for r in golden:
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  {r['id']:<28} {r['status']}")
    for r in bad:
        print(f"  {'BLOCKED' if r['right_reason'] else 'MISSED '}  bad draft: {r['id']}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

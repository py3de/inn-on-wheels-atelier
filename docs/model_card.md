# Model card: Inn on Wheels Advisor Copilot

> **Inn on Wheels is a fictional luxury car brand. All data is simulated.** This card describes how the
> system would be documented for a real deployment.

## What it does
An assistant for client advisors. Given a request such as *"Should I invite C00313 to the private office?"*, it:
1. looks up the client in the CRM
2. forecasts bespoke spend for the next order, with a 90% range (step 2)
3. estimates the extra euros a private-office visit would bring, and whether the client is in the top 20% (step 3)
4. reads the client's taste from redacted advisor notes and suggests design ideas, with the supporting note (step 4)
5. drafts an invitation, or a light check-in if an invitation isn't worth it, **for the advisor to approve**

It never sends anything. Every draft waits for an advisor's approve / edit / reject.

## Intended use
- **Users:** client advisors and their managers (Sales, Aftersales, Brand).
- **Use:** prioritising and personalising private-office invitations.
- **Not for:** pricing or discount decisions, credit or eligibility decisions, contacting clients automatically,
  or any decision about a person without an advisor's judgement.

## Models and data
| Component | Method | Trained on |
|---|---|---|
| Spend forecast | LightGBM on log spend, split-conformal 90% intervals | Orders 2022 to mid-2025; calibrated on the last 12 months |
| Visit effect | Ridge DR-learner (doubly robust), cross-fitted LightGBM nuisance models | All orders |
| Invite rule | Rank by expected extra euros; invite the top 20% | Threshold from the last 12 months |
| Taste | spaCy word vectors, zero-shot theme matching | No labels |
| Agent | LangGraph state machine; optional Claude tool use | n/a |

Only observed CRM tables are used. Features use only information from *before* each order.

## Measured performance (simulated data, graded against hidden ground truth)
- **Spend forecast:** median error ≈ 25% of bespoke value; 90% intervals cover the truth 91–93% of the time.
- **Visit effect:** estimated +10.6% vs true +7.9%. **Known bias:** confounders the CRM doesn't record
  (continuous wealth, engagement). Individual uplift estimates in the copilot (≈ 12%) inherit this bias, so
  treat them as a **ranking signal, not an exact promise**.
- **Targeting:** top 20% by the model earns +10% more extra revenue than inviting the biggest spenders, and 2.2× random.
- **Taste:** 48% of notes with unseen wording read correctly (chance 17%); client profiles correlate 0.48 with true taste.
- **Copilot:** 15/15 golden requests handled correctly (including 6 refusals and 3 must-not-refuse cases);
  9/9 deliberately bad drafts blocked for the right reason (offline mode).

## Guardrails
- **Privacy:** names and phone numbers are redacted from notes before any model or LLM sees them
  (< 0.1% slip through on test data). Client names are never in the system: drafts use `[client name]`.
- **Grounding:** every euro amount or percentage in the advisor summary must round-match a tool result.
- **Client messages:** no prices, percentages, discounts, urgency or exclamation marks; at most 150 words.
- **Scope:** requests for contact details or discounts are refused. The LLM can't switch to another client:
  the client id is pinned by the system.
- **Fallbacks:** if an LLM-written draft breaks a rule, the safe template is used instead. If the LLM skips a
  tool, the system calls it.
- **Human-in-the-loop:** edits are re-checked before approval; approvals are logged with advisor and time.

## Privacy and GDPR considerations (for a real deployment)
- **Lawful basis and transparency:** clients should be told their interactions inform personalised service
  (privacy notice), with a documented legitimate-interest assessment.
- **Data minimisation:** only redacted note text reaches an LLM; no names, contact details or financial data.
- **No solely automated decisions:** an advisor decides every invitation (GDPR Art. 22).
- **Retention:** cached LLM outputs (`data/cache/`) and approval logs need a retention period and deletion process.
- **Third-party processing:** using an external LLM API requires a data processing agreement and checking where
  data is processed.

## Known limitations
- Effect estimates are biased by unrecorded confounders; a **randomised invitation test** is needed to confirm
  the targeting value before relying on it.
- Taste reading is moderate; zero-shot over-predicts "heritage". An LLM note reader (`python -m
  atelier.copilot.llm_notes`) is the measured next step.
- Offline mode uses a fixed plan, so its golden-set score mainly checks routing and guardrails. The golden set is
  most informative for the Claude mode.
- Simulated data: real client behaviour will differ. Every assumption is listed in `config/default.yaml`.

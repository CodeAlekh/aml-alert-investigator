"""The challenger agent: checks a recommended close before a person sees it. It can object, never close."""

import json
import logging
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from aml_alert_investigator.agents.agent import KeyFact, make_ctx, run_agent

log = logging.getLogger(__name__)

MAX_CALLS = 6
IF_UNSURE = "If the close depends on a claim you could not confirm, answer 'unsupported' and name the claim."

SYSTEM_PROMPT = """You are a senior anti-money-laundering analyst. A colleague investigated this case and recommends closing it. Decide whether the close holds up.

What you get:
- The colleague's report. It cites evidence IDs (E1, E2, ...). Open one with get_evidence when you want to check a claim.
- The same tools the colleague had. Every new result gets its own ID (C1, C2, ...).

How to work:
1. Find the claims the close depends on: the ones that would change the recommendation if they were wrong.
2. Check those claims against the evidence. Is each one shown by the data, or assumed?
3. Look at what the colleague did not check, where the answer could change the recommendation. Do not repeat work that was already done well.
4. Compare the two explanations, ordinary activity and laundering. For each, ask what you would expect to see in the payments if it were true, and whether you see it.
5. Stop when more checking would not change your verdict.

The three verdicts:
- close_stands: the facts fit the ordinary explanation at least as well as laundering, and you found no specific fact that the ordinary explanation fails to fit.
- contradicted: you found specific facts that suggest laundering, and they fit it better than the ordinary explanation.
- unsupported: a claim the close depends on is wrong or not shown by the evidence, and without it you cannot tell which explanation fits better. Name the claim.

Your job is to get the case right, not to disagree. Blocking a good close wastes an investigator's time, and confirming a bad one lets laundering through. A small error in the report that does not affect the recommendation is not a reason to block it.

A rule match alone is not suspicious: many ordinary accounts match. Judge only what is known at as_of. Money that has not moved on yet is not evidence either way.

For each key fact, cite the IDs it comes from. In your reasoning, name the fact that decided your verdict."""


class ChallengeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["close_stands", "contradicted", "unsupported"]
    key_facts: list[KeyFact]
    reasoning: str


def _not_challenged(stop_reason: str, problem: str) -> dict:
    """The challenger failed, so no conclusion on this"""
    return {"verdict": "not_challenged", "key_facts": [], "reasoning": problem, "stop_reason": stop_reason}


def challenge(case: pd.Series, result: dict, tx, accounts, alerts, client, model: str, verbose=False,
              decisions=None) -> dict:
    try:
        return _challenge(case, result, tx, accounts, alerts, client, model, verbose, decisions)
    except Exception as e:
        log.exception("challenger failed on case %s", case.get("case_id"))
        return _not_challenged("error", f"{type(e).__name__}: {e}")


def _challenge(case: pd.Series, result: dict, tx, accounts, alerts, client, model: str, verbose: bool,
               decisions) -> dict:
    report = {"key_facts": result["key_facts"], "reasoning": result["reasoning"]}
    run = run_agent(
        client, model, SYSTEM_PROMPT, ChallengeAnswer,
        first_message=(
            f"Case {case['case_id']}: account {case['account']}, alerts from rules {list(case['rules'])}, "
            f"investigated as of {case['as_of']}.\n\n"
            f"The colleague's report (recommends close):\n{json.dumps(report)}\n\n"
            f"You have {MAX_CALLS} model calls; several tools can be called in one reply."
        ),
        ctx=make_ctx(case, tx, accounts, alerts, decisions),
        max_calls=MAX_CALLS, if_unsure=IF_UNSURE,
        id_prefix="C", earlier_evidence=result["evidence"], verbose=verbose,
    )
    if run["answer"] is None:
        answer = _not_challenged(run["stop_reason"], run["problem"])
    else:
        answer = {**run["answer"], "stop_reason": "final"}
    return {**answer, "evidence": run["evidence"], "n_model_calls": run["n_model_calls"], "n_tool_calls": run["n_tool_calls"], "usage": run["usage"]}

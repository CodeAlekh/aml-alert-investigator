"""The investigator agent: investigates a case and recommends close, escalate or needs_human."""

import logging
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from aml_alert_investigator.agents.agent import KeyFact, make_ctx, run_agent

log = logging.getLogger(__name__)

MAX_CALLS = 8
IF_UNSURE = (
    "If you cannot tell which explanation fits better, or a check you needed could "
    "not be done, answer 'needs_human' rather than guess."
)

SYSTEM_PROMPT = (
    "You are an anti-money-laundering analyst. Investigate the alert using the tools, "
    "then recommend close, escalate or needs_human. Base every fact on tool results. "
    "Every successful tool result has an evidence_id (E1, E2, ...): for each key fact, cite the "
    "evidence IDs it comes from. Cite only IDs you were given.\n\n"
    "An alert means a rule matched. Many ordinary accounts match, so the match alone is not "
    "suspicious. What you find out about the payments and the accounts behind them can be.\n\n"
    "- close: you found nothing specific that suggests laundering, or what you found has an "
    "ordinary explanation that the evidence supports.\n"
    "- escalate: you found specific facts that suggest laundering, and they fit it better than "
    "any ordinary explanation.\n"
    "- needs_human: you found specific facts that suggest laundering, but cannot tell whether "
    "laundering or an ordinary explanation fits better, or a check you needed could not be done.\n\n"
    "Judge only what is known at as_of. Money that has not moved on yet is not evidence either "
    "way. In your reasoning, say what later activity would change your recommendation."
)


class InvestigationAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recommendation: Literal["close", "escalate", "needs_human"]
    key_facts: list[KeyFact]
    reasoning: str


def _needs_human(stop_reason: str, reason: str) -> dict:
    """The result when the agent can't give a valid answer: never a guess, always a human."""
    return {
        "recommendation": "needs_human",
        "key_facts": [],
        "reasoning": reason,
        "stop_reason": stop_reason,
    }


def _result(answer: dict, evidence: dict, n_model_calls: int | None,
            n_tool_calls: int | None, usage: dict | None = None) -> dict:
    return {**answer, "evidence": evidence, "n_model_calls": n_model_calls, "n_tool_calls": n_tool_calls,
            "usage": usage}


def investigate(case: pd.Series, tx, accounts, alerts, client, model: str, verbose=False, decisions=None) -> dict:
    try:
        return _investigate(case, tx, accounts, alerts, client, model, verbose, decisions)
    except Exception as e:
        log.exception("case %s failed", case.get("case_id"))
        return _result(_needs_human("error", f"{type(e).__name__}: {e}"), {}, None, None)


def _investigate(case: pd.Series, tx, accounts, alerts, client, model: str, verbose: bool, decisions) -> dict:
    run = run_agent(
        client, model, SYSTEM_PROMPT, InvestigationAnswer,
        first_message=(
            f"Case {case['case_id']}: account {case['account']}, "
            f"alerts from rules {list(case['rules'])}, investigated as of {case['as_of']}. "
            f"You have {MAX_CALLS} model calls; several tools can be called in one reply."
        ),
        ctx=make_ctx(case, tx, accounts, alerts, decisions),
        max_calls=MAX_CALLS, if_unsure=IF_UNSURE, verbose=verbose,
    )
    if run["answer"] is None:
        answer = _needs_human(run["stop_reason"], run["problem"])
    else:
        answer = {**run["answer"], "stop_reason": "final"}
    return _result(answer, run["evidence"], run["n_model_calls"], run["n_tool_calls"], run["usage"])

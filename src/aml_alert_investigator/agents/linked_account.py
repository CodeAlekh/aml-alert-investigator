""" Works out one linked account's part in an escalated case."""

import json
import logging
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aml_alert_investigator.agents.agent import KeyFact, make_ctx, run_agent
from aml_alert_investigator.agents.tools import get_transactions

log = logging.getLogger(__name__)

MAX_CALLS = 6
IF_UNSURE = "If the facts fit more than one role, answer 'unclear' and say in unknowns what is missing."

SYSTEM_PROMPT = """You are an anti-money-laundering investigator. A person has escalated a case because activity on one account, the main account, looks suspicious. It is a suspicion, not a proven crime.

A colleague chose one linked account for you to investigate. It paid the main account or was paid by it. Most accounts linked to a suspicious account are ordinary customers, suppliers or employers, so showing that this one is ordinary is as useful as showing that it is not.

Your job: find out what part this account plays. Your answer will be used to write a report on where the money came from, where it went, and how the parties are connected.

What you get:
- The case report. It cites evidence IDs (E1, C1, ...). Open one with get_evidence when you need it.
- Why your colleague chose this account, and their question. The reason is their idea, not a finding: check it.
- The payments between the two accounts. Explain them; do not look them up again.
- Tools that work on any account. Every new result gets its own ID. They show payments, who owns each account and earlier alerts. They do not show names, invoices, line of business or the purpose of a payment.

Answer your colleague's question first. Then cover these:
1. Who holds this account, and is there any link to the main account's owner or the other parties?
2. What passed between it and the main account?
3. Where did that money come from before, or go next?
4. What does this account usually do, and do these payments fit that?

Then choose the role that fits the facts:
- source: it paid the main account, and the money is not seen arriving from somewhere else shortly before.
- pass_through: it received money and sent a similar amount on soon after, and the main account is on one side of that.
- destination: it received money from the main account, and kept it although there was time to move it on.
- unrelated: its payments with the main account have an ordinary explanation that the evidence supports.
- unclear: the facts fit more than one role, or there is too little to tell.

A role describes how the money moved. It does not say that anyone did something wrong.

Judge only what is known at as_of. Money that has not moved on yet is not evidence either way. Similar amounts and close times do not prove it is the same money, so say 'similar amount', not 'the same money'.

Cite the evidence IDs for every key fact. If you cannot answer a question, put it in unknowns instead of guessing. Stop when more checking would not change the role or answer an open question."""


class LinkedAccountAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key_facts: list[KeyFact]
    unknowns: list[str] = Field(description="What you could not find out, and why it matters.")
    innocent_explanation: str = Field(description="The most likely ordinary explanation, and how well the facts fit it.")
    reasoning: str = Field(description="Why the role fits the facts better than the other roles.")
    role: Literal["source", "pass_through", "destination", "unrelated", "unclear"]


def _failed(stop_reason: str, problem: str) -> dict:
    return {
        "key_facts": [],
        "unknowns": [f"This account was not investigated: {problem}"],
        "innocent_explanation": "",
        "reasoning": "",
        "role": "unclear",
        "stop_reason": stop_reason,
    }


def case_report(state: dict) -> dict:
    """What triage found and why a person escalated it, without the long evidence."""
    report = {
        "investigator": {"key_facts": state["result"]["key_facts"], "reasoning": state["result"]["reasoning"]},
        "why_a_person_escalated": state["human_decision"]["reason"],
    }
    challenge = state.get("challenge")
    if challenge is not None:
        report["challenger"] = {"key_facts": challenge["key_facts"], "reasoning": challenge["reasoning"]}
    return report


def investigate_linked_account(
    linked_account: str,
    reason: str,
    question: str,
    case: pd.Series,
    state: dict,
    tx,
    accounts,
    alerts,
    client,
    model: str,
    id_prefix: str = "L1-",
    decisions=None
) -> dict:
    """state means what the workflow saved for this case (result, challenge, human_decision)."""
    try:
        answer = _investigate(linked_account, reason, question, case, state, tx, accounts, alerts, client, model, id_prefix, decisions)
    except Exception as e:
        log.exception("linked account %s failed", linked_account)
        answer = _failed("error", f"{type(e).__name__}: {e}")
    return {"account": linked_account, **answer}


def _investigate(
    linked_account: str, # The account to investigate
    reason: str, # why the Pick agent chose it
    question: str, # what the Pick agent wants to know
    case: pd.Series,
    state: dict,
    tx,
    accounts,
    alerts,
    client,
    model: str,
    id_prefix: str,
    decisions
) -> dict:
    ctx = make_ctx(case, tx, accounts, alerts, decisions)

    first_day = ctx["tx"]["ts"].min().strftime("%Y-%m-%d")
    search = {"account": linked_account, "counterparty": case["account"], "start": first_day}
    payments = get_transactions(ctx["tx"], ctx["as_of"], **search, limit=100)
    # Giving initial data as a simualted tool call. 
    payments_id = f"{id_prefix}0"
    payments_evidence = {payments_id: {"tool": "get_transactions", "input": search, "result": payments}}

    case_evidence = dict(state["result"]["evidence"])
    if state.get("challenge") is not None:
        case_evidence.update(state["challenge"]["evidence"])

    run = run_agent(
        client, model, SYSTEM_PROMPT, LinkedAccountAnswer,
        first_message=(
            f"Case {case['case_id']}, investigated as of {case['as_of']}.\n"
            f"Main account: {case['account']}\n"
            f"Linked account to investigate: {linked_account}\n"
            f"Why your colleague chose it: {reason}\n"
            f"Your colleague's question: {question}\n\n"
            f"The case report:\n{json.dumps(case_report(state))}\n\n"
            f"Payments between the two accounts, seen from the linked account "
            f"('in' = it received, 'out' = it paid), evidence ID {payments_id}:\n{json.dumps(payments)}\n\n"
            f"You have {MAX_CALLS} model calls; several tools can be called in one reply."
        ),
        ctx=ctx, max_calls=MAX_CALLS, if_unsure=IF_UNSURE,
        id_prefix=id_prefix, earlier_evidence={**case_evidence, **payments_evidence},
    )
    if run["answer"] is None:
        answer = _failed(run["stop_reason"], run["problem"])
    else:
        answer = {**run["answer"], "stop_reason": "final"}
    return {
        **answer,
        "evidence": {**payments_evidence, **run["evidence"]},
        "n_model_calls": run["n_model_calls"],
        "n_tool_calls": run["n_tool_calls"],
        "usage": run["usage"]
    }

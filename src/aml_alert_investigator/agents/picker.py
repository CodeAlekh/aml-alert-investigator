"""The Pick agent: chooses which linked accounts to investigate in an escalated case.

list_linked_accounts() is plain code: it looks up the accounts that the agent chooses from.
"""

import json
import logging

import pandas as pd
from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, Field

from aml_alert_investigator.agents.agent import make_ctx
from aml_alert_investigator.agents.linked_account import case_report
from aml_alert_investigator.data.currency import to_usd

log = logging.getLogger(__name__)

MAX_LISTED = 15   # in each direction
MAX_PICKS = 5

SYSTEM_PROMPT = f"""You are an anti-money-laundering investigator. A person has escalated a case because activity on one account, the main account, looks suspicious. It is a suspicion, not a proven crime.

The accounts listed below paid the main account or were paid by it. Most accounts linked to a suspicious account are ordinary customers, suppliers or employers. Being on the list means nothing by itself.

Your job: choose the accounts, at most {MAX_PICKS}, that are most worth investigating next. Each will be investigated by a colleague, and the results will be used to write a report on where the money came from, where it went, and how the parties are connected.

How to choose:
1. Read the case report. What exactly looks suspicious, and what is still unknown?
2. For each account, ask: would knowing more about it make the suspicion clearly stronger or weaker?
3. Choose the accounts where the answer matters most.

Things that can help you judge. None is a reason by itself:
- how much of the money it moved, and in which direction
- how it differs from the other accounts in this case
- whether it shares an owner with another party
- whether it is typical of a group; one or two can represent the group
- earlier alerts, which only mean that a rule matched

For each choice, explain how it relates to the suspicion in this case. Choose fewer than {MAX_PICKS} if fewer matter.

Also give one question for your colleague. They can see payments, who owns each account and earlier alerts. They cannot see names, invoices, line of business or the purpose of a payment. Ask one short question that payments or ownership can answer."""


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account: str = Field(description="The account ID ('bank:number'), exactly as in the list.")
    reason: str = Field(description="How this account relates to the suspicion in this case.")
    question: str = Field(description="One question for the colleague who investigates this account.")


class PickAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    picks: list[Pick] = Field(min_length=1, max_length=MAX_PICKS)


def pick_accounts(case: pd.Series, state: dict, tx, accounts, alerts, client, model: str) -> dict:
    """state means what the workflow saved for this case (result, challenge, human_decision)."""
    try:
        return _pick(case, state, tx, accounts, alerts, client, model)
    except Exception as e:
        log.exception("picking accounts failed for case %s", case.get("case_id"))
        return _failed("error", f"{type(e).__name__}: {e}")


def _failed(stop_reason: str, problem: str) -> dict:
    return {"picks": [], "stop_reason": stop_reason, "problem": problem}


def _pick(case: pd.Series, state: dict, tx, accounts, alerts, client, model: str) -> dict:
    ctx = make_ctx(case, tx, accounts, alerts)
    linked = list_linked_accounts(ctx["tx"], accounts, alerts, ctx["as_of"], case["account"])

    response = client.messages.create(
        model=model, max_tokens=16000, system=SYSTEM_PROMPT,
        output_config={"format": {"type": "json_schema", "schema": transform_schema(PickAnswer)}},
        messages=[{"role": "user", "content": (
            f"Case {case['case_id']}, investigated as of {case['as_of']}.\n"
            f"Main account: {case['account']}\n\n"
            f"The case report:\n{json.dumps(case_report(state))}\n\n"
            f"The linked accounts, at most {MAX_LISTED} in each direction, largest totals first:\n{json.dumps(linked)}"
        )}],
    )
    text = next((block.text for block in response.content if block.type == "text"), "")
    answer = PickAnswer.model_validate_json(text)

    allowed = set()
    for row in linked["paid_the_main_account"]["accounts"] + linked["paid_by_the_main_account"]["accounts"]:
        allowed.add(row["account"])

    # Keep only accounts from our list
    picks = []
    for pick in answer.picks:
        if pick.account in allowed:
            picks.append(pick.model_dump())
            allowed.remove(pick.account)
    if not picks:
        return _failed("bad_answer", "none of the chosen accounts is on the list")

    evidence = {"P1": {"tool": "list_linked_accounts", "input": {"account": case["account"]}, "result": linked}}
    return {"picks": picks, "stop_reason": "final", "problem": None, "evidence": evidence}


def list_linked_accounts(tx: pd.DataFrame, accounts: pd.DataFrame, alerts: pd.DataFrame, as_of, account: str) -> dict:
    """The accounts that paid this account and the accounts it paid"""
    as_of = pd.Timestamp(as_of)
    # Only past payments and no self-transfers
    past = tx[(tx["ts"] <= as_of) & (tx["from_account"] != tx["to_account"])]

    money_in = past[past["to_account"] == account]
    money_in = money_in.assign(
        linked=money_in["from_account"], amount=money_in["amount_received"], currency=money_in["receiving_currency"],
    )
    money_out = past[past["from_account"] == account]
    money_out = money_out.assign(
        linked=money_out["to_account"], amount=money_out["amount_paid"], currency=money_out["payment_currency"],
    )

    paid_main = _summarise(money_in)
    paid_by_main = _summarise(money_out)
    rows = paid_main["accounts"] + paid_by_main["accounts"]
    _add_background(rows, past, accounts, alerts, as_of, account)
    return {
        "paid_the_main_account": paid_main,
        "paid_by_the_main_account": paid_by_main,
    }


def _summarise(payments: pd.DataFrame) -> dict:
    payments = payments.assign(usd=to_usd(payments["amount"], payments["currency"]))
    totals = payments.groupby("linked")["usd"].sum().sort_values(ascending=False)

    rows = []
    for linked, usd in totals.head(MAX_LISTED).items():
        own = payments[payments["linked"] == linked]
        rows.append({
            "account": str(linked),
            "total_usd": round(float(usd), 2),
            "n_payments": len(own),
            "n_different_amounts": int(own["amount"].nunique()),
            "first": own["ts"].min().isoformat(),
            "last": own["ts"].max().isoformat(),
            "currencies": sorted(own["currency"].unique().tolist()),
            "payment_formats": sorted(own["payment_format"].unique().tolist()),
        })
    return {
        "n_accounts": len(totals),
        "n_left_out": max(len(totals) - MAX_LISTED, 0),
        "total_usd": round(float(totals.sum()), 2),
        "accounts": rows,
    }


def _add_background(rows: list[dict], past: pd.DataFrame, accounts: pd.DataFrame, alerts: pd.DataFrame,
                    as_of: pd.Timestamp, main_account: str) -> None:
    """Add to each row: the owner, its payments with everyone else, and its earlier alerts."""
    listed = {row["account"] for row in rows}

    known = accounts[accounts["account"].isin(listed | {main_account})].drop_duplicates("account")
    owners = known.set_index("account")["entity_id"].to_dict()
    owner_types = known.set_index("account")["entity_type"].to_dict()

    from_listed = past["from_account"].isin(listed) & (past["to_account"] != main_account)
    to_listed = past["to_account"].isin(listed) & (past["from_account"] != main_account)
    other = past[from_listed | to_listed]
    other = other.assign(usd=to_usd(other["amount_paid"], other["payment_currency"]))

    alert_counts = alerts[alerts["as_of"] <= as_of]["account"].value_counts()

    for row in rows:
        linked = row["account"]
        owner = owners.get(linked)
        same_owner = []
        for a in owners:
            if a != linked and owner is not None and owners[a] == owner:
                same_owner.append(a)

        own = other[(other["from_account"] == linked) | (other["to_account"] == linked)]
        row["owner"] = owner
        row["owner_type"] = owner_types.get(linked)
        row["same_owner_as"] = sorted(same_owner)
        row["n_other_payments"] = len(own)
        row["largest_other_payment"] = None
        if len(own) > 0:
            largest = own.sort_values("usd").iloc[-1]
            row["largest_other_payment"] = {
                "usd": round(float(largest["usd"]), 2),
                "direction": "paid out" if largest["from_account"] == linked else "received",
            }
        row["n_earlier_alerts"] = int(alert_counts.get(linked, 0))

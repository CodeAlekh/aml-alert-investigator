from typing import Literal

from anthropic import transform_schema
from anthropic.types import ToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aml_alert_investigator.agents.tools import (
    follow_money,
    get_account_profile,
    get_daily_activity,
    get_alert_history,
    get_counterparties,
    get_customer_accounts,
    get_transactions,
)

# Every account ID is "bank:number"
ACCOUNT_PATTERN = r"^\d+:[0-9A-F]+$"
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"
ACCOUNT_DESCRIPTION = "Account ID in the format 'bank:number', e.g. '11813:8024B0870'."


#  Pydantic Models
class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

class GetTransactionsInput(ToolInput):
    account: str = Field(pattern=ACCOUNT_PATTERN, description=ACCOUNT_DESCRIPTION)
    direction: Literal["in", "out", "both"] = Field(
        description="'in' = payments received, 'out' = payments sent, 'both' = all."
    )
    counterparty: str | None = Field(
        default = None,
        pattern = ACCOUNT_PATTERN,
        description=(
            "Optional. Only payments between the account and this counterparty account ID "
            "('bank:number'). Leave out to get all counterparties."
        ),
    )
    start: str | None = Field(
        default=None,
        pattern=DATE_PATTERN,
        description="Optional. First day to include, e.g. '2022-09-03'. Leave out start and end for the last 48 hours.",
    )
    end: str | None = Field(
        default=None,
        pattern=DATE_PATTERN,
        description="Optional. Last day to include, e.g. '2022-09-05'. Leave out to search up to as_of.",
    )
    min_usd: float | None = Field(
        default=None, ge=0, description="Optional. Only payments of at least this many US dollars."
    )
    max_usd: float | None = Field(
        default=None, ge=0, description="Optional. Only payments of at most this many US dollars."
    )
    payment_format: Literal["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"] | None = Field(
        default=None, description="Optional. Only payments made this way."
    )

class GetDailyActivityInput(ToolInput):
    account: str = Field(pattern=ACCOUNT_PATTERN, description=ACCOUNT_DESCRIPTION)

class GetCounterpartiesInput(ToolInput):
    account: str = Field(pattern=ACCOUNT_PATTERN, description=ACCOUNT_DESCRIPTION)
    direction: Literal["in", "out"] = Field(
        description="'in' = who paid this account; 'out' = who this account paid."
    )

class FollowMoneyInput(ToolInput):
    account: str = Field(pattern=ACCOUNT_PATTERN, description=ACCOUNT_DESCRIPTION)
    direction: Literal["in", "out"] = Field(
        description="'out' = where money sent by this account went; 'in' = where money it received came from."
    )
    start: str = Field(pattern=DATE_PATTERN, description="First day of this account's payments to follow, e.g. '2022-09-05'.")
    end: str = Field(pattern=DATE_PATTERN, description="Last day of this account's payments to follow, e.g. '2022-09-06'.")

class GetAccountProfileInput(ToolInput):
    account: str = Field(pattern=ACCOUNT_PATTERN, description=ACCOUNT_DESCRIPTION)

class GetCustomerAccountsInput(ToolInput):
    account: str = Field(pattern=ACCOUNT_PATTERN, description=ACCOUNT_DESCRIPTION)

class GetAlertHistoryInput(ToolInput):
    account: str = Field(pattern=ACCOUNT_PATTERN, description=ACCOUNT_DESCRIPTION)

TOOLS: list[ToolParam] = [
    {
        "name": "get_counterparties",
        "description": (
            "WHAT IT RETURNS: the accounts that sent money to the given account (direction 'in') "
            "or received money from it (direction 'out') in the 48 hours before the case's as_of "
            "time. One entry per counterparty, with these fields:\n"
            "- account: the counterparty's account ID.\n"
            "- first_seen: time of the first payment in this direction between the two accounts.\n"
            "- n_payments_recent: number of payments in the 48 hours.\n"
            "- amount_recent_usd: total of those payments, converted to US dollars. This is an "
            "estimate made with fixed exchange rates.\n"
            "- currencies: the currencies those payments were made in (almost always one).\n"
            "- n_payments_before: number of payments in this direction before the 48 hours.\n"
            "- is_new: true if n_payments_before is 0.\n"
            "Also: n_counterparties (all counterparties in the 48 hours), n_new (how many are "
            "new), truncated (true if more than 20 exist and only the top 20 are listed), "
            "history_starts (the first time in the data).\n"
            "USE IT FOR: seeing who the money comes from or goes to, how it is divided between them, and "
            "whether they had payments before. Works for any account, including a counterparty found "
            "in another result.\n"
            "WATCH OUT FOR:\n"
            "- is_new looks only at earlier payments in the same direction, and only since "
            "history_starts. Close to the start of the data it is true for almost every counterparty.\n"
            "- amount_recent_usd is very close to the real value but not exact. Use it to add and "
            "compare amounts. For the original amounts, use get_transactions. The list is sorted by "
            "amount_recent_usd, largest first.\n"
            "- Payments from an account to itself are excluded.\n"
            "- If the account has no payments up to as_of, the result is an 'error' field."
        ),
        "strict": True,
        "input_schema": transform_schema(GetCounterpartiesInput),
    },
    {
        "name": "get_daily_activity",
        "description": (
            "WHAT IT RETURNS: the account's activity day by day, from the start of the data up to the "
            "case's as_of time. 'days' has one entry per calendar day, oldest first:\n"
            "- date.\n"
            "- n_in, usd_in, senders: number of payments received, their total in US dollars, and "
            "how many different accounts sent them.\n"
            "- n_out, usd_out, receivers: the same for payments sent.\n"
            "Also: first_payment (the account's first payment in the data) and history_starts "
            "(where the data itself starts).\n"
            "USE IT FOR: seeing what is normal for this account and what is not: a sudden change, a "
            "steady level, a pattern that repeats, or money that arrives and leaves soon after. Works "
            "for any account, including a counterparty found in another result.\n"
            "WATCH OUT FOR:\n"
            "- Days with no payments are listed with zeros.\n"
            "- Account balances and payments before history_starts are not visible.\n"
            "- senders and receivers count different accounts within ONE day. Do not add them up "
            "across days: the same account can appear on several days. Use get_counterparties to see "
            "who they are and whether they are new.\n"
            "- If there are only a few days since first_payment or history_starts, there is too little "
            "history to say what is normal.\n"
            "- Dollar amounts are estimates made with fixed exchange rates: very close to the real "
            "value but not exact.\n"
            "- To see the payments behind a day, use get_transactions with that day as start and end.\n"
            "- Payments from an account to itself are excluded.\n"
            "- If the account has no payments up to as_of, the result is an 'error' field."
        ),
        "strict": True,
        "input_schema": transform_schema(GetDailyActivityInput),
    },
    {
        "name": "get_transactions",
        "description": (
            "WHAT IT RETURNS: a search of the account's individual payments. Without dates it covers "
            "the 48 hours before the case's as_of time; give start and end to search another "
            "period. With only start it searches up to as_of; with only end, from the start of the data. "
            "You can also filter by counterparty, amount in US dollars and payment format.\n"
            "Each row: ts (time), direction ('in' or 'out'), counterparty, amount and currency (as "
            "actually paid or received), amount_usd (the same amount converted to US dollars), "
            "payment_format. At most the 20 newest matching payments are listed, oldest first. Also:\n"
            "- period_start, period_end: the period actually searched. It never goes past as_of.\n"
            "- n_total: how many payments matched. n_shown: how many are listed.\n"
            "- truncated: true if more payments matched than are listed.\n"
            "- summary: total_in_usd and total_out_usd (money received and sent), payment_formats "
            "(count per format) and median_gap_hours (median time between one payment and the "
            "next; null if fewer than 2 payments). The summary covers ALL n_total payments, not "
            "only the listed ones.\n"
            "USE IT FOR: seeing the times, amounts, currencies and formats of individual payments, and "
            "the payments to or from one counterparty. Works for any account, including a "
            "counterparty found in another result.\n"
            "WATCH OUT FOR:\n"
            "- amount_usd is an estimate made with fixed exchange rates: very close to the real "
            "value but not exact. Use it to compare or add payments in different currencies. Use "
            "amount and currency for the exact amounts.\n"
            "- If truncated is true, the listed rows are only the newest ones. Use n_total and "
            "summary for the full picture, and do not count or add up the rows. Read the summary "
            "first, and search again with narrower filters only if you need specific payments.\n"
            "- There are no payments from before the data starts (history_starts in get_daily_activity).\n"
            "- Payments from an account to itself are excluded.\n"
            "- If the account has no payments up to as_of, the result is an 'error' field. "
            "Filters that match nothing give n_total 0."
        ),
        "strict": True,
        "input_schema": transform_schema(GetTransactionsInput)
    },
    {
        "name": "follow_money",
        "description": (
            "WHAT IT RETURNS: a chain of payments across accounts, up to 3 steps from the given "
            "account. With direction 'out', step 1 is who the account paid between start and end, "
            "step 2 is who those accounts paid after that money arrived, and step 3 repeats this once "
            "more. With direction 'in' it goes backwards: who paid the account, then who had paid "
            "them before that.\n"
            "'chain' has one entry per account that was looked at:\n"
            "- step, account.\n"
            "- period_start, period_end: the period checked for this account. After step 1, for 'out' "
            "it runs from the first payment that reached the account to 48 hours after the last one; "
            "for 'in', from 48 hours before the first payment it sent along this chain to the last one. "
            "It never goes past as_of.\n"
            "- For 'out': total_paid_usd (all it paid in that period), n_counterparties (how many "
            "accounts it paid) and paid_to (the 5 it paid most).\n"
            "- For 'in': total_received_usd (all it received in that period), n_counterparties (how "
            "many accounts paid it) and received_from (the 5 that paid it most).\n"
            "- Each line in paid_to or received_from: account, n_payments, amount_usd, first and last (times "
            "of the first and last payment), already_in_chain (true if that account already appeared "
            "in the chain, e.g. the money came back; it is not followed again).\n"
            "USE IT FOR: seeing where money went after an account received it, or where it came from "
            "before, without looking up each account separately.\n"
            "WATCH OUT FOR:\n"
            "- It cannot show that it is the SAME money. An account may have had other money, and its "
            "payments may have nothing to do with what it received. Compare the amounts and times.\n"
            "- Only the 5 largest are listed and followed. Compare n_counterparties with the list to "
            "see how many were left out.\n"
            "- A total of 0 means the account made (or, for 'in', received) no payments in its period. "
            "For 'out', a period that ends at as_of may be shorter than 48 hours.\n"
            "- Dollar amounts are estimates made with fixed exchange rates: very close to the real "
            "value but not exact.\n"
            "- Payments from an account to itself are excluded.\n"
            "- If the account has no payments up to as_of, the result is an 'error' field."
        ),
        "strict": True,
        "input_schema": transform_schema(FollowMoneyInput),
    },
    {
        "name": "get_account_profile",
        "description": (
            "WHAT IT RETURNS: the bank's fixed record for an account. Fields: bank_name, "
            "bank_id, account_number, entity_id (the customer who holds the account), "
            "entity_type, n_other_accounts_same_entity and other_accounts_same_entity (the same "
            "customer's other account IDs, at most 10; other_accounts_truncated is true if there "
            "are more).\n"
            "USE IT FOR: knowing what kind of customer holds the account, and whether two accounts "
            "belong to the same customer (they have the same entity_id). Works for any account, "
            "including a counterparty found in another result.\n"
            "WATCH OUT FOR:\n"
            "- entity_type is one of: 'Partnership', 'Corporation', 'Sole Proprietorship', "
            "'Individual', 'Country', 'Direct'. 'Country' and 'Direct' are labels from the data "
            "source with no documented meaning: do not draw conclusions from them.\n"
            "- This is a fixed record, not activity: it says nothing about payments. Use "
            "get_daily_activity or get_transactions for this account's activity, and "
            "get_customer_accounts for all of the customer's accounts together.\n"
            "- There is no customer information beyond these fields (no occupation, income, "
            "address or risk rating). Do not assume any.\n"
            "- If the account is not in the bank's records, the result is an 'error' field."
        ),
        "strict": True,
        "input_schema": transform_schema(GetAccountProfileInput),
    },
    {
        "name": "get_customer_accounts",
        "description": (
            "WHAT IT RETURNS: the payments of ALL accounts held by the customer who holds the given "
            "account (same entity_id), added together, from the start of the data up to the case's "
            "as_of time:\n"
            "- n_accounts: how many accounts the customer holds. n_accounts_with_payments: how many of "
            "them had any payments.\n"
            "- from_others: money received from accounts that are not the customer's own (n_payments, "
            "amount_usd, n_senders). to_others: the same for money sent (n_receivers).\n"
            "- between_own_accounts: payments between the customer's own accounts. They are not in "
            "from_others or to_others.\n"
            "- accounts: the given account first, then the customer's accounts that moved the most "
            "money, at most 10 in all (truncated is true if more had payments). Each has n_in, usd_in, "
            "n_out and usd_out (all its payments), and usd_in_from_own and usd_out_to_own (the part "
            "that came from or went to the customer's own accounts).\n"
            "USE IT FOR: seeing one account's payments as part of everything the customer does. Works "
            "for any account, including a counterparty found in another result.\n"
            "WATCH OUT FOR:\n"
            "- The totals cover ALL the customer's accounts, not only the ones listed.\n"
            "- They cover the whole period since history_starts, not only the last days. Use "
            "get_daily_activity on one account to see when things happened.\n"
            "- Dollar amounts are estimates made with fixed exchange rates: very close to the real "
            "value but not exact.\n"
            "- Payments from an account to itself are excluded.\n"
            "- If the account is not in the bank's records, the result is an 'error' field."
        ),
        "strict": True,
        "input_schema": transform_schema(GetCustomerAccountsInput),
    },
    {
        "name": "get_alert_history",
        "description": (
            "WHAT IT RETURNS: every alert the detection rules raised on the account up to the "
            "case's as_of time, oldest first (at most the 20 newest; truncated is true if there "
            "are more). Each alert: as_of (when it was raised), rule, details (the rule's own "
            "numbers, e.g. how many distinct senders), case_id, and in_current_case (true if "
            "it belongs to the case being investigated, false if it belongs to another "
            "case; always false for a counterparty). Also: n_alerts, n_earlier_cases (how many "
            "other cases this account has had up to as_of), rule_counts (alerts per rule).\n"
            "earlier_cases lists those other cases (at most the 20 newest): case_id, first_alert, "
            "last_alert, and what a person decided: decision ('close' or 'escalate'), reason and "
            "decided_at. These three are null if no decision was recorded by as_of.\n"
            "The rules are:\n"
            "- FAN_IN_48H: money received from 5 or more different senders within 48 hours.\n"
            "- FAN_OUT_48H: money sent to 10 or more different receivers within 48 hours.\n"
            "- RAPID_MOVEMENT_24H: within 24 hours, the total sent is 90% to 110% of the total "
            "received in the same currency. It compares totals only: it does not check the order of "
            "the payments or that it is the same money.\n"
            "USE IT FOR: seeing why the case was opened, whether this account has been alerted "
            "before and what was decided, and whether a counterparty has alerts of its own. Works for any account.\n"
            "WATCH OUT FOR:\n"
                        "- The rules run every night, so the same payments can raise a FAN_IN or FAN_OUT alert on two "
            "nights in a row, and activity that continues raises new alerts and, after 3 days, a new "
            "case.\n"
            "- An earlier decision was based on what was known at decided_at. Payments after that were "
            "not part of it.\n"
            "- An account with no alerts returns n_alerts 0, not an error."
        ),
        "strict": True,
        "input_schema": transform_schema(GetAlertHistoryInput),
    },
]

TOOLS_BY_NAME = {tool["name"]: tool for tool in TOOLS}

GET_EVIDENCE: ToolParam = {
    "name": "get_evidence",
    "description": "Returns the full tool result behind an evidence ID cited in the colleague's report.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"evidence_id": {"type": "string", "description": "For example 'E3'."}},
        "required": ["evidence_id"],
        "additionalProperties": False,
    },
}

# The real function behind each tool. Our code adds what the model must never choose (the data,
# as_of, case_id); **tool_input adds the fields the model chose, e.g. account="...", direction="in".
TOOL_FUNCS = {
    "get_counterparties": lambda ctx, tool_input: get_counterparties(ctx["tx"], ctx["as_of"], **tool_input),
    "get_daily_activity": lambda ctx, tool_input: get_daily_activity(ctx["tx"], ctx["as_of"], **tool_input),
    "get_transactions": lambda ctx, tool_input: get_transactions(ctx["tx"], ctx["as_of"], **tool_input),
    "follow_money": lambda ctx, tool_input: follow_money(ctx["tx"], ctx["as_of"], **tool_input),
    "get_account_profile": lambda ctx, tool_input: get_account_profile(ctx["accounts"], **tool_input),
    "get_customer_accounts": lambda ctx, tool_input: get_customer_accounts(
        ctx["tx"], ctx["accounts"], ctx["as_of"], **tool_input
    ),
    "get_alert_history": lambda ctx, tool_input: get_alert_history(
        ctx["alerts"], ctx["as_of"], case_id=ctx["case_id"], decisions=ctx["decisions"], **tool_input
    ),
}

assert set(TOOL_FUNCS) == set(TOOLS_BY_NAME), "TOOLS and TOOL_FUNCS must list the same tools"

# Map tool name to its Pydantic input class
INPUT_MODELS = {
    "get_counterparties": GetCounterpartiesInput,
    "get_daily_activity": GetDailyActivityInput,
    "get_transactions": GetTransactionsInput,
    "follow_money": FollowMoneyInput,
    "get_account_profile": GetAccountProfileInput,
    "get_customer_accounts": GetCustomerAccountsInput,
    "get_alert_history": GetAlertHistoryInput,
}

assert set(INPUT_MODELS) == set(TOOLS_BY_NAME), "every tool needs an input class in INPUT_MODELS"


def describe_validation_error(e: ValidationError) -> str:
    # Turn Pydantic's error into one short line for the model: 'field: problem; field: problem'
    parts = []
    for err in e.errors():
        field = ".".join(str(part) for part in err["loc"]) or "input"
        parts.append(f"{field}: {err['msg']}")
    return "; ".join(parts)


def run_tool(name: str, tool_input: dict, ctx: dict) -> dict:
    if name not in TOOLS_BY_NAME:
        return {"error": f"unknown tool '{name}'; available: {sorted(TOOLS_BY_NAME)}"}

    # Pydantic checks fields, types, allowed values, ranges and patterns in one call
    try:
        validated = INPUT_MODELS[name].model_validate(tool_input)
    except ValidationError as e:
        return {"error": f"invalid input for {name}: {describe_validation_error(e)}"}
    # Back to a plain dict, with defaults filled in (e.g. min_usd=None)
    tool_input = validated.model_dump()

    try:
        return TOOL_FUNCS[name](ctx, tool_input)
    except Exception as e:
        # A bug in a tool must not crash the whole case
        return {"error": f"{name} failed: {type(e).__name__}: {e}"}
    
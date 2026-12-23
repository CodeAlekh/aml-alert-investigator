from typing import Literal

from anthropic import transform_schema
from anthropic.types import ToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aml_alert_investigator.tools import (
    get_account_profile,
    get_activity_baseline,
    get_alert_history,
    get_counterparties,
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

class GetActivityBaselineInput(ToolInput):
    account: str = Field(pattern= ACCOUNT_PATTERN, description= ACCOUNT_DESCRIPTION)

class GetCounterpartiesInput(ToolInput):
    account: str = Field(pattern=ACCOUNT_PATTERN, description=ACCOUNT_DESCRIPTION)
    direction: Literal["in", "out"] = Field(
        description="'in' = who paid this account; 'out' = who this account paid."
    )

class GetAccountProfileInput(ToolInput):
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
            "- first_seen: time of the first payment between the two accounts in all the data.\n"
            "- n_payments_recent: number of payments in the 48 hours.\n"
            "- amount_recent_usd: total of those payments, converted to US dollars. This is an "
            "estimate made with fixed exchange rates.\n"
            "- currencies: the currencies those payments were made in (almost always one).\n"
            "- n_payments_before: number of payments before the 48 hours.\n"
            "- is_new: true if n_payments_before is 0.\n"
            "Also: n_counterparties (all counterparties in the 48 hours), n_new (how many are "
            "new), truncated (true if more than 20 exist and only the top 20 are listed), "
            "history_starts (the first time in the data).\n"
            "USE IT FOR: seeing who the money comes from or goes to, how concentrated it is, and "
            "whether these are long-standing or brand-new relationships. Works for any account, "
            "including a counterparty found in another result.\n"
            "WATCH OUT FOR:\n"
            "- 'New' only means new since history_starts. If the case's as_of is within a few "
            "days of history_starts, almost every counterparty is new and is_new tells you "
            "little.\n"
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
        "name": "get_activity_baseline",
        "description": (
            "WHAT IT RETURNS: the account's activity in the 48 hours before the case's as_of time "
            "('recent') compared with all its activity before those 48 hours ('baseline'), "
            "separately for money in ('in') and money out ('out'). Fields:\n"
            "- recent, baseline: TOTALS of n_payments, amount_usd and n_counterparties over each "
            "period. The periods have different lengths: recent covers recent_hours (48), "
            "baseline covers baseline_days.\n"
            "- ratios: for each of n_payments, amount_usd and n_counterparties, the recent DAILY "
            "rate divided by the baseline DAILY rate. 1.0 = the usual level, 2.0 = twice the "
            "usual, 0.5 = half. null = there was no baseline activity to compare with.\n"
            "- baseline_note: explains missing data, e.g. no money out before the 48 hours.\n"
            "USE IT FOR: telling a sudden change in behaviour from an account that is always this "
            "busy. Works for any account, including a counterparty found in another result.\n"
            "WATCH OUT FOR:\n"
            "- Do not compare the recent and baseline totals directly: the periods differ in "
            "length. Compare using 'ratios'.\n"
            "- If there is less than 1 day of history before the 48 hours, baseline and ratios "
            "are null and nothing can be said about change.\n"
            "- amount_usd is an estimate: every payment is converted to US dollars with fixed "
            "exchange rates. It is very close to the real value but not exact.\n"
            "- Payments from an account to itself are excluded.\n"
            "- If the account has no payments up to as_of, the result is an 'error' field."
        ),
        "strict": True,
        "input_schema": transform_schema(GetActivityBaselineInput)
    },
    {
        "name": "get_transactions",
        "description": (
            "WHAT IT RETURNS: a search of the account's individual payments. Without dates it covers "
            "the 48 hours before the case's as_of time; give start and end to search another "
            "period. You can also filter by counterparty, amount in US dollars and payment format.\n"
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
            "USE IT FOR: looking at individual payments: timing (bursts, regular intervals), "
            "repeated or round amounts, amounts just below a threshold, currencies, and the "
            "payments to or from one counterparty. Works for any account, including a "
            "counterparty found in another result.\n"
            "WATCH OUT FOR:\n"
            "- amount_usd is an estimate made with fixed exchange rates: very close to the real "
            "value but not exact. Use it to compare or add payments in different currencies. Use "
            "amount and currency to look for round or repeated amounts.\n"
            "- If truncated is true, the listed rows are only the newest ones. Use n_total and "
            "summary for the full picture, and do not count or add up the rows. Read the summary "
            "first, and search again with narrower filters only if you need specific payments.\n"
            "- There is no data before history_starts.\n"
            "- Payments from an account to itself are excluded.\n"
            "- If the account has no payments up to as_of, the result is an 'error' field. "
            "Filters that match nothing give n_total 0."
        ),
        "strict": True,
        "input_schema": transform_schema(GetTransactionsInput)
    },
    {
        "name": "get_account_profile",
        "description": (
            "WHAT IT RETURNS: the bank's fixed record for an account. Fields: bank_name, "
            "bank_id, account_number, entity_id (the customer who holds the account), "
            "entity_type, n_other_accounts_same_entity and other_accounts_same_entity (the same "
            "customer's other account IDs, at most 10; other_accounts_truncated is true if there "
            "are more).\n"
            "USE IT FOR: knowing what kind of customer holds the account, and whether the same "
            "customer holds other accounts that may be moving money between themselves. Works "
            "for any account, including a counterparty found in another result.\n"
            "WATCH OUT FOR:\n"
            "- entity_type is one of: 'Partnership', 'Corporation', 'Sole Proprietorship', "
            "'Individual', 'Country', 'Direct'. 'Country' and 'Direct' are labels from the data "
            "source with no documented meaning: do not draw conclusions from them.\n"
            "- This is a fixed record, not activity: it says nothing about payments. Use "
            "get_activity_baseline or get_transactions for activity.\n"
            "- There is no customer information beyond these fields (no occupation, income, "
            "address or risk rating). Do not assume any.\n"
            "- If the account is not in the bank's records, the result is an 'error' field."
        ),
        "strict": True,
        "input_schema": transform_schema(GetAccountProfileInput),
    },
    {
        "name": "get_alert_history",
        "description": (
            "WHAT IT RETURNS: every alert the detection rules raised on the account up to the "
            "case's as_of time, oldest first (at most the 20 newest; truncated is true if there "
            "are more). Each alert: as_of (when it was raised), rule, details (the rule's own "
            "numbers, e.g. how many distinct senders), case_id, and in_current_case (true if "
            "it belongs to the case being investigated, false if it belongs to an earlier "
            "case). Also: n_alerts, n_earlier_cases, rule_counts (alerts per rule).\n"
            "The rules are:\n"
            "- FAN_IN_48H: money received from many distinct senders within 48 hours.\n"
            "- FAN_OUT_48H: money sent to many distinct receivers within 48 hours.\n"
            "- RAPID_MOVEMENT_24H: money sent out within 24 hours that is close to the amount "
            "received (90% to 110%), in the same currency.\n"
            "USE IT FOR: seeing why the case was opened, whether this account has been alerted "
            "before, and whether a counterparty has alerts of its own. Works for any account.\n"
            "WATCH OUT FOR:\n"
            "- An alert is a rule firing, not a finding: most alerts are on innocent accounts. "
            "An earlier alert does not mean earlier wrongdoing.\n"
            "- This tool does not say how earlier cases were decided; that information is not "
            "available.\n"
            "- An account with no alerts returns n_alerts 0, not an error."
        ),
        "strict": True,
        "input_schema": transform_schema(GetAlertHistoryInput),
    },
]

TOOLS_BY_NAME = {tool["name"]: tool for tool in TOOLS}

# The real function behind each tool. Our code adds what the model must never choose (the data,
# as_of, case_id); **tool_input adds the fields the model chose, e.g. account="...", direction="in".
TOOL_FUNCS = {
    "get_counterparties": lambda ctx, tool_input: get_counterparties(ctx["tx"], ctx["as_of"], **tool_input),
    "get_activity_baseline": lambda ctx, tool_input: get_activity_baseline(ctx["tx"], ctx["as_of"], **tool_input),
    "get_transactions": lambda ctx, tool_input: get_transactions(ctx["tx"], ctx["as_of"], **tool_input),
    "get_account_profile": lambda ctx, tool_input: get_account_profile(ctx["accounts"], **tool_input),
    "get_alert_history": lambda ctx, tool_input: get_alert_history(
        ctx["alerts"], ctx["as_of"], case_id=ctx["case_id"], **tool_input
    ),
}

assert set(TOOL_FUNCS) == set(TOOLS_BY_NAME), "TOOLS and TOOL_FUNCS must list the same tools"

# Map tool name to its Pydantic input class
INPUT_MODELS = {
    "get_counterparties": GetCounterpartiesInput,
    "get_activity_baseline": GetActivityBaselineInput,
    "get_transactions": GetTransactionsInput,
    "get_account_profile": GetAccountProfileInput,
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
    
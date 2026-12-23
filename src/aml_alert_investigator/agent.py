"""The investigator agent: the loop, budgets, evidence IDs and the final answer."""

import json
import logging
from typing import Literal

import anthropic
import pandas as pd
from anthropic import transform_schema
from anthropic.types import MessageParam, TextBlockParam, ToolResultBlockParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aml_alert_investigator.tool_specs import TOOLS, describe_validation_error, run_tool

log = logging.getLogger(__name__)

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


# The final answer
class KeyFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fact: str = Field(description="One fact found during the investigation.")
    evidence_ids: list[str] = Field(
        min_length=1,
        description="The evidence IDs (e.g. 'E2') of the tool results this fact comes from.",
    )


class InvestigationAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recommendation: Literal["close", "escalate", "needs_human"]
    key_facts: list[KeyFact]
    reasoning: str


ANSWER_SCHEMA = transform_schema(InvestigationAnswer)

OPUS_5_5 = "claude-opus-5-5"
HAIKU_5_5 = "claude-haiku-5-5"
MAX_CALLS = 8


# Message helpers
def _text_block(text: str) -> TextBlockParam:
    return {"type": "text", "text": text}


def _tool_result_block(tool_use_id: str, result: dict) -> ToolResultBlockParam:
    block: ToolResultBlockParam = {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": json.dumps(result),
    }
    if "error" in result:
        block["is_error"] = True
    return block


def _user_message(content: str | list) -> MessageParam:
    return {"role": "user", "content": content}


def _assistant_message(content: list) -> MessageParam:
    return {"role": "assistant", "content": content}


def _budget_note(calls_left: int) -> str:
    if calls_left == 1:
        return (
            "Budget: your next reply is your last. Give your final answer now: a tool call will "
            "not be run. If you cannot tell which explanation fits better, or a check you needed could "
            "not be done, answer 'needs_human' rather than guess."
        )
    return f"Budget: {calls_left} of {MAX_CALLS} model calls left."


def _show(response):
    print("stop_reason:", response.stop_reason)
    print("usage: input", response.usage.input_tokens, "output", response.usage.output_tokens)
    for block in response.content:
        print(" ", block.type, "->", block.model_dump(exclude={"citations"}))

def _make_ctx(case: pd.Series, tx: pd.DataFrame, accounts: pd.DataFrame, alerts: pd.DataFrame,
              decisions: pd.DataFrame | None = None) -> dict:
    """Everything about this case that our code supplies and the model never chooses."""
    as_of = pd.Timestamp(case["as_of"])
    return {
        "tx": tx.loc[tx["ts"] <= as_of, tx.columns.drop("is_laundering", errors="ignore")],
        "accounts": accounts,
        "alerts": alerts,
        "decisions": decisions,
        "as_of": as_of,
        "case_id": int(case["case_id"]),
    }

def _needs_human(stop_reason: str, reason: str) -> dict:
    """The result when the agent can't give a valid answer: never a guess, always a human."""
    return {
        "recommendation": "needs_human",
        "key_facts": [],
        "reasoning": reason,
        "stop_reason": stop_reason,
    }


def _check_answer(text: str | None, evidence: dict) -> tuple[dict | None, list[str]]:
    try:
        answer = InvestigationAnswer.model_validate_json(text or "")
    except ValidationError as e:
        return None, [describe_validation_error(e)]

    problems = []
    for i, key_fact in enumerate(answer.key_facts):
        unknown = [eid for eid in key_fact.evidence_ids if eid not in evidence]
        if unknown:
            problems.append(f"key_facts[{i}] cites {unknown}, which do not exist")
    if problems:
        return None, problems
    return answer.model_dump(), []


USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")

def _add_usage(total: dict, usage) -> None:
    for name in USAGE_FIELDS:
        total[name] += getattr(usage, name, None) or 0


def _result(answer: dict, evidence: dict, n_model_calls: int | None,
            n_tool_calls: int | None, usage: dict | None = None) -> dict:
    return {**answer, "evidence": evidence, "n_model_calls": n_model_calls, "n_tool_calls": n_tool_calls,
            "usage": usage}


def _call_key(name: str, tool_input: dict) -> str:
    return f"{name}:{json.dumps(tool_input, sort_keys=True)}"


def investigate(case: pd.Series, tx, accounts, alerts, client, model: str, verbose=False, decisions=None) -> dict:
    try:
        return _investigate(case, tx, accounts, alerts, client, model, verbose, decisions)
    except Exception as e:
        log.exception("case %s failed", case.get("case_id"))
        return _result(_needs_human("error", f"{type(e).__name__}: {e}"), {}, None, None)

def _investigate(case: pd.Series, tx, accounts, alerts, client, model: str, verbose: bool, decisions) -> dict:
    ctx = _make_ctx(case, tx, accounts, alerts, decisions)
    messages: list[MessageParam] = [
        _user_message(
            f"Case {case['case_id']}: account {case['account']}, "
            f"alerts from rules {list(case['rules'])}, investigated as of {case['as_of']}. "
            f"You have {MAX_CALLS} model calls; several tools can be called in one reply."
        )
    ]
    evidence: dict[str, dict] = {}
    seen_calls: dict[str, str] = {}
    n_tool_calls = 0
    repair_used = False
    usage = dict.fromkeys(USAGE_FIELDS, 0)

    for call_no in range(MAX_CALLS):
        try:
            response = client.messages.create(
                model=model, max_tokens=16000, system=SYSTEM_PROMPT, tools=TOOLS,
                output_config={"format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
                messages=messages,
            )
        except anthropic.APIError as e:
            answer = _needs_human("api_error", f"{type(e).__name__}: {e}")
            return _result(answer, evidence, call_no, n_tool_calls, usage)

        _add_usage(usage, response.usage)
        if verbose:
            _show(response)

        calls_left = MAX_CALLS - (call_no + 1)

        if response.stop_reason == 'end_turn':
            text = next((c.text for c in response.content if c.type == 'text'), None)
            answer, problems = _check_answer(text, evidence)
            if answer is not None:
                return _result({**answer, "stop_reason": "final"}, evidence, call_no + 1, n_tool_calls, usage)

            if repair_used or calls_left == 0:
                answer = _needs_human("bad_answer", "invalid final answer: " + "; ".join(problems))
                return _result(answer, evidence, call_no + 1, n_tool_calls, usage)

            # Send it back once and use one call from the budget
            repair_used = True
            if verbose:
                print("Answer rejected:", problems)
            messages.append(_assistant_message(response.content))
            messages.append(_user_message(
                "Your answer was rejected: " + "; ".join(problems) + ". "
                f"Valid evidence IDs are: {', '.join(evidence) or 'none'}. "
                "Fix these problems and give your final answer again. " + _budget_note(calls_left)
            ))

        elif response.stop_reason == 'tool_use':
            messages.append(_assistant_message(response.content))
            tool_calls = [c for c in response.content if c.type == 'tool_use']
            blocks: list = []
            for tc in tool_calls:
                key = _call_key(tc.name, tc.input)
                if key in seen_calls:
                    tool_result = {"error": f"duplicate call: you already have this result as {seen_calls[key]}."}
                else:
                    n_tool_calls += 1
                    tool_result = run_tool(tc.name, tc.input, ctx)
                    if "error" not in tool_result:
                        eid = f"E{len(evidence) + 1}"
                        evidence[eid] = {"tool": tc.name, "input": tc.input, "result": tool_result}
                        seen_calls[key] = eid
                        tool_result = {"evidence_id": eid, **tool_result}
                if verbose:
                    print(f"Ran tool {tc.name}({tc.input}): {len(json.dumps(tool_result))} characters")
                blocks.append(_tool_result_block(tc.id, tool_result))
            blocks.append(_text_block(_budget_note(calls_left)))
            if verbose:
                print("  -->", _budget_note(calls_left))
            messages.append(_user_message(blocks))
        else:
            # max_tokens, refusal, etc
            answer = _needs_human(response.stop_reason, f"model stopped with stop_reason={response.stop_reason}")
            return _result(answer, evidence, call_no + 1, n_tool_calls, usage)

    # Out of model calls without a final answer
    answer = _needs_human("budget", f"no final answer within {MAX_CALLS} model calls")
    return _result(answer, evidence, MAX_CALLS, n_tool_calls, usage)

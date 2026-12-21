"""The investigator agent: the loop, budgets, evidence IDs and the final answer."""

import json

import pandas as pd
from anthropic.types import MessageParam, TextBlockParam, ToolResultBlockParam

from aml_alert_investigator.tool_specs import TOOLS, run_tool

SYSTEM_PROMPT = (
    "You are an anti-money-laundering analyst. Investigate the alert using the tools, "
    "then recommend close, escalate or needs_human. Base every fact on tool results."
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "recommendation": {"type": "string", "enum": ["close", "escalate", "needs_human"]},
        "key_facts": {"type": "array", "items": {"type": "string"}},
        "reasoning": {"type": "string"},
    },
    "required": ["recommendation", "key_facts", "reasoning"],
    "additionalProperties": False,
}

OPUS_5_5 = "claude-opus-5-5"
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
            "not be run. If the evidence is not enough to decide, answer 'needs_human' but do not guess."
        )
    return (
        f"Budget: {calls_left} of {MAX_CALLS} model calls left. If you cannot reach a decision "
        "within them then, answer 'needs_human' but do not guess."
    )


def _show(response):
    print("stop_reason:", response.stop_reason)
    print("usage: input", response.usage.input_tokens, "output", response.usage.output_tokens)
    for block in response.content:
        print(" ", block.type, "->", block.model_dump(exclude={"citations"}))

def _make_ctx(case: pd.Series, tx: pd.DataFrame, accounts: pd.DataFrame, alerts: pd.DataFrame) -> dict:
    """Everything about this case that our code supplies and the model never chooses."""
    as_of = pd.Timestamp(case["as_of"])
    return {
        "tx": tx[tx["ts"] <= as_of],   # no rows after as_of, even if a tool forgets its own filter
        "accounts": accounts,
        "alerts": alerts,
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


def investigate(case: pd.Series, tx, accounts, alerts, client, model: str, verbose=False) -> dict:
    ctx = _make_ctx(case, tx, accounts, alerts)
    messages: list[MessageParam] = [
        _user_message(
            f"Case {case['case_id']}: account {case['account']}, "
            f"alerts from rules {list(case['rules'])}, investigated as of {case['as_of']}. "
            f"You have {MAX_CALLS} model calls; several tools can be called in one reply."
        )
    ]
    for call_no in range(MAX_CALLS):
        response = client.messages.create(
            model=model, max_tokens=16000, system=SYSTEM_PROMPT, tools=TOOLS,
            output_config={"format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
            messages=messages,
        )

        if verbose:
            _show(response)

        if response.stop_reason == 'end_turn':
            answer = next(c.text for c in response.content if c.type == 'text')
            return {**json.loads(answer), "stop_reason": "final"}

        elif response.stop_reason == 'tool_use':
            messages.append(_assistant_message(response.content))
            tool_calls = [c for c in response.content if c.type == 'tool_use']
            blocks: list = []
            for tc in tool_calls:
                tool_result = run_tool(tc.name, tc.input, ctx)
                if verbose:
                    print(f"Ran tool {tc.name}({tc.input}): {len(json.dumps(tool_result))} characters")
                blocks.append(_tool_result_block(tc.id, tool_result))
            calls_left = MAX_CALLS - (call_no + 1)
            blocks.append(_text_block(_budget_note(calls_left)))
            if verbose:
                print("  -->", _budget_note(calls_left))
            messages.append(_user_message(blocks))
        else:
            # max_tokens, refusal, etc
            return _needs_human(response.stop_reason, f"model stopped with stop_reason={response.stop_reason}")

    # Out of model calls without a final answer
    return _needs_human("budget", f"no final answer within {MAX_CALLS} model calls")

"""The loop that every agent runs on: call the model, run its tools, check its answer."""

import json

import anthropic
import pandas as pd
from anthropic import transform_schema
from anthropic.types import MessageParam, TextBlockParam, ToolResultBlockParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aml_alert_investigator.agents.tool_specs import GET_EVIDENCE, TOOLS, describe_validation_error, run_tool


# Part of a final answer
class KeyFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fact: str = Field(description="One fact found during the investigation.")
    evidence_ids: list[str] = Field(
        min_length=1,
        description="The evidence IDs (e.g. 'E2') of the tool results this fact comes from.",
    )


OPUS_5_5 = "claude-opus-5-5"
HAIKU_5_5 = "claude-haiku-5-5"
SONNET_5_6 = "claude-sonnet-5-6"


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


def _budget_note(calls_left: int, max_calls: int, if_unsure: str) -> str:
    if calls_left == 1:
        return (
            "Budget: your next reply is your last. Give your final answer now: a tool call will "
            f"not be run. {if_unsure}"
        )
    return f"Budget: {calls_left} of {max_calls} model calls left."


def _show(response):
    print("stop_reason:", response.stop_reason)
    print("usage: input", response.usage.input_tokens, "output", response.usage.output_tokens)
    for block in response.content:
        print(" ", block.type, "->", block.model_dump(exclude={"citations"}))


def make_ctx(case: pd.Series, tx: pd.DataFrame, accounts: pd.DataFrame, alerts: pd.DataFrame,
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


def _check_answer(text: str | None, answer_model, evidence: dict) -> tuple[dict | None, list[str]]:
    try:
        answer = answer_model.model_validate_json(text or "")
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


def _call_key(name: str, tool_input: dict) -> str:
    return f"{name}:{json.dumps(tool_input, sort_keys=True)}"


def _open_evidence(tool_input: dict, earlier_evidence: dict) -> dict:
    eid = tool_input.get("evidence_id")
    if eid not in earlier_evidence:
        return {"error": f"unknown evidence_id {eid!r}; valid IDs: {', '.join(earlier_evidence)}"}
    return {"evidence_id": eid, **earlier_evidence[eid]}


def _run_tool_calls(tool_calls: list, ctx: dict, evidence: dict, seen_calls: dict, id_prefix: str,
                    earlier_evidence: dict, verbose: bool) -> tuple[list, int]:
    """Run the tools the model asked for. Adds new results to evidence and seen_calls.
    """
    blocks = []
    n_run = 0
    for tc in tool_calls:
        key = _call_key(tc.name, tc.input)
        if key in seen_calls:
            tool_result = {"error": f"duplicate call: you already have this result as {seen_calls[key]}."}
        elif tc.name == "get_evidence" and earlier_evidence:
            # Opens an existing result, so it gets no new evidence ID
            n_run += 1
            tool_result = _open_evidence(tc.input, earlier_evidence)
            if "error" not in tool_result:
                seen_calls[key] = tool_result["evidence_id"]
        else:
            n_run += 1
            tool_result = run_tool(tc.name, tc.input, ctx)
            if "error" not in tool_result:
                eid = f"{id_prefix}{len(evidence) + 1}"
                evidence[eid] = {"tool": tc.name, "input": tc.input, "result": tool_result}
                seen_calls[key] = eid
                tool_result = {"evidence_id": eid, **tool_result}
        if verbose:
            print(f"Ran tool {tc.name}({tc.input}): {len(json.dumps(tool_result))} characters")
        blocks.append(_tool_result_block(tc.id, tool_result))
    return blocks, n_run


def _finish(answer: dict | None, stop_reason: str, problem: str | None, evidence: dict,
            n_model_calls: int, n_tool_calls: int, usage: dict) -> dict:
    return {"answer": answer, "stop_reason": stop_reason, "problem": problem, "evidence": evidence,
            "n_model_calls": n_model_calls, "n_tool_calls": n_tool_calls, "usage": usage}


def run_agent(client, model: str, system: str, answer_model, first_message: str, ctx: dict, max_calls: int,
              if_unsure: str, id_prefix: str = "E", earlier_evidence: dict | None = None, verbose=False) -> dict:
    """The loop: call the model, run the tools it asks for, repeat until it answers.

    answer_model: the Pydantic model of the final answer. It must have key_facts.
    earlier_evidence: another agent's evidence, which this agent may cite and open with get_evidence.
    Returns the answer, stop_reason and problem,new evidence and the counts.
    """
    earlier_evidence = earlier_evidence or {}
    tools = TOOLS + [GET_EVIDENCE] if earlier_evidence else TOOLS
    schema = transform_schema(answer_model)
    messages: list[MessageParam] = [_user_message(first_message)]
    evidence: dict[str, dict] = {}
    seen_calls: dict[str, str] = {}
    n_tool_calls = 0
    repair_used = False
    usage = dict.fromkeys(USAGE_FIELDS, 0)

    for call_no in range(max_calls):
        try:
            response = client.messages.create(
                model=model, max_tokens=16000, system=system, tools=tools,
                output_config={"format": {"type": "json_schema", "schema": schema}},
                messages=messages,
            )
        except anthropic.APIError as e:
            return _finish(None, "api_error", f"{type(e).__name__}: {e}", evidence, call_no, n_tool_calls, usage)

        _add_usage(usage, response.usage)
        if verbose:
            _show(response)

        calls_left = max_calls - (call_no + 1)
        budget_note = _budget_note(calls_left, max_calls, if_unsure)

        if response.stop_reason == 'end_turn':
            text = next((c.text for c in response.content if c.type == 'text'), None)
            all_evidence = {**earlier_evidence, **evidence}
            answer, problems = _check_answer(text, answer_model, all_evidence)
            if answer is not None:
                return _finish(answer, "final", None, evidence, call_no + 1, n_tool_calls, usage)

            if repair_used or calls_left == 0:
                problem = "invalid final answer: " + "; ".join(problems)
                return _finish(None, "bad_answer", problem, evidence, call_no + 1, n_tool_calls, usage)

            # Send it back once and use one call from the budget
            repair_used = True
            if verbose:
                print("Answer rejected:", problems)
            messages.append(_assistant_message(response.content))
            messages.append(_user_message(
                "Your answer was rejected: " + "; ".join(problems) + ". "
                f"Valid evidence IDs are: {', '.join(all_evidence) or 'none'}. "
                "Fix these problems and give your final answer again. " + budget_note
            ))

        elif response.stop_reason == 'tool_use':
            messages.append(_assistant_message(response.content))
            tool_calls = [c for c in response.content if c.type == 'tool_use']
            blocks, n_run = _run_tool_calls(tool_calls, ctx, evidence, seen_calls, id_prefix, earlier_evidence, verbose)
            n_tool_calls += n_run
            blocks.append(_text_block(budget_note))
            if verbose:
                print("  -->", budget_note)
            messages.append(_user_message(blocks))
        else:
            # max_tokens, refusal, etc
            problem = f"model stopped with stop_reason={response.stop_reason}"
            return _finish(None, response.stop_reason, problem, evidence, call_no + 1, n_tool_calls, usage)

    # Out of model calls without a final answer
    problem = f"no final answer within {max_calls} model calls"
    return _finish(None, "budget", problem, evidence, max_calls, n_tool_calls, usage)

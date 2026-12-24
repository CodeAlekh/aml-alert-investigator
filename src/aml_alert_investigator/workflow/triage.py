from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TypedDict

import anthropic
import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from aml_alert_investigator.agents.challenger import challenge
from aml_alert_investigator.workflow.decisions import DECISIONS_PATH, load_decisions, record_decision
from aml_alert_investigator.agents.investigator import investigate


# What every agent needs
@dataclass
class Resources:
    tx: pd.DataFrame
    accounts: pd.DataFrame
    alerts: pd.DataFrame
    client: anthropic.Anthropic
    model: str


class CaseState(TypedDict, total=False):
    case_id: int
    # Investigator's recommendation, key facts, reasoning, evidence etc.
    result: dict
    # Challenger's verdict, only when the recommendation is 'close'
    challenge: dict
    # Decision, reason, decided_by, etc.
    human_decision: dict


def investigate_case(state: CaseState, cases_by_id: pd.DataFrame, resources: Resources, decisions_path: Path) -> dict:
    case = cases_by_id.loc[state["case_id"]]
    r = resources
    # Read again for every case: a person may have decided another case since the server started
    decisions = load_decisions(decisions_path)
    return {"result": investigate(case, r.tx, r.accounts, r.alerts, r.client, r.model, decisions=decisions)}


# The route: returns the name of the next step
def after_investigation(state: CaseState) -> str:
    if state["result"]["recommendation"] == "close":
        return "challenge"
    return "human_review"


def challenge_close(state: CaseState, cases_by_id: pd.DataFrame, resources: Resources, decisions_path: Path) -> dict:
    case = cases_by_id.loc[state["case_id"]]
    r = resources
    decisions = load_decisions(decisions_path)
    return {"challenge": challenge(case, state["result"], r.tx, r.accounts, r.alerts, r.client, r.model, decisions=decisions)}


def human_review(state: CaseState) -> dict:
    result = state["result"]
    challenger_view = state.get("challenge")   # None when the investigator did not recommend close
    if challenger_view is not None:
        challenger_view = {
            "verdict": challenger_view["verdict"],
            "key_facts": challenger_view["key_facts"],
            "reasoning": challenger_view["reasoning"],
        }
    answer = interrupt({
        "case_id": state["case_id"],
        "recommendation": result["recommendation"],
        "key_facts": result["key_facts"],
        "reasoning": result["reasoning"],
        "challenge": challenger_view,
    })
    return {"human_decision": answer}


def save_decision(state: CaseState, cases_by_id: pd.DataFrame, decisions_path: Path) -> dict:
    case = cases_by_id.loc[state["case_id"]]
    answer = state["human_decision"]
    record_decision(
        case_id=state["case_id"],
        account=case["account"],
        decision=answer["decision"],
        reason=answer["reason"],
        decided_by=answer["decided_by"],
        decided_at=case["as_of"],   # the simulated date, not today's
        path=decisions_path,
    )
    return {}


def build_workflow(cases: pd.DataFrame, resources: Resources, checkpointer, decisions_path: Path = DECISIONS_PATH):
    cases_by_id = cases.set_index("case_id", drop=False)

    graph = StateGraph(CaseState)
    graph.add_node("investigate", partial(investigate_case, cases_by_id=cases_by_id, resources=resources, decisions_path=decisions_path))
    graph.add_node("challenge", partial(challenge_close, cases_by_id=cases_by_id, resources=resources, decisions_path=decisions_path))
    graph.add_node("human_review", human_review)
    graph.add_node("save_decision", partial(save_decision, cases_by_id=cases_by_id, decisions_path=decisions_path))

    graph.add_edge(START, "investigate")
    graph.add_conditional_edges("investigate", after_investigation, ["challenge", "human_review"])
    graph.add_edge("challenge", "human_review")
    graph.add_edge("human_review", "save_decision")
    graph.add_edge("save_decision", END)
    return graph.compile(checkpointer=checkpointer)

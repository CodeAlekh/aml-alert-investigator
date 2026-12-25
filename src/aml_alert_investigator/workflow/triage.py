import operator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, TypedDict

import anthropic
import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from aml_alert_investigator.agents.challenger import challenge
from aml_alert_investigator.workflow.decisions import DECISIONS_PATH, load_decisions, record_decision
from aml_alert_investigator.agents.investigator import investigate
from aml_alert_investigator.agents.linked_account_agent import investigate_linked_account
from aml_alert_investigator.agents.picker import pick_accounts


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
    # Pick agent's answer
    picked: dict
    # One answer per linked account. The agents run in parallel, so operator.add joins their lists
    linked_results: Annotated[list, operator.add]


def investigate_case(state: CaseState, cases_by_id: pd.DataFrame, resources: Resources, decisions_path: Path) -> dict:
    case = cases_by_id.loc[state["case_id"]]
    r = resources
    decisions = load_decisions(decisions_path)
    return {"result": investigate(case, r.tx, r.accounts, r.alerts, r.client, r.model, decisions=decisions)}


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
    answer = interrupt("Waiting for a person to close or escalate")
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
        decided_at=case["as_of"],
        path=decisions_path,
    )
    return {}


def after_decision(state: CaseState) -> str:
    if state["human_decision"]["decision"] == "escalate":
        return "pick_linked"
    return END


def pick_linked(state: CaseState, cases_by_id: pd.DataFrame, resources: Resources) -> dict:
    case = cases_by_id.loc[state["case_id"]]
    r = resources
    picked = pick_accounts(case, state, r.tx, r.accounts, r.alerts, r.client, r.model)
    return {"picked": picked}


def start_linked_agents(state: CaseState) -> list[Send]:
    sends = []
    for number, pick in enumerate(state["picked"]["picks"], start=1):
        sends.append(Send("investigate_linked", {"case_state": state, "pick": pick, "id_prefix": f"L{number}-"}))
    return sends


def investigate_linked(task: dict, cases_by_id: pd.DataFrame, resources: Resources, decisions_path: Path) -> dict:
    case_state = task["case_state"]
    pick = task["pick"]
    case = cases_by_id.loc[case_state["case_id"]]
    r = resources
    result = investigate_linked_account(
        pick["account"], pick["reason"], pick["question"], case, case_state, r.tx, r.accounts, r.alerts,
        r.client, r.model, id_prefix=task["id_prefix"], decisions=load_decisions(decisions_path),
    )
    return {"linked_results": [result]}


def build_workflow(cases: pd.DataFrame, resources: Resources, checkpointer, decisions_path: Path = DECISIONS_PATH):
    cases_by_id = cases.set_index("case_id", drop=False)

    graph = StateGraph(CaseState)
    graph.add_node("investigate", partial(investigate_case, cases_by_id=cases_by_id, resources=resources, decisions_path=decisions_path))
    graph.add_node("challenge", partial(challenge_close, cases_by_id=cases_by_id, resources=resources, decisions_path=decisions_path))
    graph.add_node("human_review", human_review)
    graph.add_node("save_decision", partial(save_decision, cases_by_id=cases_by_id, decisions_path=decisions_path))
    graph.add_node("pick_linked", partial(pick_linked, cases_by_id=cases_by_id, resources=resources))
    graph.add_node("investigate_linked", partial(investigate_linked, cases_by_id=cases_by_id, resources=resources, decisions_path=decisions_path))

    graph.add_edge(START, "investigate")
    graph.add_conditional_edges("investigate", after_investigation, ["challenge", "human_review"])
    graph.add_edge("challenge", "human_review")
    graph.add_edge("human_review", "save_decision")
    graph.add_conditional_edges("save_decision", after_decision, ["pick_linked", END])
    graph.add_conditional_edges("pick_linked", start_linked_agents, ["investigate_linked"])
    graph.add_edge("investigate_linked", END)
    return graph.compile(checkpointer=checkpointer)

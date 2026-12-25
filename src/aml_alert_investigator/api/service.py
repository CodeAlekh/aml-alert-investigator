"""What the API does: list cases, run the agents, take a person's decision."""

# STATE: what LangGraph saved for one case (thread_id = case_id). We read two parts of it.
#
# state.values: the data saved so far. It fills up as steps finish:
#   {}                 never started
#   "case_id"          started
#   "result"           the investigator finished
#   "challenge"        the challenger finished (only runs if the investigator recommended close)
#   "human_decision"   a person decided
#
# state.next: the step that runs next, as a tuple:
#   ()                   nothing left to run: never started, or completely finished
#   ("investigate",)     stopped before the investigator finished
#   ("challenge",)       stopped before the challenger finished
#   ("human_review",)    paused, waiting for a person
#   ("save_decision",)   a person decided, but the decision was not written to the file yet
#
# STATUS: our own word for the case, worked out from the state in _status():
#   status       state.values           state.next                What it means
#   new          {}                     ()                        agents never ran
#   unfinished   some data              any step but human_review cut off part way; start() continues it
#   waiting      has "result"           ("human_review",)         a person must decide
#   closed       has "human_decision"   ()                        the person chose close
#   escalated    has "human_decision"   ()                        the person chose escalate

import json
from pathlib import Path

import pandas as pd
from langgraph.types import Command

from aml_alert_investigator.workflow.decisions import DECISIONS_PATH
from aml_alert_investigator.workflow.triage import Resources, build_workflow


class CaseNotFound(Exception):
    pass


class NotAllowed(Exception):
    pass


class TriageService:
    def __init__(self, cases: pd.DataFrame, test_case_ids: set[int],
                 resources: Resources, checkpointer,
                 decisions_path: Path = DECISIONS_PATH
                ):
        # TODO: after the final test run, remove this filter and test_case_ids. Until then test cases stay unseen.
        self.cases = cases[~cases["case_id"].isin(test_case_ids)].sort_values(["as_of", "case_id"])
        self.cases_by_id = self.cases.set_index("case_id", drop=False)
        self.alerts = resources.alerts
        self.checkpointer = checkpointer
        self.workflow = build_workflow(self.cases, resources, checkpointer, decisions_path)

    # Reading

    def list_cases(self, status: str | None, rule: str | None, day: str | None, limit: int, offset: int) -> dict:
        statuses = self._statuses_of_started_cases()
        rows = self.cases
        if day is not None:
            rows = rows[rows["as_of"].dt.strftime("%Y-%m-%d") == day]
        if rule is not None:
            rows = rows[[rule in rules for rules in rows["rules"]]]
        if status == "new":
            rows = rows[~rows["case_id"].isin(statuses)]
        elif status is not None:
            matching = [case_id for case_id, s in statuses.items() if s == status]
            rows = rows[rows["case_id"].isin(matching)]

        page = []
        for _, case in rows.iloc[offset:offset + limit].iterrows():
            page.append(self._summary(case, statuses.get(int(case["case_id"]), "new")))
        return {"total": len(rows), "limit": limit, "offset": offset, "cases": page}

    def get_case(self, case_id: int) -> dict:
        case = self._find(case_id)
        state = self._state(case_id)
        result = state.values.get("result")
        challenge = state.values.get("challenge")

        alerts = []
        for _, alert in self.alerts[self.alerts["case_id"] == case_id].sort_values("as_of").iterrows():
            alerts.append({
                "rule": alert["rule"],
                "as_of": alert["as_of"].isoformat(),
                "details": json.loads(alert["details"]),
            })
        return {
            **self._summary(case, self._status(state)),
            "alerts": alerts,
            "report": _without_evidence(result),
            "challenge": _without_evidence(challenge),
            "human_decision": state.values.get("human_decision"),
        }

    def get_evidence(self, case_id: int, evidence_id: str) -> dict:
        self._find(case_id)
        values = self._state(case_id).values
        for part in ("result", "challenge"):
            evidence = (values.get(part) or {}).get("evidence", {})
            if evidence_id in evidence:
                return {"evidence_id": evidence_id, **evidence[evidence_id]}
        raise CaseNotFound(f"case {case_id} has no evidence {evidence_id}")

    # Start the workflow
    def start(self, case_id: int) -> dict:
        """Run the agents and return the case with their report. Dont run finished steps again."""
        self._find(case_id)
        state = self._state(case_id)
        status = self._status(state)
        # The model could not be reached, so the case was never investigated: allow another try
        failed = status == "waiting" and state.values["result"]["stop_reason"] == "api_error"
        if status not in ("new", "unfinished") and not failed:
            raise NotAllowed(f"case {case_id} is already {status}")

        # None means: continue from the last finished step
        workflow_input = None if status == "unfinished" else {"case_id": case_id}
        self.workflow.invoke(workflow_input, _config(case_id))
        return self.get_case(case_id)

    def decide(self, case_id: int, decision: str, reason: str, decided_by: str) -> dict:
        self._find(case_id)
        status = self._status(self._state(case_id))
        if status != "waiting":
            raise NotAllowed(f"case {case_id} is {status}, not waiting for a decision")
        answer = {"decision": decision, "reason": reason, "decided_by": decided_by}
        self.workflow.invoke(Command(resume=answer), _config(case_id))
        return self.get_case(case_id)

    # Helpers
    def _find(self, case_id: int) -> pd.Series:
        if case_id not in self.cases_by_id.index:
            raise CaseNotFound(f"no case {case_id} (it may be in the test set, which is hidden)")
        return self.cases_by_id.loc[case_id]

    def _state(self, case_id: int):
        return self.workflow.get_state(_config(case_id))

    def _status(self, state) -> str:
        """Worked out from what LangGraph saved, so there is no second copy that could disagree."""
        if not state.values:
            return "new"
        if state.next == ("human_review",):
            return "waiting"
        if state.next:
            return "unfinished"
        return "closed" if state.values["human_decision"]["decision"] == "close" else "escalated"

    def _statuses_of_started_cases(self) -> dict[int, str]:
        with self.checkpointer.cursor(transaction=False) as cursor:
            cursor.execute("SELECT DISTINCT thread_id FROM checkpoints")
            started = {int(row[0]) for row in cursor.fetchall()}
        return {case_id: self._status(self._state(case_id)) for case_id in started}

    def _summary(self, case: pd.Series, status: str) -> dict:
        return {
            "case_id": int(case["case_id"]),
            "account": case["account"],
            "rules": list(case["rules"]),
            "n_alerts": int(case["n_alerts"]),
            "opened": case["opened"].isoformat(),
            "as_of": case["as_of"].isoformat(),
            "status": status,
        }


def _config(case_id: int) -> dict:
    return {"configurable": {"thread_id": str(case_id)}}


def _without_evidence(answer: dict | None) -> dict | None:
    if answer is None:
        return None
    return {key: value for key, value in answer.items() if key != "evidence"}

"""What human invertigator decided on earlier cases. So that a later investigation can see it."""

import json
from pathlib import Path

import pandas as pd

from aml_alert_investigator.data.loading import PROCESSED_DIR

DECISIONS_PATH = PROCESSED_DIR / "decisions.jsonl"
COLUMNS = ["case_id", "account", "decision", "reason", "decided_by", "decided_at"]


def record_decision(case_id: int, account: str, decision: str, reason: str, decided_by: str, decided_at,
                    path: Path = DECISIONS_PATH) -> None:
    if decision not in ("close", "escalate"):
        raise ValueError(f"decision must be 'close' or 'escalate', got {decision!r}")
    row = {
        "case_id": int(case_id),
        "account": account,
        "decision": decision,
        "reason": reason,
        "decided_by": decided_by,
        "decided_at": pd.Timestamp(decided_at).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(row) + "\n")


def load_decisions(path: Path = DECISIONS_PATH) -> pd.DataFrame:
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            rows.append(json.loads(line))
    decisions = pd.DataFrame(rows, columns=COLUMNS)
    decisions["decided_at"] = pd.to_datetime(decisions["decided_at"])
    return decisions

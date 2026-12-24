"""Nightly replay: run every rule at each night's cutoff and group alerts into cases."""

import pandas as pd

from aml_alert_investigator.detection.rules import RULES

CASE_OPEN_DAYS = 3


def build_data_tables(
    tx: pd.DataFrame, start: str = "2022-09-01 23:59:59", days: int = 10, rules=RULES
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (alerts, cases)."""
    cutoffs = pd.date_range(start, periods=days, freq="D")
    case_map: dict = {}   # account -> (case_id, opened)
    counter = 1
    rows = []

    for cutoff in cutoffs:
        for fx in rules:
            rule_alerts = fx(tx, cutoff)
            for i, alert in rule_alerts.iterrows():
                existing_case = case_map.get(alert["account"])
                if existing_case is None or (cutoff - existing_case[1] >= pd.Timedelta(days=CASE_OPEN_DAYS)):
                    case_id = counter
                    case_map[alert["account"]] = (case_id, cutoff)
                    counter += 1
                else:
                    case_id = existing_case[0]
                rows.append((alert["account"], alert["rule"], alert["details"],
                             alert["as_of"], case_id, alert["window_start"]))

    alerts = pd.DataFrame(rows, columns=["account", "rule", "details", "as_of", "case_id", "window_start"])
    cases = alerts.groupby("case_id").agg(
        account=("account", "first"),
        opened=("as_of", "min"),
        as_of=("as_of", "max"),
        window_start=("window_start", "min"),
        n_alerts=("case_id", "size"),
        rules=("rule", "unique"),
    ).reset_index()
    cases["rules"] = cases["rules"].apply(list)
    return alerts, cases

"""Score a run against the answer key.

To run: uv run python -m aml_alert_investigator.evals.score_eval --split tune --label v1
"""

import argparse
import json
import re

import pandas as pd

from aml_alert_investigator.data.loading import PROCESSED_DIR
from aml_alert_investigator.evals.run_eval import RESULTS_DIR

DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def load_run(split: str, label: str) -> pd.DataFrame:
    eval_set = pd.read_parquet(PROCESSED_DIR / f"eval_{split}.parquet")
    with (RESULTS_DIR / f"{split}_{label}.jsonl").open() as f:
        results = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    missing = len(eval_set) - eval_set["case_id"].isin(results["case_id"]).sum()
    if missing:
        print(f"Note: {missing} of {len(eval_set)} cases have no result yet")
    return eval_set.merge(results, on="case_id")


def _find_dates(tool_result: dict) -> list[str]:
    """Every date-time in a tool result: turn it into text, then search the text."""
    text = json.dumps(tool_result)
    return DATETIME.findall(text)


def _trajectory(row: pd.Series) -> pd.Series:
    as_of = pd.Timestamp(row["as_of"])
    n_dates_after_as_of = 0
    looked_at_other_accounts = False

    for item in row["evidence"].values():
        for date in _find_dates(item["result"]):
            if pd.Timestamp(date) > as_of:
                n_dates_after_as_of += 1
        if item["input"]["account"] != row["account"]:
            looked_at_other_accounts = True

    return pd.Series({
        "n_dates_after_as_of": n_dates_after_as_of,
        "looked_at_other_accounts": looked_at_other_accounts,
    })


def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "0/0"


def _count(cases: pd.DataFrame, recommendation: str) -> int:
    matches = cases[cases["recommendation"] == recommendation]
    return len(matches)


def _print_outcome(cases: pd.DataFrame) -> None:
    """The two main numbers: laundering cases missed and innocent cases cleared."""
    laundering = cases[cases["is_laundering"]]
    innocent = cases[~cases["is_laundering"]]
    n_missed = _count(laundering, "close")
    n_caught = len(laundering) - n_missed
    n_cleared = _count(innocent, "close")

    print(f"  Laundering cases missed (closed):  {_pct(n_missed, len(laundering))}")
    print(f"  Laundering cases caught (recall):  {_pct(n_caught, len(laundering))}")
    print(f"  Innocent cases cleared (closed):   {_pct(n_cleared, len(innocent))}")


def _print_recommendations(name: str, cases: pd.DataFrame) -> None:
    n_close = _count(cases, "close")
    n_escalate = _count(cases, "escalate")
    n_needs_human = _count(cases, "needs_human")
    print(f"  {name}: {n_close} close, {n_escalate} escalate, {n_needs_human} needs_human")


def _print_trajectory(cases: pd.DataFrame) -> None:
    trajectory = cases.apply(_trajectory, axis=1)
    saw_future = trajectory["n_dates_after_as_of"] > 0
    closed = cases["recommendation"] == "close"
    only_own_account = ~trajectory["looked_at_other_accounts"].astype(bool)
    n_closed_only_own = (closed & only_own_account).sum()

    print(f"  Cases that saw data after as_of (must be 0): {saw_future.sum()}")
    print(f"  Closed without looking at another account: {_pct(n_closed_only_own, closed.sum())}")
    print(f"  Model calls per case: {cases['n_model_calls'].mean():.1f}")
    print(f"  Tool calls per case:  {cases['n_tool_calls'].mean():.1f}")
    print(f"  Seconds per case:     {cases['seconds'].mean():.0f}")


def score(df: pd.DataFrame) -> None:
    laundering = df[df["is_laundering"]]
    innocent = df[~df["is_laundering"]]

    print(f"{len(df)} cases: {len(laundering)} laundering, {len(innocent)} innocent")
    _print_outcome(df)

    print("\nRecommendations:")
    _print_recommendations("laundering", laundering)
    _print_recommendations("innocent", innocent)

    for rule_mix in sorted(df["rule_mix"].unique()):
        print(f"\n{rule_mix}:")
        _print_outcome(df[df["rule_mix"] == rule_mix])

    print("\nWhy runs stopped:")
    print(df["stop_reason"].value_counts().to_string())

    print("\nHow the agent worked:")
    _print_trajectory(df)

    missed = laundering[laundering["recommendation"] == "close"]
    if len(missed) > 0:
        print("\nMissed laundering cases (to read):")
        columns = ["case_id", "account", "rule_mix", "n_laundering_txns", "n_model_calls"]
        print(missed[columns].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["tune", "test"], default="tune")
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    score(load_run(args.split, args.label))


if __name__ == "__main__":
    main()

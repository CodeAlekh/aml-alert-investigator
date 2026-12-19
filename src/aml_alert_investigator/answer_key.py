"""Ground truth per case, used to grade the agents."""

import pandas as pd


def build_answer_key(tx: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """A case is true if a laundering transaction touched its account (as sender OR receiver)
    inside the period the rule looked at: window_start < ts <= as_of."""
    laund = tx[tx["is_laundering"] == 1]
    rows = []
    for i, case in cases.iterrows():
        in_period = (laund["ts"] > case["window_start"]) & (laund["ts"] <= case["as_of"])
        touches = (laund["from_account"] == case["account"]) | (laund["to_account"] == case["account"])
        n = int((in_period & touches).sum())
        rows.append((case["case_id"], n > 0, n))
    return pd.DataFrame(rows, columns=["case_id", "is_laundering", "n_laundering_txns"])

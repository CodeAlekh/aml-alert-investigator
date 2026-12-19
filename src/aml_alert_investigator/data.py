"""Loading the AMLworld HI-Small transactions."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "amlworld"
PROCESSED_DIR = ROOT / "data" / "processed"
TXNS = RAW_DIR / "HI-Small_Trans.csv"


def load_transactions(path: Path = TXNS, end: str = "2022-09-11") -> pd.DataFrame:
    tx = pd.read_csv(
        path,
        dtype={"From Bank": "str", "To Bank": "str", "Account": "str", "Account.1": "str"},
    )
    tx.columns = [
        "ts", "from_bank", "from_account", "to_bank", "to_account",
        "amount_received", "receiving_currency", "amount_paid", "payment_currency",
        "payment_format", "is_laundering",
    ]
    tx["ts"] = pd.to_datetime(tx["ts"], format="%Y/%m/%d %H:%M")
    return tx[tx["ts"] < end].copy()


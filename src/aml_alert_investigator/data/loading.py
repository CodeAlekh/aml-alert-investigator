"""Loading the AMLworld HI-Small transactions and accounts."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "amlworld"
PROCESSED_DIR = ROOT / "data" / "processed"
TXNS = RAW_DIR / "HI-Small_Trans.csv"
ACCOUNTS = RAW_DIR / "HI-Small_accounts.csv"


def make_account_id(bank: pd.Series, account_number: pd.Series) -> pd.Series:
    # One unique ID per account: account numbers repeat across banks, so join bank and number
    return bank.str.lstrip("0") + ":" + account_number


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
    tx["from_account"] = make_account_id(tx["from_bank"], tx["from_account"])
    tx["to_account"] = make_account_id(tx["to_bank"], tx["to_account"])
    return tx[tx["ts"] < end].copy()


def load_accounts(path: Path = ACCOUNTS) -> pd.DataFrame:
    accounts = pd.read_csv(path, dtype=str)
    accounts.columns = ["bank_name", "bank_id", "account_number", "entity_id", "entity_name"]
    accounts["account"] = make_account_id(accounts["bank_id"], accounts["account_number"])
    # Change "Corporation #33520" to "Corporation"
    accounts["entity_type"] = accounts["entity_name"].str.split(" #").str[0]
    return accounts

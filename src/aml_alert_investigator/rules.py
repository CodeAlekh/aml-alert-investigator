"""Detection rules. Each rule takes (tx, cutoff) and returns one row per alert with the
columns: account, rule, details, as_of, window_start."""

import json

import pandas as pd
from pandas import DataFrame


def fan_in(tx: pd.DataFrame, cutoff: pd.Timestamp, hours: int = 48, min_senders: int = 5) -> pd.DataFrame:
    """Accounts that received money today from >= min_senders distinct senders over the last `hours`."""
    start = cutoff - pd.Timedelta(hours=hours)
    window = tx[(tx["ts"] > start) & (tx["ts"] <= cutoff) & (tx["from_account"] != tx["to_account"])]
    today = window[window["ts"] > cutoff - pd.Timedelta("24h")]
    window = window[window["to_account"].isin(today["to_account"])]
    sender_agg = window.groupby("to_account").agg(n_senders=("from_account", "nunique"))
    sender_agg = sender_agg[sender_agg["n_senders"] >= min_senders].sort_values("n_senders", ascending=False)
    sender_agg = sender_agg.reset_index().rename(columns={"to_account": "account"})
    sender_agg["rule"] = f"FAN_IN_{hours}H"
    sender_agg["as_of"] = cutoff
    sender_agg["window_start"] = start
    sender_agg["details"] = sender_agg["n_senders"].map(
        lambda x: json.dumps({"n_senders": int(x), "window_hours": hours})
    )
    return sender_agg[["account", "rule", "details", "as_of", "window_start"]]


def fan_out(tx: pd.DataFrame, cutoff: pd.Timestamp, hours: int = 48, min_receivers: int = 10) -> pd.DataFrame:
    """Accounts that sent money today to >= min_receivers distinct receivers over the last `hours`."""
    start = cutoff - pd.Timedelta(hours=hours)
    window = tx[(tx["ts"] > start) & (tx["ts"] <= cutoff) & (tx["from_account"] != tx["to_account"])]
    today = window[window["ts"] > cutoff - pd.Timedelta("24h")]
    window = window[window["from_account"].isin(today["from_account"])]
    receiver_agg = window.groupby("from_account").agg(n_receivers=("to_account", "nunique"))
    receiver_agg = receiver_agg[receiver_agg["n_receivers"] >= min_receivers].sort_values("n_receivers", ascending=False)
    receiver_agg = receiver_agg.reset_index().rename(columns={"from_account": "account"})
    receiver_agg["rule"] = f"FAN_OUT_{hours}H"
    receiver_agg["as_of"] = cutoff
    receiver_agg["window_start"] = start
    receiver_agg["details"] = receiver_agg["n_receivers"].map(
        lambda x: json.dumps({"n_receivers": int(x), "window_hours": hours})
    )
    return receiver_agg[["account", "rule", "details", "as_of", "window_start"]]

def rapid_movement(tx: pd.DataFrame, cutoff: pd.Timestamp, hours: int = 24, min_ratio: float = 0.9, max_ratio: float = 1.1):
    start = cutoff - pd.Timedelta(hours=hours)
    window = tx[(tx["ts"] > start) & (tx["ts"] <= cutoff) & (tx["from_account"] != tx["to_account"])]
    today = window[window["ts"] > cutoff - pd.Timedelta("24h")]
    money_in = window[window['to_account'].isin(today['to_account'])]
    money_out = window[window['from_account'].isin(today['from_account'])]
    money_in_agg = money_in.groupby(['to_account','receiving_currency']).agg(amount_in=('amount_received', 'sum'))
    money_out_agg = money_out.groupby(['from_account','payment_currency']).agg(amount_out=('amount_paid', 'sum'))
    # Reset index and rename columns
    money_in_agg = money_in_agg.reset_index().rename(columns={"to_account": "account", "receiving_currency": "currency"})
    money_out_agg = money_out_agg.reset_index().rename(columns={"from_account": "account", "payment_currency": "currency"})
    money_in_and_out = money_in_agg.merge(money_out_agg, on=["account", "currency"])
    alerts = money_in_and_out[
        (money_in_and_out['amount_out'] >= min_ratio * money_in_and_out['amount_in']) &
        ((money_in_and_out['amount_out'] <= max_ratio * money_in_and_out['amount_in']))
    ]
    alerts = alerts.drop_duplicates("account")
    alerts['rule'] = f'RAPID_MOVEMENT_{hours}H'
    alerts['as_of'] = cutoff
    alerts['window_start'] = start
    alerts['details'] = alerts.apply(
        lambda r: json.dumps({"currency": r["currency"], "amount_in": round(r['amount_in'], 2), "window_hours": hours,
                              "amount_out": round(r["amount_out"], 2), "ratio": round(r['amount_out']/r['amount_in'], 2)}
                             ), axis = 1
    )
    return alerts[['account', 'rule', 'details', 'as_of', 'window_start']]
    

RULES = [fan_in, fan_out, rapid_movement]

import pandas as pd


def get_counterparties(tx: pd.DataFrame, as_of, account, direction="in", recent_hours=48, limit=20) -> dict:
    as_of = pd.Timestamp(as_of)
    # Only past txns and no self-transfers
    txn = tx[(tx['ts'] <= as_of) & (tx['from_account'] != tx['to_account'])]

    if not ((txn['from_account'] == account) | (txn['to_account'] == account)).any():
        return {"error": f"No transactions found for account {account} up to {as_of.isoformat()}"}

    if direction == 'in':
        txn = txn[txn['to_account'] == account]
        txn = txn[['ts', 'from_account', 'receiving_currency', 'amount_received']]
    elif direction == 'out':
        txn = txn[txn['from_account'] == account]
        txn = txn[['ts', 'to_account', 'payment_currency', 'amount_paid']]
    else:
        return {"error": f"direction must be 'in' or 'out', got {direction!r}"}
    txn.columns = ['ts', 'counterparty_account', 'currency', 'amount']

    # Split each payment into recent (inside the window) or before
    window_start = as_of - pd.Timedelta(hours=recent_hours)
    txn['is_recent'] = txn['ts'] > window_start
    txn = txn.assign(recent_amount=txn['amount'].where(txn['is_recent'], 0.0))

    txn_grp = txn.groupby('counterparty_account').agg(
        first_seen=('ts', 'min'),
        n_payments_recent=('is_recent', 'sum'),
        n_payments_total=('ts', 'count'),
        amount_recent=('recent_amount', 'sum'),
        currency=('currency', 'first'),
    )
    txn_grp['n_payments_before'] = txn_grp['n_payments_total'] - txn_grp['n_payments_recent']
    txn_grp['is_new'] = txn_grp['n_payments_before'] == 0

    # Keep only recent senders/receivers and sort by amount biggest first
    recent = txn_grp[txn_grp['n_payments_recent'] > 0].sort_values('amount_recent', ascending=False)
    top = recent.head(limit)

    # List of counterparties to return
    counterparties = [
        {
            "account": str(cp),
            "first_seen": row['first_seen'].isoformat(),
            "n_payments_recent": int(row['n_payments_recent']),
            "amount_recent": round(float(row['amount_recent']), 2),
            "currency": str(row['currency']),
            "n_payments_before": int(row['n_payments_before']),
            "is_new": bool(row['is_new']),
        }
        for cp, row in top.iterrows()
    ]

    return {
        "account": str(account),
        "direction": direction,
        "as_of": as_of.isoformat(),
        "recent_hours": int(recent_hours),
        "history_starts": tx['ts'].min().isoformat(),
        "n_counterparties": int(len(recent)),
        "n_new": int(recent['is_new'].sum()),
        "counterparties": counterparties,
        "truncated": bool(len(recent) > limit),
    }

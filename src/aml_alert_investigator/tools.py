import json

import pandas as pd

from aml_alert_investigator.currency import to_usd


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
    txn['amount_usd'] = to_usd(txn['amount'], txn['currency'])

    # Split each payment into recent (inside the window) or before
    window_start = as_of - pd.Timedelta(hours=recent_hours)
    txn['is_recent'] = txn['ts'] > window_start
    txn['recent_amount_usd'] = txn['amount_usd'].where(txn['is_recent'], 0.0)

    txn_grp = txn.groupby('counterparty_account').agg(
        first_seen=('ts', 'min'),
        n_payments_recent=('is_recent', 'sum'),
        n_payments_total=('ts', 'count'),
        amount_recent_usd=('recent_amount_usd', 'sum'),
    )
    txn_grp['n_payments_before'] = txn_grp['n_payments_total'] - txn_grp['n_payments_recent']
    txn_grp['is_new'] = txn_grp['n_payments_before'] == 0

    # Keep only recent senders/receivers and sort by amount biggest first
    recent = txn_grp[txn_grp['n_payments_recent'] > 0].sort_values('amount_recent_usd', ascending=False)
    top = recent.head(limit)

    # List of counterparties to return
    recent_txn = txn[txn['is_recent']]
    counterparties = []
    for cp, row in top.iterrows():
        payments = recent_txn[recent_txn['counterparty_account'] == cp]
        counterparties.append({
            "account": str(cp),
            "first_seen": row['first_seen'].isoformat(),
            "n_payments_recent": int(row['n_payments_recent']),
            "amount_recent_usd": round(float(row['amount_recent_usd']), 2),
            "currencies": sorted(payments['currency'].unique()),
            "n_payments_before": int(row['n_payments_before']),
            "is_new": bool(row['is_new']),
        })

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
    

# Count payments, total amount and distinct counterparties
def _summarise(rows, counterparty_col):
    return {
        "n_payments": int(len(rows)),
        "amount_usd": round(float(rows['amount_usd'].sum()), 2),
        "n_counterparties": int(rows[counterparty_col].nunique()),
    }

def get_activity_baseline(tx: pd.DataFrame, as_of, account, recent_hours: int =48) -> dict:
    as_of = pd.Timestamp(as_of)
    # Only past txns and no self-transfers
    txn = tx[(tx['ts'] <= as_of) & (tx['from_account'] != tx['to_account'])]

    if not ((txn['from_account'] == account) | (txn['to_account'] == account)).any():
        return {"error": f"No transactions found for account {account} up to {as_of.isoformat()}"}

    history_starts = tx['ts'].min()
    window_start = as_of - pd.Timedelta(hours=recent_hours)
    recent_days = recent_hours / 24
    baseline_days = max((window_start - history_starts).total_seconds() / 86400, 0.0)

    incoming = txn[txn['to_account'] == account]
    outgoing = txn[txn['from_account'] == account]
    incoming['amount_usd'] = to_usd(incoming['amount_received'], incoming['receiving_currency'])
    outgoing['amount_usd'] = to_usd(outgoing['amount_paid'], outgoing['payment_currency'])

    recent = {
        "in": _summarise(incoming[incoming['ts'] > window_start], 'from_account'),
        "out": _summarise(outgoing[outgoing['ts'] > window_start], 'to_account'),
    }

    # Less than a day of history then just return it
    if baseline_days < 1:
        return {
            "account": str(account),
            "as_of": as_of.isoformat(),
            "recent_hours": int(recent_hours),
            "history_starts": history_starts.isoformat(),
            "baseline_days": round(baseline_days, 2),
            "recent": recent,
            "baseline": None,
            "ratios": None,
            "baseline_note": "less than 1 day of history before the window",
        }

    baseline = {
        "in": _summarise(incoming[incoming['ts'] <= window_start], 'from_account'),
        "out": _summarise(outgoing[outgoing['ts'] <= window_start], 'to_account'),
    }

    # Recent per day divided by baseline per day
    ratios = {}
    no_activity = []
    for direction in ['in', 'out']:
        ratios[direction] = {}
        for key in ['n_payments', 'amount_usd', 'n_counterparties']:
            recent_per_day = recent[direction][key] / recent_days
            baseline_per_day = baseline[direction][key] / baseline_days
            if baseline_per_day == 0:
                ratios[direction][key] = None
            else:
                ratios[direction][key] = round(recent_per_day / baseline_per_day, 2)
        if baseline[direction]['n_payments'] == 0:
            no_activity.append(direction)

    note = None
    if no_activity:
        note = f"no {' or '.join(no_activity)} activity before the window"

    return {
        "account": str(account),
        "as_of": as_of.isoformat(),
        "recent_hours": int(recent_hours),
        "history_starts": history_starts.isoformat(),
        "baseline_days": round(baseline_days, 2),
        "recent": recent,
        "baseline": baseline,
        "ratios": ratios,
        "baseline_note": note,
    }


def get_transactions(tx: pd.DataFrame, as_of, account, direction="both", counterparty=None, start=None, end=None,
                     min_usd=None, max_usd=None, payment_format=None, limit=20) -> dict:
    as_of = pd.Timestamp(as_of)

    period_start = as_of - pd.Timedelta(hours=48)
    period_end = as_of
    if start is not None:
        period_start = pd.Timestamp(start)
    elif end is not None:
        period_start = tx['ts'].min()
    if end is not None:
        end_of_day = pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        period_end = min(end_of_day, as_of)   # never past the case date
    if period_start > period_end:
        return {"error": f"The period is empty: it starts {period_start.isoformat()} and ends {period_end.isoformat()}"}

    # Only past txns and no self-transfers
    txn = tx[(tx['ts'] <= as_of) & (tx['from_account'] != tx['to_account'])]

    if not ((txn['from_account'] == account) | (txn['to_account'] == account)).any():
        return {"error": f"No transactions found for account {account} up to {as_of.isoformat()}"}
    
    if direction not in ('in', 'out', 'both'):
        return {"error": f"direction must be 'in', 'out' or 'both', got {direction!r}"}

    txn = txn[(txn['ts'] >= period_start) & (txn['ts'] <= period_end)]

    columns = ['ts', 'direction', 'counterparty', 'amount', 'currency', 'payment_format']
    parts = []
    if direction in ('in', 'both'):
        incoming = txn[txn['to_account'] == account]
        incoming = incoming[['ts', 'from_account', 'amount_received', 'receiving_currency', 'payment_format']]
        incoming.columns = ['ts', 'counterparty', 'amount', 'currency', 'payment_format']
        parts.append(incoming.assign(direction='in')[columns])
    if direction in ('out', 'both'):
        outgoing = txn[txn['from_account'] == account]
        outgoing = outgoing[['ts', 'to_account', 'amount_paid', 'payment_currency', 'payment_format']]
        outgoing.columns = ['ts', 'counterparty', 'amount', 'currency', 'payment_format']
        parts.append(outgoing.assign(direction='out')[columns])
    rows = pd.concat(parts)
    rows['amount_usd'] = to_usd(rows['amount'], rows['currency'])

    if counterparty is not None:
        rows = rows[rows['counterparty'] == counterparty]
    if min_usd is not None:
        rows = rows[rows['amount_usd'] >= min_usd]
    if max_usd is not None:
        rows = rows[rows['amount_usd'] <= max_usd]
    if payment_format is not None:
        rows = rows[rows['payment_format'] == payment_format]

    rows = rows.sort_values('ts')

    # Frequency of each  payentformat, e.g. {"ACH": 12, "Wire": 3}
    payment_formats = {}
    for fmt, count in rows['payment_format'].value_counts().items():
        payment_formats[str(fmt)] = int(count)

    # Time between one payment and the next in hours.
    if len(rows) >= 2:
        time_between = rows['ts'].diff()
        hours_between = time_between.dt.total_seconds() / 3600
        median_gap_hours = round(float(hours_between.median()), 2)
    else:
        median_gap_hours = None

    money_in = rows[rows['direction'] == 'in']
    money_out = rows[rows['direction'] == 'out']
    summary = {
        "total_in_usd": round(float(money_in['amount_usd'].sum()), 2),
        "total_out_usd": round(float(money_out['amount_usd'].sum()), 2),
        "payment_formats": payment_formats,
        "median_gap_hours": median_gap_hours,
    }

    # Rows are sorted oldest first, so the last `limit` rows are the newest ones
    to_return = rows.tail(limit)
    transactions = [
        {
            "ts": row['ts'].isoformat(),
            "direction": row['direction'],
            "counterparty": str(row['counterparty']),
            "amount": round(float(row['amount']), 2),
            "currency": str(row['currency']),
            "amount_usd": round(float(row['amount_usd']), 2),
            "payment_format": str(row['payment_format']),
        }
        for _, row in to_return.iterrows()
    ]

    return {
        "account": str(account),
        "as_of": as_of.isoformat(),
        "direction": direction,
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "filters": {
            "counterparty": counterparty,
            "min_usd": min_usd,
            "max_usd": max_usd,
            "payment_format": payment_format,
        },
        "n_total": int(len(rows)),
        "n_shown": int(len(to_return)),
        "truncated": bool(len(rows) > limit),
        "summary": summary,
        "transactions": transactions,
    }


def get_account_profile(accounts: pd.DataFrame, account, limit=10) -> dict:
    matching_account = accounts[accounts['account'] == account]
    if len(matching_account) == 0:
        return {"error": f"Account {account} not found in the bank's account records"}
    record = matching_account.iloc[0]

    # Other accounts held by the same customer
    same_entity = accounts[(accounts['entity_id'] == record['entity_id']) & (accounts['account'] != account)]
    other_accounts = same_entity['account'].head(limit).tolist()

    return {
        "account": str(account),
        "account_number": str(record['account_number']),
        "bank_name": str(record['bank_name']),
        "bank_id": str(record['bank_id']),
        "entity_id": str(record['entity_id']),
        "entity_type": str(record['entity_type']),
        "n_other_accounts_same_entity": int(len(same_entity)),
        "other_accounts_same_entity": [str(a) for a in other_accounts],
        "other_accounts_truncated": bool(len(same_entity) > limit),
    }


def get_alert_history(alerts: pd.DataFrame, as_of, account, case_id=None, limit=20) -> dict:
    as_of = pd.Timestamp(as_of)

    rows = alerts[(alerts['account'] == account) & (alerts['as_of'] <= as_of)]
    rows = rows.sort_values('as_of')

    # How many times each rule fired, e.g. {"FAN_IN_48H": 2}
    rule_counts = {}
    for rule, count in rows['rule'].value_counts().items():
        rule_counts[str(rule)] = int(count)

    earlier_case_ids = rows.loc[rows['case_id'] != case_id, 'case_id'].unique()

    to_return = rows.tail(limit)
    alert_list = [
        {
            "as_of": row['as_of'].isoformat(),
            "rule": str(row['rule']),
            "details": json.loads(row['details']),
            "case_id": int(row['case_id']),
            "in_current_case": bool(row['case_id'] == case_id),
        }
        for _, row in to_return.iterrows()
    ]

    return {
        "account": str(account),
        "as_of": as_of.isoformat(),
        "n_alerts": int(len(rows)),
        "n_earlier_cases": int(len(earlier_case_ids)),
        "rule_counts": rule_counts,
        "alerts": alert_list,
        "truncated": bool(len(rows) > limit),
    }

import json

import pandas as pd

from aml_alert_investigator.data.currency import to_usd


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
    

def get_daily_activity(tx: pd.DataFrame, as_of, account) -> dict:
    as_of = pd.Timestamp(as_of)
    # Only past txns and no self-transfers
    txn = tx[(tx['ts'] <= as_of) & (tx['from_account'] != tx['to_account'])]
    txn = txn[(txn['from_account'] == account) | (txn['to_account'] == account)]
    if len(txn) == 0:
        return {"error": f"No transactions found for account {account} up to {as_of.isoformat()}"}

    # Set time to 00:00
    txn['day'] = txn['ts'].dt.normalize()

    incoming = txn[txn['to_account'] == account]
    outgoing = txn[txn['from_account'] == account]
    incoming['amount_usd'] = to_usd(incoming['amount_received'], incoming['receiving_currency'])
    outgoing['amount_usd'] = to_usd(outgoing['amount_paid'], outgoing['payment_currency'])

    # One row per day
    history_starts = tx['ts'].min()
    days = []
    for day in pd.date_range(history_starts.normalize(), as_of.normalize()):
        day_in = incoming[incoming['day'] == day]
        day_out = outgoing[outgoing['day'] == day]
        days.append({
            "date": day.strftime('%Y-%m-%d'),
            "n_in": len(day_in),
            "usd_in": round(float(day_in['amount_usd'].sum()), 2),
            "senders": int(day_in['from_account'].nunique()),
            "n_out": len(day_out),
            "usd_out": round(float(day_out['amount_usd'].sum()), 2),
            "receivers": int(day_out['to_account'].nunique()),
        })

    return {
        "account": str(account),
        "as_of": as_of.isoformat(),
        "history_starts": history_starts.isoformat(),
        "first_payment": txn['ts'].min().isoformat(),
        "days": days,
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


def follow_money(tx: pd.DataFrame, as_of, account, direction, start, end, max_steps=3, top=5, hours=48) -> dict:
    as_of = pd.Timestamp(as_of)

    if direction == 'out':
        account_col, other_col, amount_col, currency_col = 'from_account', 'to_account', 'amount_paid', 'payment_currency'
        total_name, list_name = 'total_paid_usd', 'paid_to'
    elif direction == 'in':
        account_col, other_col, amount_col, currency_col = 'to_account', 'from_account', 'amount_received', 'receiving_currency'
        total_name, list_name = 'total_received_usd', 'received_from'
    else:
        return {"error": f"direction must be 'in' or 'out', got {direction!r}"}

    # Only past txns and no self-transfers
    txn = tx[(tx['ts'] <= as_of) & (tx['from_account'] != tx['to_account'])]
    if not ((txn['from_account'] == account) | (txn['to_account'] == account)).any():
        return {"error": f"No transactions found for account {account} up to {as_of.isoformat()}"}

    period_start = pd.Timestamp(start)
    end_of_day = pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    period_end = min(end_of_day, as_of)   # never past the case date
    if period_start > period_end:
        return {"error": f"The period is empty: it starts {period_start.isoformat()} and ends {period_end.isoformat()}"}

    time_limit = pd.Timedelta(hours=hours)
    seen = {account}
    to_follow = {account: (period_start, period_end)}   # account -> the period to look at
    results = []

    for step in range(1, max_steps + 1):
        payments = txn[txn[account_col].isin(list(to_follow))]
        payments['amount_usd'] = to_usd(payments[amount_col], payments[currency_col])
        next_to_follow = {}

        for current, (window_start, window_end) in to_follow.items():
            rows = payments[payments[account_col] == current]
            rows = rows[(rows['ts'] >= window_start) & (rows['ts'] <= window_end)]

            # One line per account on the other side, largest amount first
            others = rows.groupby(other_col).agg(
                n_payments=('ts', 'count'),
                amount_usd=('amount_usd', 'sum'),
                first=('ts', 'min'),
                last=('ts', 'max'),
            )
            others = others.sort_values('amount_usd', ascending=False)

            largest = []
            for other, row in others.head(top).iterrows():
                largest.append({
                    "account": str(other),
                    "n_payments": int(row['n_payments']),
                    "amount_usd": round(float(row['amount_usd']), 2),
                    "first": row['first'].isoformat(),
                    "last": row['last'].isoformat(),
                    "already_in_chain": other in seen,
                })

                # Going out, look at what happened after the money arrived. Going in, before it left.
                if direction == 'out':
                    next_start = row['first']
                    next_end = min(row['last'] + time_limit, as_of)
                else:
                    next_start = row['first'] - time_limit
                    next_end = row['last']

                if other not in seen:
                    seen.add(other)
                    next_to_follow[other] = (next_start, next_end)
                elif other in next_to_follow:
                    # Reached twice in the same step: cover both periods
                    old_start, old_end = next_to_follow[other]
                    next_to_follow[other] = (min(old_start, next_start), max(old_end, next_end))

            results.append({
                "step": step,
                "account": str(current),
                "period_start": window_start.isoformat(),
                "period_end": window_end.isoformat(),
                "n_counterparties": len(others),
                total_name: round(float(rows['amount_usd'].sum()), 2),
                list_name: largest,
            })

        to_follow = next_to_follow

    return {
        "account": str(account),
        "as_of": as_of.isoformat(),
        "direction": direction,
        "chain": results,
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


def get_customer_accounts(tx: pd.DataFrame, accounts: pd.DataFrame, as_of, account, limit=10) -> dict:
    as_of = pd.Timestamp(as_of)
    matching_account = accounts[accounts['account'] == account]
    if len(matching_account) == 0:
        return {"error": f"Account {account} not found in the bank's account records"}
    record = matching_account.iloc[0]
    own_accounts = accounts.loc[accounts['entity_id'] == record['entity_id'], 'account']

    # Only past txns and no self-transfers
    txn = tx[(tx['ts'] <= as_of) & (tx['from_account'] != tx['to_account'])]
    incoming = txn[txn['to_account'].isin(own_accounts)]
    outgoing = txn[txn['from_account'].isin(own_accounts)]
    incoming['amount_usd'] = to_usd(incoming['amount_received'], incoming['receiving_currency'])
    outgoing['amount_usd'] = to_usd(outgoing['amount_paid'], outgoing['payment_currency'])

    # Is the other side of the payment also one of this customer's accounts?
    incoming['is_own'] = incoming['from_account'].isin(own_accounts)
    outgoing['is_own'] = outgoing['to_account'].isin(own_accounts)
    from_others = incoming[~incoming['is_own']]
    to_others = outgoing[~outgoing['is_own']]
    between_own = outgoing[outgoing['is_own']]

    # The accounts that moved the most money (in plus out), with the given account always first
    money_in = incoming.groupby('to_account')['amount_usd'].sum()
    money_out = outgoing.groupby('from_account')['amount_usd'].sum()
    moved = money_in.add(money_out, fill_value=0).sort_values(ascending=False)
    other_accounts = [a for a in moved.index if a != account]
    to_show = [account] + other_accounts[:limit - 1]

    account_list = []
    for own_account in to_show:
        account_in = incoming[incoming['to_account'] == own_account]
        account_out = outgoing[outgoing['from_account'] == own_account]
        account_list.append({
            "account": str(own_account),
            "n_in": len(account_in),
            "usd_in": round(float(account_in['amount_usd'].sum()), 2),
            "usd_in_from_own": round(float(account_in.loc[account_in['is_own'], 'amount_usd'].sum()), 2),
            "n_out": len(account_out),
            "usd_out": round(float(account_out['amount_usd'].sum()), 2),
            "usd_out_to_own": round(float(account_out.loc[account_out['is_own'], 'amount_usd'].sum()), 2),
        })

    return {
        "account": str(account),
        "as_of": as_of.isoformat(),
        "history_starts": tx['ts'].min().isoformat(),
        "entity_id": str(record['entity_id']),
        "entity_type": str(record['entity_type']),
        "n_accounts": len(own_accounts),
        "n_accounts_with_payments": len(moved),
        "from_others": {
            "n_payments": len(from_others),
            "amount_usd": round(float(from_others['amount_usd'].sum()), 2),
            "n_senders": int(from_others['from_account'].nunique()),
        },
        "to_others": {
            "n_payments": len(to_others),
            "amount_usd": round(float(to_others['amount_usd'].sum()), 2),
            "n_receivers": int(to_others['to_account'].nunique()),
        },
        "between_own_accounts": {
            "n_payments": len(between_own),
            "amount_usd": round(float(between_own['amount_usd'].sum()), 2),
        },
        "accounts": account_list,
        "truncated": len(other_accounts) > limit - 1,
    }


def get_alert_history(alerts: pd.DataFrame, as_of, account, case_id=None, decisions=None, limit=20) -> dict:
    as_of = pd.Timestamp(as_of)

    rows = alerts[(alerts['account'] == account) & (alerts['as_of'] <= as_of)]
    rows = rows.sort_values('as_of')

    # How many times each rule fired, e.g. {"FAN_IN_48H": 2}
    rule_counts = {}
    for rule, count in rows['rule'].value_counts().items():
        rule_counts[str(rule)] = int(count)

    # Other cases on this account, with what was decided (if a decision was recorded by as_of)
    other_rows = rows[rows['case_id'] != case_id]
    earlier_case_ids = other_rows['case_id'].unique()
    earlier_cases = []
    for other_id in earlier_case_ids[-limit:]:
        case_alerts = other_rows[other_rows['case_id'] == other_id]
        earlier_case = {
            "case_id": int(other_id),
            "first_alert": case_alerts['as_of'].min().isoformat(),
            "last_alert": case_alerts['as_of'].max().isoformat(),
            "decision": None,
            "reason": None,
            "decided_at": None,
        }
        if decisions is not None:
            decided = decisions[(decisions['case_id'] == other_id) & (decisions['account'] == account)]
            decided = decided[decided['decided_at'] <= as_of].sort_values('decided_at')
            if len(decided) > 0:
                latest = decided.iloc[-1]
                earlier_case["decision"] = str(latest['decision'])
                earlier_case["reason"] = str(latest['reason'])
                earlier_case["decided_at"] = latest['decided_at'].isoformat()
        earlier_cases.append(earlier_case)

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
        "earlier_cases": earlier_cases,
        "rule_counts": rule_counts,
        "alerts": alert_list,
        "truncated": bool(len(rows) > limit),
    }

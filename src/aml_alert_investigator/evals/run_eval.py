"""Run the agent over an eval set and save one result per case.

To run: uv run --env-file .env python -m aml_alert_investigator.evals.run_eval --split tune --label haiku-v1 --workers 4

Use split = 'tune' or 'eval' to run tune and eval set respectively

"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
import pandas as pd

from aml_alert_investigator.agents.agent import HAIKU_5_5
from aml_alert_investigator.data.loading import PROCESSED_DIR, ROOT, load_accounts, load_transactions
from aml_alert_investigator.agents.investigator import investigate

RESULTS_DIR = ROOT / "data" / "results"
# Failures outside the agent
NOT_SAVED = {"api_error", "error"}
MAX_FAILURES_IN_A_ROW = 3


def _load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _first_of_each_class(eval_set: pd.DataFrame, n: int) -> pd.DataFrame:
    """n cases, half laundering and half innocent (the file lists all laundering cases first)."""
    return eval_set.groupby("is_laundering").head((n + 1) // 2).tail(n)


def _run_one(case: pd.Series, tx, accounts, alerts, client, model: str) -> dict:
    start = time.time()
    result = investigate(case, tx, accounts, alerts, client, model)
    return {
        "case_id": int(case["case_id"]),
        "model": model,
        "seconds": round(time.time() - start, 1),
        **result,
    }


def run_eval(eval_set: pd.DataFrame, out_path: Path, client, model: str, workers: int = 1) -> None:
    rows = _load_rows(out_path)
    other_models = {row["model"] for row in rows} - {model}
    if other_models:
        raise SystemExit(f"{out_path.name} already has results from {sorted(other_models)}, not {model}. Use a new --label.")

    done = {row["case_id"] for row in rows}
    remaining = eval_set[~eval_set["case_id"].isin(done)]
    print(f"{len(eval_set)} cases, {len(done)} already done, {len(remaining)} to run -> {out_path}")
    if remaining.empty:
        return

    tx = load_transactions()
    accounts = load_accounts()
    alerts = pd.read_parquet(PROCESSED_DIR / "alerts.parquet")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool, out_path.open("a") as out:
        futures = [pool.submit(_run_one, case, tx, accounts, alerts, client, model) for _, case in remaining.iterrows()]
        saved, failed, failures_in_a_row = 0, 0, 0
        for n, future in enumerate(as_completed(futures), start=1):
            # This future is already completed so we only write the files in this main thread
            if future.cancelled():
                continue
            row = future.result()
            if row["stop_reason"] in NOT_SAVED:
                failed += 1
                failures_in_a_row += 1
                print(f"[{n}/{len(remaining)}] case {row['case_id']}: NOT SAVED, {row['stop_reason']}: {row['reasoning'][:150]}")
                if failures_in_a_row == MAX_FAILURES_IN_A_ROW:
                    print(f"{failures_in_a_row} failures in a row: so stopping them.")
                    for f in futures:
                        f.cancel()
                continue

            failures_in_a_row = 0
            out.write(json.dumps(row, default=str) + "\n")
            out.flush()
            saved += 1
            print(f"[{n}/{len(remaining)}] case {row['case_id']}: {row['recommendation']} "
                  f"({row['stop_reason']}, {row['n_model_calls']} calls, {row['seconds']}s)")

    print(f"Saved {saved}, not saved {failed}. Total in file: {len(_load_rows(out_path))} of {len(eval_set)}.")


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["tune", "test"], default="tune")
    parser.add_argument("--label", required=True, help="name for this run, e.g. haiku-v1")
    parser.add_argument("--model", default=HAIKU_5_5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="only N cases, half laundering and half innocent (to try the runner)")
    args = parser.parse_args()

    eval_set = pd.read_parquet(PROCESSED_DIR / f"eval_{args.split}.parquet")
    if args.limit:
        eval_set = _first_of_each_class(eval_set, args.limit)

    # Anthropic() reads ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY from the environment
    client = anthropic.Anthropic(max_retries=3, timeout=300)
    print(f"Model {args.model} at {client.base_url}")

    run_eval(eval_set, RESULTS_DIR / f"{args.split}_{args.label}.jsonl", client, args.model, args.workers)


if __name__ == "__main__":
    main()

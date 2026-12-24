"""Build alerts, cases and the answer key, and save them to data/processed/.

Run: uv run python -m aml_alert_investigator.detection.build_cases
"""

from aml_alert_investigator.detection.answer_key import build_answer_key
from aml_alert_investigator.data.loading import PROCESSED_DIR, load_transactions
from aml_alert_investigator.detection.replay import build_data_tables


def main() -> None:
    tx = load_transactions()
    alerts, cases = build_data_tables(tx)
    answer_key = build_answer_key(tx, cases)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    alerts.to_parquet(PROCESSED_DIR / "alerts.parquet")
    cases.to_parquet(PROCESSED_DIR / "cases.parquet")
    answer_key.to_parquet(PROCESSED_DIR / "answer_key.parquet")

    print(f"{len(tx):,} transactions, {len(alerts):,} alerts, {len(cases):,} cases, "
          f"{answer_key['is_laundering'].sum()} true")


if __name__ == "__main__":
    main()

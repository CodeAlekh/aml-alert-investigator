"""Build the tune and test sets for the evals, and save them to data/processed/.

To run: uv run python -m aml_alert_investigator.evals.eval_sets

"""

import pandas as pd

from aml_alert_investigator.data.loading import PROCESSED_DIR

SEED = 42
FIRST_DAY, LAST_DAY = "2022-09-04", "2022-09-10"
N_TUNE, N_TEST = 50, 100


def _draw(combined: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    positives = combined[combined["n_laundering_txns"] >= 2].sample(n=n_per_class, random_state=seed)
    innocent = combined[~combined["is_laundering"]].sample(n=n_per_class, random_state=seed)
    return pd.concat([positives, innocent])


def build_eval_sets(cases: pd.DataFrame, answer_key: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = cases.merge(answer_key, on="case_id")
    combined = combined[(combined["as_of"] >= FIRST_DAY) & (combined["as_of"] < pd.Timestamp(LAST_DAY) + pd.Timedelta(days=1))]
    combined['rule_mix'] = combined["rules"].apply(lambda rules: "+".join(sorted(rules)))

    tune = _draw(combined, N_TUNE, seed)
    tune['split'] = 'tune'
    # Accounts in tune will not be in test, to remove any sense of direct correlation
    rest = combined[~combined["account"].isin(set(tune["account"]))]
    test = _draw(rest, N_TEST, seed)
    test['split'] = 'test'
    return tune.reset_index(drop=True), test.reset_index(drop=True)


def main():
    cases = pd.read_parquet(PROCESSED_DIR / "cases.parquet")
    answer_key = pd.read_parquet(PROCESSED_DIR / "answer_key.parquet")
    tune, test = build_eval_sets(cases, answer_key)

    tune.to_parquet(PROCESSED_DIR / "eval_tune.parquet")
    test.to_parquet(PROCESSED_DIR / "eval_test.parquet")

    for df in (tune, test):
        name = df["split"].iloc[0]
        print(f"\n{name}: {len(df)} cases, {df['is_laundering'].sum()} positives, "
              f"as_of {df['as_of'].min():%b %d} to {df['as_of'].max():%b %d}")
        print(pd.crosstab(df["rule_mix"], df["is_laundering"].map({True: "positive", False: "innocent"})))


if __name__ == "__main__":
    main()

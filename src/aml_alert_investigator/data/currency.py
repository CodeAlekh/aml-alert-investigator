import pandas as pd

USD_PER_UNIT = {
    "US Dollar": 1.0,
    "Australian Dollar": 0.70781,
    "Bitcoin": 11882.0,
    "Brazil Real": 0.1771,
    "Canadian Dollar": 0.75798,
    "Euro": 1.1718,
    "Mexican Peso": 0.047297,
    "Ruble": 0.012853,
    "Rupee": 0.013616,
    "Saudi Riyal": 0.26659,
    "Shekel": 0.29612,
    "Swiss Franc": 1.0929,
    "UK Pound": 1.2917,
    "Yen": 0.0094877,
    "Yuan": 0.14931,
}


def to_usd(amounts: pd.Series, currencies: pd.Series) -> pd.Series:
    unknown = set(currencies.unique()) - set(USD_PER_UNIT)
    if unknown:
        raise ValueError(f"No exchange rate for: {sorted(unknown)}")
    rates = currencies.map(USD_PER_UNIT).astype(float)
    return amounts * rates

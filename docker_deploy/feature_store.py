

import pandas as pd
import numpy as np


class FeatureStore:
    def __init__(self, historical_path: str):

        df = pd.read_parquet(historical_path)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['store', 'dept', 'date'])


        self.history = {
            key: group.reset_index(drop=True)
            for key, group in df.groupby(['store', 'dept'])
        }

    def get_recent_sales(self, store: int, dept: int, as_of_date: pd.Timestamp, n_weeks: int = 52) -> pd.Series:

        key = (store, dept)
        if key not in self.history:
            return pd.Series(dtype=float)

        group = self.history[key]
        past = group[group['date'] < as_of_date].tail(n_weeks)
        return past.set_index('date')['weekly_sales']

    def compute_lag_rolling_features(self, store: int, dept: int, as_of_date: pd.Timestamp) -> dict:

        recent = self.get_recent_sales(store, dept, as_of_date, n_weeks=52)

        result = {
            'lag_4': np.nan,
            'lag_52': np.nan,
            'rolling_mean_4': np.nan,
            'rolling_mean_52': np.nan,
            'expanding_sold_mean_1': np.nan,
        }

        if len(recent) == 0:
            return result

        values = recent.values

        if len(values) >= 4:
            result['lag_4'] = values[-4]
            result['rolling_mean_4'] = values[-4:].mean()
        if len(values) >= 52:
            result['lag_52'] = values[-52]
            result['rolling_mean_52'] = values[-52:].mean()

        result['expanding_sold_mean_1'] = values.mean()

        return result

    def get_recent_context(self, store: int, as_of_date: pd.Timestamp) -> dict:

        candidates = [g for (s, d), g in self.history.items() if s == store]
        if not candidates:
            return {'prev_cpi': np.nan, 'prev_fuel_price': np.nan, 'temp_52w_ago': np.nan}

        group = pd.concat(candidates).sort_values('date')
        past = group[group['date'] < as_of_date]

        prev_cpi = past['cpi'].iloc[-1] if len(past) >= 1 else np.nan
        prev_fuel_price = past['fuel_price'].iloc[-1] if len(past) >= 1 else np.nan

        temp_52 = group[group['date'] < as_of_date].tail(52)
        temp_52w_ago = temp_52['temperature'].iloc[0] if len(temp_52) >= 52 else np.nan

        return {
            'prev_cpi': prev_cpi,
            'prev_fuel_price': prev_fuel_price,
            'temp_52w_ago': temp_52w_ago,
        }

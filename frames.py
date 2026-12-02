"""concat_rows: pd.concat for stacking DataFrames that keeps exactly the dtypes pandas 2.x gives today, without its FutureWarning.

When a frame is empty or has an all-NA column, pandas 2.x leaves it out of the result-dtype choice in some cases and not in
others (an empty object Shares column next to an int one gives object; next to a float Px column it stays float64), warns that a
future version will always include it, and does today's thing. Order, log and results tables must keep their dtypes and values,
so this runs the same pd.concat and silences only that one warning. tests/test_frames.py pins today's dtypes for the cases the bot
hits (empty sell results + buy results, an order log with an all-NA Equity column, the contribution table's summary rows) and
for the general matrix - when a pandas upgrade changes the rule, that test fails and says which table changed."""
import warnings

import pandas as pd

_MSG = r"The behavior of DataFrame concatenation with empty or all-NA entries"


def concat_rows(frames, ignore_index=True, **kw):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_MSG, category=FutureWarning)
        return pd.concat(list(frames), ignore_index=ignore_index, **kw)

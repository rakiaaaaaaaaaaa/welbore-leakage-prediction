"""Grouped subsampling shared by preprocessing and modeling stages.

Carried over from `../src/modeling_classical.make_model_subsample`: whole
licenses are kept or dropped together (never split across the cap boundary)
so a well's rows never leak between the modeling subsample and whatever is
excluded from it.
"""

import pandas as pd

from . import config


def make_model_subsample(df: pd.DataFrame, cap: int = config.MAX_MODEL_ROWS,
                          random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    counts = df.groupby(config.GROUP_COL).size()
    shuffled_licenses = counts.sample(frac=1.0, random_state=random_state)
    cum = shuffled_licenses.cumsum()
    selected = cum[cum <= cap].index
    if len(selected) == 0:
        selected = shuffled_licenses.index[:1]
    return df[df[config.GROUP_COL].isin(selected)].copy()
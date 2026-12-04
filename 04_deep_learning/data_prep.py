"""Data loading and array preparation for the deep multi-task model.

Loads the two artifacts step 2 produced:
  - `model_ready_full.csv`      tabular features + UWI/License/targets
  - `op_hist_sequences.pkl`     op_hist_tokens / op_hist_ages_days, same row
                                 order/index as model_ready_full.csv (list-
                                 valued columns can't round-trip through CSV,
                                 and aren't a candidate tabular feature, so
                                 they're persisted separately -- see step 2's
                                 run_preprocessing.py)
then builds the fixed-size numpy/torch arrays WellLeakageMTL consumes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402

PREPROCESSING_OUTPUTS = Path(__file__).resolve().parent.parent / "02_preprocessing" / "outputs"

PAD_IDX = 0
UNK_IDX = 1


def load_model_ready(nrows: int | None = None) -> pd.DataFrame:
    tabular = pd.read_csv(PREPROCESSING_OUTPUTS / "model_ready_full.csv", nrows=nrows)
    sequences = pd.read_pickle(PREPROCESSING_OUTPUTS / "op_hist_sequences.pkl")
    sequences = sequences.reset_index(drop=True)
    if nrows is not None:
        sequences = sequences.iloc[:nrows]
    tabular = tabular.reset_index(drop=True)
    assert len(tabular) == len(sequences), (
        f"model_ready_full.csv ({len(tabular)} rows) and op_hist_sequences.pkl "
        f"({len(sequences)} rows) are out of sync -- re-run 02_preprocessing/run_preprocessing.py"
    )
    return pd.concat([tabular, sequences], axis=1)


def load_final_features() -> list:
    return pd.read_csv(PREPROCESSING_OUTPUTS / "tables" / "final_features.csv")["feature"].tolist()


# ---------------------------------------------------------------------------
# Vocabulary + sequence encoding
# ---------------------------------------------------------------------------
def build_vocab(token_lists) -> dict:
    vocab = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
    for tokens in token_lists:
        for t in tokens:
            if t not in vocab:
                vocab[t] = len(vocab)
    return vocab


def encode_sequence(tokens, ages, vocab, max_len=config.MAX_SEQ_LEN):
    """Keep the most recent `max_len` operations; left-pad shorter ones."""
    tokens = tokens[-max_len:]
    ages = ages[-max_len:] if len(ages) >= len(tokens) else ages
    ids = [vocab.get(t, UNK_IDX) for t in tokens]
    ages = [float(a) for a in ages[-len(ids):]] if len(ages) else []
    length = len(ids)
    pad_n = max_len - length
    ids = [PAD_IDX] * pad_n + ids
    ages_padded = [0.0] * pad_n + ages if len(ages) == length else [0.0] * max_len
    return ids, ages_padded, max(length, 1)


class WellDataset(Dataset):
    def __init__(self, tabular_X, age_days, seq_ids, seq_ages, seq_lengths,
                 y1, y2_time, y2_event, y3_flow, y3_mask):
        self.tabular_X = torch.as_tensor(tabular_X, dtype=torch.float32)
        self.age_days = torch.as_tensor(age_days, dtype=torch.float32)
        self.seq_ids = torch.as_tensor(seq_ids, dtype=torch.long)
        self.seq_ages = torch.as_tensor(seq_ages, dtype=torch.float32)
        self.seq_lengths = torch.as_tensor(seq_lengths, dtype=torch.long)
        self.y1 = torch.as_tensor(y1, dtype=torch.float32)
        self.y2_time = torch.as_tensor(y2_time, dtype=torch.float32)
        self.y2_event = torch.as_tensor(y2_event, dtype=torch.float32)
        self.y3_flow = torch.as_tensor(y3_flow, dtype=torch.float32)
        self.y3_mask = torch.as_tensor(y3_mask, dtype=torch.float32)

    def __len__(self):
        return len(self.y1)

    def __getitem__(self, idx):
        return (
            self.tabular_X[idx], self.age_days[idx], self.seq_ids[idx], self.seq_ages[idx],
            self.seq_lengths[idx], self.y1[idx], self.y2_time[idx], self.y2_event[idx],
            self.y3_flow[idx], self.y3_mask[idx],
        )


# ---------------------------------------------------------------------------
# Survival binning (Q2)
# ---------------------------------------------------------------------------
def make_bin_edges(age_days_array, n_bins=20):
    max_age = float(np.quantile(age_days_array, 0.99))
    max_age = max(max_age, 1.0)
    return np.linspace(0.0, max_age, n_bins + 1)


def bin_index(age, edges):
    idx = np.searchsorted(edges, age, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


# ---------------------------------------------------------------------------
# Array assembly
# ---------------------------------------------------------------------------
def prepare_deep_arrays(df: pd.DataFrame, tabular_features: list, vocab: dict,
                         tab_scaler=None, age_scaler=None, col_median=None):
    """Build the fixed-size numpy arrays consumed by WellDataset.

    `tabular_features` should already exclude age_days (patched into the
    Q1/Q3 heads separately -- see model_architecture.py's docstring).

    `col_median` mirrors `tab_scaler`/`age_scaler`: fit on the train split
    only (call with col_median=None) and passed back in on the val-split
    call. Previously this was recomputed independently on whichever `df`
    was passed, so validation rows got imputed with the *validation* split's
    own median instead of the training median -- a real (if minor) leak of
    validation-set distribution into training-time evaluation, inconsistent
    with tab_scaler/age_scaler right next to it, which were already handled
    correctly."""
    tab_raw = df[tabular_features].astype(float).values

    if col_median is None:
        col_median = np.nanmedian(tab_raw, axis=0)
        col_median = np.where(np.isnan(col_median), 0.0, col_median)
    inds = np.where(np.isnan(tab_raw))
    tab_raw[inds] = np.take(col_median, inds[1])

    if tab_scaler is None:
        tab_scaler = StandardScaler().fit(tab_raw)
    tab_X = tab_scaler.transform(tab_raw)

    age_raw = df["age_days"].astype(float).values.reshape(-1, 1)
    if age_scaler is None:
        age_scaler = StandardScaler().fit(age_raw)
    age_scaled = age_scaler.transform(age_raw).ravel()

    seq_ids, seq_ages, seq_lengths = [], [], []
    for tokens, ages in zip(df["op_hist_tokens"], df["op_hist_ages_days"]):
        ids, ages_p, length = encode_sequence(tokens, ages, vocab)
        seq_ids.append(ids)
        seq_ages.append(ages_p)
        seq_lengths.append(length)

    y1 = df[config.TARGET_Q1].astype(float).values
    y2_time = df["age_days"].astype(float).values
    y2_event = df[config.TARGET_Q1].astype(float).values
    flow_col = df[config.TARGET_Q3].astype(float)
    flow_known = flow_col.notna().values
    flow = flow_col.fillna(0.0).values
    y3_flow = np.clip(flow, 0, None)  # raw scale -- Tweedie loss has its own log link
    # Q3 loss only applies to leaking wells with a *measured* flow value.
    y3_mask = (df[config.TARGET_Q1].astype(float).values.astype(bool) & flow_known).astype(float)

    arrays = dict(
        tabular_X=tab_X, age_days=age_scaled, age_days_raw=age_raw.ravel(),
        seq_ids=np.array(seq_ids), seq_ages=np.array(seq_ages, dtype=np.float32),
        seq_lengths=np.array(seq_lengths), y1=y1, y2_time=y2_time, y2_event=y2_event,
        y3_flow=y3_flow, y3_mask=y3_mask,
    )
    return arrays, tab_scaler, age_scaler, col_median

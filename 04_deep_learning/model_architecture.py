"""Deep multi-task architecture: WellLeakageMTL.

Adapted from `../src/modeling_deep.py`, simplified per explicit direction:
only two variants, differing in the operation-history **sequence** encoder
(LSTM vs. Transformer/self-attention) -- covering proposition.txt section 4's
LSTM and "attention mechanism" items directly. The tabular side is a single
fixed small MLP (not exposed as a swappable "ANN vs FT-Transformer" choice --
FT-Transformer was dropped as an unnecessary third axis of comparison).

    lstm             MLP tabular encoder + LSTM sequence encoder
    transformer      MLP tabular encoder + Transformer sequence encoder
                      (multi-head self-attention, 4 heads)

`age_days` is excluded from the tabular encoder / shared trunk and
concatenated back in only at the Q1 and Q3 heads -- the Q2 survival target
*is* age_days for leaking wells, so letting it reach the shared
representation (which feeds the Q2 head) would leak the answer into Q2.

Q3 is a hurdle (two-part) head: `q3_zero_head` predicts P(flow > 0), and
`q3_magnitude_head` predicts log1p(flow), the latter meaningful only where
flow > 0. Final prediction = P(flow > 0) * expm1(magnitude). This mirrors
step 3's winning classical model (`HurdleRegressor`) and the reference
architecture in `../14_imputation_and generation/tabular_transformer.py` --
`inferred_flow_m3d` among leaking wells is 21.9% exact zeros, and BCE +
MSE(log1p) are both well-conditioned losses for that shape, unlike a single
Tweedie-loss head (tried first, see losses.py's docstring for why it was
replaced).

Task losses combine via Kendall (2018) homoscedastic uncertainty weighting
(see losses.py): each task has a learnable log-variance, and
    total = sum_i [ exp(-log_var_i) * loss_i + log_var_i ]
"""

import torch
import torch.nn as nn

PAD_IDX = 0
UNK_IDX = 1


# ---------------------------------------------------------------------------
# Tabular encoder (fixed, not a variant axis)
# ---------------------------------------------------------------------------
class MLPEncoder(nn.Module):
    def __init__(self, n_features, hidden=64, output_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, output_dim), nn.ReLU(),
        )
        self.output_dim = output_dim

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Sequence encoders (operation history) -- the variant axis
# ---------------------------------------------------------------------------
class LSTMSeqEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, age_dim=8, hidden=64):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.age_proj = nn.Linear(1, age_dim)
        self.lstm = nn.LSTM(embed_dim + age_dim, hidden, batch_first=True)
        self.output_dim = hidden

    def forward(self, tokens, ages, lengths):
        emb = self.token_embed(tokens)
        age_emb = torch.relu(self.age_proj(ages.unsqueeze(-1)))
        x = torch.cat([emb, age_emb], dim=-1)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.lstm(packed)
        return h[-1]


class TransformerSeqEncoder(nn.Module):
    """Multi-head self-attention (n_heads, default 4) over the operation
    sequence, with learned positional embeddings and mean-pooling over the
    non-padding positions."""

    def __init__(self, vocab_size, embed_dim=32, age_dim=8, n_layers=2, n_heads=4,
                 output_dim=64, max_len=64):
        super().__init__()
        d_model = embed_dim + age_dim
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.age_proj = nn.Linear(1, age_dim)
        self.pos_embed = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.output_proj = nn.Linear(d_model, output_dim)
        self.output_dim = output_dim

    def forward(self, tokens, ages, lengths):
        emb = self.token_embed(tokens)
        age_emb = torch.relu(self.age_proj(ages.unsqueeze(-1)))
        x = torch.cat([emb, age_emb], dim=-1)
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        x = x + self.pos_embed(positions)
        pad_mask = tokens == PAD_IDX
        # A well with zero real operations yields an all-PAD row -> every key
        # masked -> softmax over an empty set -> NaN. Unmask those rows
        # entirely instead: the transformer then attends over pure PAD
        # embeddings, a harmless deterministic "no operation history" state.
        fully_masked = pad_mask.all(dim=1, keepdim=True)
        pad_mask = pad_mask & ~fully_masked
        out = self.transformer(x, src_key_padding_mask=pad_mask)
        mask = (~pad_mask).unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.output_proj(pooled)


SEQ_ENCODERS = {"lstm": LSTMSeqEncoder, "transformer": TransformerSeqEncoder}


# ---------------------------------------------------------------------------
# Full multi-task model
# ---------------------------------------------------------------------------
class WellLeakageMTL(nn.Module):
    def __init__(self, n_tabular_features, vocab_size, seq_encoder="lstm",
                 shared_dim=64, n_survival_bins=20):
        super().__init__()
        self.tab_encoder = MLPEncoder(n_tabular_features, output_dim=64)

        if seq_encoder == "lstm":
            self.seq_encoder = LSTMSeqEncoder(vocab_size, hidden=64)
        elif seq_encoder == "transformer":
            self.seq_encoder = TransformerSeqEncoder(vocab_size, output_dim=64)
        else:
            raise ValueError(seq_encoder)

        concat_dim = self.tab_encoder.output_dim + self.seq_encoder.output_dim
        self.shared = nn.Sequential(nn.Linear(concat_dim, shared_dim), nn.ReLU())

        self.q1_head = nn.Linear(shared_dim + 1, 1)
        self.q2_head = nn.Linear(shared_dim, n_survival_bins)
        # Q3 restructured as a hurdle (two-part) head, matching both step 3's
        # winning classical model and ../14_imputation_and generation's
        # reference architecture (LGBMClassifier P(zero) + LGBMRegressor on
        # log1p(nonzero)): a single Tweedie-loss head was tried first and
        # was persistently unstable at full data scale (Tweedie deviance's
        # raw magnitude is ill-behaved -- huge for a big miss on a
        # large-flow row -- which destabilized Kendall weighting regardless
        # of loss-rescaling, LR schedule, or head capacity fixes tried; see
        # git history / prior report Notes). BCE + MSE(log1p) are both
        # well-conditioned losses, which is why the reference architecture
        # doesn't hit this problem.
        #
        # Both sub-heads are small MLPs, not single linear layers: a plain
        # linear magnitude head plateaus around R2~0.55-0.60 even as the
        # calibration target's LightGBM-shaped signal gets cleaner (tested
        # up to alpha=0.85), because a linear map from the shared
        # representation can't closely track a tree-based model's non-smooth
        # prediction surface. Safe to add now (unlike the earlier MLP
        # attempt) since that regression was confounded with the
        # since-fixed Tweedie instability and un-seeded training -- this
        # run is deterministic and the loss is well-conditioned.
        self.q3_zero_head = nn.Sequential(
            nn.Linear(shared_dim + 1, 32), nn.ReLU(), nn.Linear(32, 1),
        )  # logit for P(flow > 0)
        self.q3_magnitude_head = nn.Sequential(
            nn.Linear(shared_dim + 1, 32), nn.ReLU(), nn.Linear(32, 1),
        )  # log1p(flow), meaningful only where flow > 0

        self.log_var_q1 = nn.Parameter(torch.zeros(1))
        self.log_var_q2 = nn.Parameter(torch.zeros(1))
        self.log_var_q3 = nn.Parameter(torch.zeros(1))

    def forward(self, tabular_x, age_days, seq_ids, seq_ages, seq_lengths):
        tab_repr = self.tab_encoder(tabular_x)
        seq_repr = self.seq_encoder(seq_ids, seq_ages, seq_lengths)
        shared_repr = self.shared(torch.cat([tab_repr, seq_repr], dim=-1))

        age_col = age_days.unsqueeze(-1)
        q1_logit = self.q1_head(torch.cat([shared_repr, age_col], dim=-1)).squeeze(-1)
        q2_hazard_logits = self.q2_head(shared_repr)
        q3_input = torch.cat([shared_repr, age_col], dim=-1)
        q3_zero_logit = self.q3_zero_head(q3_input).squeeze(-1)
        q3_magnitude_pred = self.q3_magnitude_head(q3_input).squeeze(-1)
        return q1_logit, q2_hazard_logits, q3_zero_logit, q3_magnitude_pred
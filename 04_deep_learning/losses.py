"""Per-task losses and Kendall (2018) homoscedastic uncertainty weighting.

Q1 uses focal loss (handles the 7.2%-positive imbalance without a separate
resampling step). Q2 uses a discrete-time survival negative log-likelihood,
so non-leaking wells (right-censored -- "hasn't leaked *yet*", not "never
will") contribute information instead of being dropped, unlike the classical
Q2 regression which trains on leaking wells only. Q3 uses a hurdle
(two-part) loss: BCE for P(flow > 0) + masked MSE on log1p(flow) for the
nonzero subset -- `inferred_flow_m3d` among leaking wells is 21.9% exact
zeros, matching step 3's winning classical model and the reference
architecture in `../14_imputation_and generation/tabular_transformer.py`.

A single Tweedie-loss head was tried first (deviance loss, log link, on the
raw target). It's the textbook-correct loss for zero-inflated severity data
and worked well for step 3's *classical* GBM models, but was persistently
unstable in this multi-task deep setting: Tweedie deviance is large and
ill-behaved for a big miss on a large-flow row (unlike BCE or MSE, which are
bounded/well-conditioned), and no combination of loss-rescaling, gradient
clipping, log_var clamping, LR scheduling, or added head capacity fully
fixed the resulting NaN divergence at full data scale. The hurdle
reformulation sidesteps the problem at its source rather than continuing to
patch around it.
"""

import torch


def focal_loss(logits, targets, gamma=2.0, alpha=0.25, eps=1e-7):
    p = torch.sigmoid(logits).clamp(eps, 1 - eps)
    ce = -(targets * torch.log(p) + (1 - targets) * torch.log(1 - p))
    p_t = targets * p + (1 - targets) * (1 - p)
    alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
    loss = alpha_t * (1 - p_t) ** gamma * ce
    return loss.mean()


def discrete_survival_loss(hazard_logits, bin_idx, event, eps=1e-7):
    """Discrete-time survival NLL. hazard_logits: (batch, K).

    For each well, every bin before the observed bin contributes a
    "survived this interval" log-probability; the observed bin contributes
    either a "leaked here" (event=1) or "survived to the end of follow-up,
    still censored" (event=0) log-probability."""
    h = torch.sigmoid(hazard_logits).clamp(eps, 1 - eps)
    K = h.size(1)
    batch = h.size(0)
    j_idx = torch.arange(K, device=h.device).unsqueeze(0).expand(batch, K)
    bin_idx_exp = bin_idx.unsqueeze(-1)
    event_exp = event.unsqueeze(-1)

    survive_mask = (j_idx < bin_idx_exp) | ((event_exp == 0) & (j_idx == bin_idx_exp))
    event_mask = (event_exp == 1) & (j_idx == bin_idx_exp)

    log_survive = torch.log(1 - h)
    log_event = torch.log(h)

    nll = -(survive_mask.float() * log_survive + event_mask.float() * log_event).sum(dim=1)
    return nll.mean()


MAGNITUDE_CLAMP = 11.0  # log1p-scale clamp on the magnitude head's raw
                         # output before expm1. log1p(24,000) ~= 10.09 (the
                         # observed max flow), so this comfortably fits every
                         # genuine value while still bounding a wildly wrong
                         # prediction to a large-but-finite value (same
                         # rationale as step 3's classical back-transform
                         # clip -- Q3's target has low variance, std ~624,
                         # so an unbounded miss can dominate the whole R2).


def hurdle_q3_loss(zero_logit, magnitude_pred, target, mask, eps=1e-7):
    """Hurdle loss: BCE for P(flow > 0) over every masked row, + masked MSE
    on log1p(flow) for the subset that's both masked AND actually nonzero.
    `mask` selects leaking wells with a measured flow value (may include
    exact zeros, which contribute to the BCE term but not the magnitude
    term). Both sub-losses are naturally well-conditioned/bounded (unlike
    Tweedie deviance), so no additional loss-magnitude rescaling is needed
    to keep this comparable to Q1/Q2's losses under Kendall weighting.
    """
    is_nonzero = (target > 0).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(zero_logit, is_nonzero, reduction="none")
    bce = (bce * mask).sum() / mask.sum().clamp(min=eps)

    nonzero_mask = mask * is_nonzero
    magnitude_target = torch.log1p(target.clamp(min=0))
    mag_loss = torch.nn.functional.mse_loss(magnitude_pred, magnitude_target, reduction="none")
    mag_loss = (mag_loss * nonzero_mask).sum() / nonzero_mask.sum().clamp(min=eps)

    return bce + mag_loss


def hurdle_q3_predict(zero_logit, magnitude_pred):
    """P(flow > 0) * expm1(magnitude), clamped -- see MAGNITUDE_CLAMP."""
    p_nonzero = torch.sigmoid(zero_logit)
    magnitude = torch.exp(magnitude_pred.clamp(max=MAGNITUDE_CLAMP)) - 1.0
    return p_nonzero * magnitude.clamp(min=0)


def expected_time_from_hazard(hazard_logits, bin_edges):
    """E[T] from a discrete-time hazard sequence, using bin midpoints and
    assigning residual survival probability past the last bin to that bin's
    midpoint."""
    h = torch.sigmoid(hazard_logits)
    K = h.size(1)
    surv = torch.cumprod(1 - h, dim=1)
    surv_prev = torch.cat([torch.ones(h.size(0), 1, device=h.device), surv[:, :-1]], dim=1)
    pmf = h * surv_prev
    mids = torch.as_tensor(
        [(bin_edges[k] + bin_edges[k + 1]) / 2 for k in range(K)], device=h.device, dtype=torch.float32
    )
    expected = (pmf * mids.unsqueeze(0)).sum(dim=1) + surv[:, -1] * mids[-1]
    return expected


def combine_losses(l1, l2, l3, log_var_q1, log_var_q2, log_var_q3):
    """Kendall (2018) homoscedastic uncertainty weighting:
    total = sum_i [ exp(-log_var_i) * loss_i + log_var_i ]."""
    return (
        torch.exp(-log_var_q1) * l1 + log_var_q1
        + torch.exp(-log_var_q2) * l2 + log_var_q2
        + torch.exp(-log_var_q3) * l3 + log_var_q3
    ).squeeze()

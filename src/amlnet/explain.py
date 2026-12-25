"""Explainability for the alert queue: probability calibration checks, per-alert
reason codes and grounded case narratives.

Pattern follows the "detect -> attribute -> narrate" pipelines now used for mule
detection in production AML teams: a calibrated score, feature attributions an
investigator can read, and a narrative layer that may use an LLM but is never
allowed to state a fact that is not in the case data.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

FEATURE_TEXT = {
    "account_age_days": ("account age", "{:.0f} days"),
    "out_amt": ("total outflow", "${:,.0f}"),
    "in_amt": ("total inflow", "${:,.0f}"),
    "in_degree": ("distinct senders", "{:.0f}"),
    "out_degree": ("distinct recipients", "{:.0f}"),
    "fan_in_ratio": ("fan-in ratio", "{:.2f}"),
    "pass_through_ratio": ("pass-through ratio", "{:.2f}"),
    "median_dwell_h": ("median dwell before forwarding", "{:.1f}h"),
    "near_threshold_n": ("transfers just under $10k", "{:.0f}"),
    "cash_out_amt": ("cash withdrawn", "${:,.0f}"),
    "pagerank": ("network centrality (PageRank x1e4)", "{:.2f}"),
    "dest_concentration": ("share of outflow to top recipient", "{:.0%}"),
    "nbr_dst_in_degree": ("recipients' distinct senders (value-weighted)", "{:.0f}"),
    "nbr_dst_cash_out_share": ("recipients' cash-out share (value-weighted)", "{:.0%}"),
    "nbr_src_new_acct_share": ("inflow from accounts < 180 days old", "{:.0%}"),
    "nbr_src_fast_dwell_share": ("inflow from fast-forwarding accounts", "{:.0%}"),
}


# --------------------------------------------------------------------------- calibration
def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Standard ECE with equal-width bins, weighted by bin population."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def platt_fit(oof_proba: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit Platt scaling p' = sigmoid(a * logit(p) + b) on out-of-fold predictions.

    Implemented directly (L-BFGS on the 2-parameter log-loss) so the mapping
    is monotonic in the raw score: alert *ranking* is unchanged, only the
    probability attached to each alert becomes trustworthy.

    Uses Platt's (1999) smoothed targets, (N+ + 1)/(N+ + 2) and 1/(N- + 2), instead
    of hard 0/1 labels. With rare, near-separable positives (a few dozen STRs) the
    unsmoothed MLE diverges to a step function that outputs 0.0/1.0.
    """
    z = _logit(oof_proba)
    y = np.asarray(y, float)
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    y = np.where(y > 0.5, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    res = minimize(lambda w: np.sum(np.logaddexp(0, w[0] * z + w[1]) - y * (w[0] * z + w[1])),
                   x0=[1.0, 0.0], method="L-BFGS-B")
    a, b = res.x
    return float(a), float(b)


def platt_apply(proba: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    a, b = ab
    return _sigmoid(a * _logit(proba) + b)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# --------------------------------------------------------------------------- reason codes
def reason_codes(model, X: pd.DataFrame, alerts: pd.Index, features: list[str], top_n: int = 3) -> pd.DataFrame:
    """Occlusion attribution: for each alert, how many probability points the model
    score drops when one feature is reset to the population median.

    A dependency-free stand-in for TreeSHAP that is exact about what it measures
    and cheap enough to run on every alert (n_features predict calls per batch).
    """
    base = model.predict_proba(X.loc[alerts, features])[:, 1]
    med = X[features].median()
    drops = {}
    for col in features:
        Xo = X.loc[alerts, features].copy()
        Xo[col] = med[col]
        drops[col] = base - model.predict_proba(Xo)[:, 1]
    d = pd.DataFrame(drops, index=alerts)
    rows = []
    for acct, r in d.iterrows():
        top = r[r > 0.005].sort_values(ascending=False).head(top_n)
        codes = [_describe(col, X.loc[acct, col], med[col], pts) for col, pts in top.items()]
        rows.append({"account_id": acct, "reason_codes": " | ".join(codes) or "no single dominant driver",
                     "top_driver": top.index[0] if len(top) else ""})
    return pd.DataFrame(rows).set_index("account_id")


def _describe(col: str, value: float, median: float, pts: float) -> str:
    name, fmt = FEATURE_TEXT.get(col, (col, "{:.2f}"))
    return f"{name} {fmt.format(value)} vs typical {fmt.format(median)} (+{pts * 100:.0f} pts)"


# --------------------------------------------------------------------------- narratives
_ACCOUNT = re.compile(r"\bA\d{5}\b")
_MONEY = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)")


def template_narrative(facts: dict) -> str:
    fired = ", ".join(facts["rules_fired"]) or "model-only"
    return (
        f"{len(facts['members'])} linked accounts moved ${facts['internal_flow_cad']:,.0f} internally; funds were "
        f"forwarded to {facts['suspected_collector']} after a median {facts['median_dwell_hours']:.1f}h dwell. "
        f"Typologies: {fired}."
    )


def grounding_violations(text: str, facts: dict) -> list[str]:
    """Return every account id or dollar amount in `text` that the case facts do not support.

    Dollar amounts may be rounded (to the dollar, or to the nearest $1k) but must
    match a figure in the facts within 1%.
    """
    allowed_accounts = set(facts["members"]) | {facts["suspected_collector"]}
    amounts = [float(v) for v in _numeric_values(facts)]
    bad = [a for a in _ACCOUNT.findall(text) if a not in allowed_accounts]
    for m in _MONEY.findall(text):
        v = float(m.replace(",", ""))
        if not any(abs(v - a) <= max(0.01 * abs(a), 1.0) for a in amounts):
            bad.append(f"${m}")
    return bad


def _numeric_values(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numeric_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numeric_values(v)
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
        yield obj


def build_prompt(facts: dict) -> str:
    return (
        "You are drafting the narrative section of a suspicious transaction report for an AML investigator. "
        "Use ONLY the facts below; do not add account ids, amounts or claims that are not present. "
        "Write 3-4 plain sentences.\n\nFACTS:\n" + "\n".join(f"- {k}: {v}" for k, v in facts.items())
    )


def narrate(facts: dict, llm: Callable[[str], str] | None = None) -> tuple[str, str]:
    """Return (narrative, source). `llm` is any prompt->text callable (a local model,
    an API client, ...). Its draft is used only if it passes the grounding check;
    otherwise, or when no LLM is configured, the deterministic template is used."""
    if llm is None:
        return template_narrative(facts), "template"
    try:
        draft = llm(build_prompt(facts)).strip()
    except Exception:  # network / quota / model errors must never block a case file
        return template_narrative(facts), "template_fallback:llm_error"
    bad = grounding_violations(draft, facts)
    if not draft or bad:
        return template_narrative(facts), "template_fallback:ungrounded " + ",".join(bad[:5])
    return draft, "llm"

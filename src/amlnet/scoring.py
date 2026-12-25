"""Hybrid alert scoring: typology rules + unsupervised anomaly score + supervised model
trained on historically confirmed cases, then ring expansion over the graph."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .explain import expected_calibration_error, platt_apply, platt_fit

FEATURES = ["account_age_days", "out_amt", "in_amt", "in_degree", "out_degree", "fan_in_ratio",
            "pass_through_ratio", "median_dwell_h", "near_threshold_n", "cash_out_amt", "pagerank",
            "dest_concentration"]

RULES = {
    "R1_rapid_pass_through": lambda f: (f["pass_through_ratio"] > 0.8) & (f["median_dwell_h"] < 24) & (f["in_n"] >= 5),
    "R2_structuring": lambda f: f["near_threshold_n"] >= 3,
    "R3_new_account_fan_in": lambda f: (f["account_age_days"] < 180) & (f["in_degree"] >= 6),
    "R4_concentrated_outflow": lambda f: (f["dest_concentration"] > 0.8) & (f["out_amt"] > 20_000),
}


def apply_rules(f: pd.DataFrame) -> pd.DataFrame:
    hits = pd.DataFrame({name: rule(f).astype(int) for name, rule in RULES.items()}, index=f.index)
    hits["rule_hits"] = hits.sum(axis=1)
    return hits


def score(f: pd.DataFrame, labels: pd.Series, truth: pd.Series | None = None, seed: int = 0,
          return_model: bool = False, features: list[str] | None = None,
          oof_train_scores: bool = True):
    """Return per-account scores and holdout metrics (and the fitted model if asked).

    `labels` are the noisy historical outcomes (past STR filings) used for training;
    `truth` (known only in simulation) is used for evaluation on the holdout.

    `features` defaults to the per-account FEATURES; pass FEATURES + RELATIONAL_FEATURES
    (after joining `relational_features`) to add one-hop neighbourhood aggregates.

    With `oof_train_scores` (default) accounts in the training split are scored by
    the 5-fold out-of-fold models rather than the model fitted on them, so the
    whole population is scored as unseen data would be. Holdout metrics are
    unaffected; ring expansion, which uses every account, is.

    `str_probability` is the model score after Platt scaling fitted on 5-fold
    out-of-fold training predictions. It is monotonic in `model_proba`, so the
    alert ranking is unchanged; it exists so a "0.6" on an alert means roughly
    6 in 10 such alerts historically led to an STR. It is calibrated to STR
    outcomes, not to true mule status: if past STRs missed mules, it understates.
    """
    truth = labels if truth is None else truth
    features = FEATURES if features is None else list(features)
    X = f[features].astype(float)
    iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=seed).fit(X)
    anomaly = -iso.score_samples(X)

    tr_idx, te_idx = train_test_split(X.index, test_size=0.4, stratify=labels, random_state=seed)
    params = dict(max_iter=200, learning_rate=0.08, random_state=seed)
    clf = HistGradientBoostingClassifier(**params)
    clf.fit(X.loc[tr_idx], labels.loc[tr_idx])
    proba = pd.Series(clf.predict_proba(X)[:, 1], index=X.index)
    oof = cross_val_predict(HistGradientBoostingClassifier(**params), X.loc[tr_idx], labels.loc[tr_idx],
                            cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    platt = platt_fit(oof, labels.loc[tr_idx].to_numpy())

    if oof_train_scores:
        # A model scoring the accounts it was trained on memorises the label noise:
        # mules with no past STR are fitted towards 0 and fall out of ring expansion.
        # Training accounts therefore get their out-of-fold score instead.
        proba.loc[tr_idx] = oof

    rules = apply_rules(f)
    out = rules.copy()
    out["anomaly"] = (anomaly - anomaly.min()) / (anomaly.max() - anomaly.min())
    out["model_proba"] = proba
    out["str_probability"] = platt_apply(proba.to_numpy(), platt)
    out["risk_score"] = 0.6 * out["model_proba"] + 0.25 * out["anomaly"] + 0.15 * (out["rule_hits"] / len(RULES))
    out["is_holdout"] = out.index.isin(te_idx)

    hold = out[out["is_holdout"]].join(truth.rename("label"))
    metrics = {k: precision_at_k(hold, k) for k in (10, 25, 50)}
    metrics["recall@50"] = recall_at_k(hold, 50)
    metrics["average_precision"] = float(average_precision_score(hold["label"], hold["risk_score"]))
    metrics["rules_only_precision"] = float(hold.loc[hold["rule_hits"] >= 2, "label"].mean()) if (hold["rule_hits"] >= 2).any() else 0.0
    metrics["rules_only_alerts"] = int((hold["rule_hits"] >= 2).sum())
    metrics["rules_only_recall"] = float(hold.loc[hold["rule_hits"] >= 2, "label"].sum() / max(hold["label"].sum(), 1))
    metrics["holdout_mules"] = int(hold["label"].sum())
    hl = labels.loc[hold.index].to_numpy()
    metrics["ece_raw_vs_str"] = expected_calibration_error(hl, hold["model_proba"])
    metrics["ece_calibrated_vs_str"] = expected_calibration_error(hl, hold["str_probability"])
    metrics["ece_calibrated_vs_truth"] = expected_calibration_error(hold["label"], hold["str_probability"])
    metrics = {(f"precision@{k}" if isinstance(k, int) else k): round(v, 3) for k, v in metrics.items()}
    if return_model:
        return out, metrics, {"model": clf, "platt": platt, "features": features}
    return out, metrics


def precision_at_k(df: pd.DataFrame, k: int) -> float:
    return float(df.nlargest(k, "risk_score")["label"].mean())


def recall_at_k(df: pd.DataFrame, k: int) -> float:
    return float(df.nlargest(k, "risk_score")["label"].sum() / max(df["label"].sum(), 1))


def expand_rings(g: nx.DiGraph, scores: pd.DataFrame, seed_threshold: float = 0.6,
                 member_threshold: float = 0.35, min_edge_amount: float = 5_000,
                 hub_min_seeds: int | None = 2) -> list[set[str]]:
    """Group high-risk accounts into candidate rings: connected components of the
    subgraph of moderately risky accounts joined by material money flows, keeping
    only components that contain at least one strong seed.

    Rings are usually stars around a collector, and the collector's own score can be
    unremarkable (it receives from few accounts and pays out in cash). If it falls
    below `member_threshold` the star breaks into isolated mules and no case is
    opened. With `hub_min_seeds`, any account receiving material flows from at least
    that many seeds is added as a member (shared-counterparty expansion)."""
    seeds = set(scores.index[scores["risk_score"] >= seed_threshold])
    risky = set(scores.index[scores["risk_score"] >= member_threshold]) & set(g.nodes)
    if hub_min_seeds:
        for v in (set(scores.index) & set(g.nodes)) - risky:  # accounts only, never CASH_OUT
            n = sum(1 for u in g.predecessors(v) if u in seeds and g[u][v]["weight"] >= min_edge_amount)
            if n >= hub_min_seeds:
                risky.add(v)
    sub = nx.Graph()
    sub.add_nodes_from(risky)
    sub.add_edges_from((u, v) for u, v, d in g.subgraph(risky).edges(data=True) if d["weight"] >= min_edge_amount)
    return [c for c in nx.connected_components(sub) if c & seeds and len(c) >= 2]

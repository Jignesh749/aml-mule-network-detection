"""Account-level behavioural and network features."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

THRESHOLD = 10_000  # Canadian large cash transaction reporting threshold
NEAR_BAND = (9_000, THRESHOLD)


def build_graph(tx: pd.DataFrame) -> nx.DiGraph:
    agg = tx.groupby(["src", "dst"], as_index=False).agg(amount=("amount", "sum"), n=("amount", "size"))
    g = nx.DiGraph()
    for r in agg.itertuples(index=False):
        g.add_edge(r.src, r.dst, weight=r.amount, n=r.n)
    return g


def _pass_through_hours(tx: pd.DataFrame) -> pd.Series:
    """Median hours between an inbound transfer and the next outbound transfer."""
    inbound = tx[["dst", "timestamp"]].rename(columns={"dst": "acct", "timestamp": "t_in"}).sort_values("t_in")
    outbound = tx[["src", "timestamp"]].rename(columns={"src": "acct", "timestamp": "t_out"}).sort_values("t_out")
    m = pd.merge_asof(inbound, outbound, left_on="t_in", right_on="t_out", by="acct", direction="forward")
    m["gap_h"] = (m["t_out"] - m["t_in"]).dt.total_seconds() / 3600
    return m.groupby("acct")["gap_h"].median()


def account_features(accounts: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    g = build_graph(tx)
    f = accounts.set_index("account_id")[["account_age_days"]].copy()

    out = tx.groupby("src")["amount"].agg(out_amt="sum", out_n="size")
    inn = tx.groupby("dst")["amount"].agg(in_amt="sum", in_n="size")
    f = f.join(out).join(inn).fillna(0)
    f["in_degree"] = pd.Series(dict(g.in_degree())).reindex(f.index).fillna(0)
    f["out_degree"] = pd.Series(dict(g.out_degree())).reindex(f.index).fillna(0)
    f["fan_in_ratio"] = f["in_degree"] / (f["out_degree"] + 1)
    f["pass_through_ratio"] = (f["out_amt"] / f["in_amt"].replace(0, np.nan)).clip(0, 2).fillna(0)
    f["median_dwell_h"] = _pass_through_hours(tx).reindex(f.index).fillna(24 * 30)

    near = tx[(tx["amount"] >= NEAR_BAND[0]) & (tx["amount"] < NEAR_BAND[1])]
    f["near_threshold_n"] = near.groupby("src").size().reindex(f.index).fillna(0)
    f["cash_out_amt"] = tx[tx["dst"] == "CASH_OUT"].groupby("src")["amount"].sum().reindex(f.index).fillna(0)

    pr = nx.pagerank(g, weight="weight")
    f["pagerank"] = pd.Series(pr).reindex(f.index).fillna(0) * 1e4
    # Share of outgoing value sent to the single largest destination
    dest_conc = tx.groupby(["src", "dst"])["amount"].sum().groupby(level=0).apply(lambda s: s.max() / s.sum())
    f["dest_concentration"] = dest_conc.reindex(f.index).fillna(0)
    return f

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


RELATIONAL_FEATURES = ["nbr_dst_in_degree", "nbr_dst_cash_out_share", "nbr_src_new_acct_share",
                       "nbr_src_fast_dwell_share"]


def relational_features(f: pd.DataFrame, tx: pd.DataFrame, new_acct_days: int = 180,
                        fast_dwell_h: float = 24.0) -> pd.DataFrame:
    """One-hop, value-weighted aggregates of counterparties' own features.

    A mule looks ordinary on some per-account features but sits next to
    unusual accounts: it pays a collector that receives from many accounts and
    cashes out, and a collector is paid by new, fast-forwarding accounts. These
    are GraphSAGE-style mean aggregations computed as plain group-bys, so they
    port to SQL/Spark unchanged. They use no labels, so there is no leakage
    from STR outcomes of neighbours into the holdout.

    - nbr_dst_in_degree: outflow-weighted mean in-degree of the accounts paid
    - nbr_dst_cash_out_share: outflow-weighted mean of recipients' cash-out / outflow
    - nbr_src_new_acct_share: share of inflow value from accounts < `new_acct_days` old
    - nbr_src_fast_dwell_share: share of inflow value from accounts with median dwell < `fast_dwell_h`
    """
    edges = tx[tx["dst"] != "CASH_OUT"].groupby(["src", "dst"], as_index=False)["amount"].sum()
    node = pd.DataFrame({
        "in_degree": f["in_degree"],
        "cash_out_share": (f["cash_out_amt"] / f["out_amt"].replace(0, np.nan)).fillna(0).clip(0, 1),
        "is_new": (f["account_age_days"] < new_acct_days).astype(float),
        "is_fast": (f["median_dwell_h"] < fast_dwell_h).astype(float),
    })

    def wmean(key: str, other: str, cols: list[str]) -> pd.DataFrame:
        e = edges.join(node[cols], on=other).dropna(subset=cols)
        w = e["amount"]
        num = e[cols].mul(w, axis=0).groupby(e[key]).sum()
        return num.div(w.groupby(e[key]).sum(), axis=0)

    out = wmean("src", "dst", ["in_degree", "cash_out_share"]).add_prefix("nbr_dst_")
    inn = wmean("dst", "src", ["is_new", "is_fast"])
    inn.columns = ["nbr_src_new_acct_share", "nbr_src_fast_dwell_share"]
    r = pd.DataFrame(index=f.index).join(out).join(inn).fillna(0)
    return r[RELATIONAL_FEATURES]

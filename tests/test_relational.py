import networkx as nx
import pandas as pd

from amlnet.benchmark import CONFIGS, run, summarise
from amlnet.data import generate
from amlnet.features import RELATIONAL_FEATURES, account_features, relational_features
from amlnet.scoring import expand_rings


def test_relational_features_separate_mules_without_labels():
    accounts, tx = generate(n_accounts=800, n_rings=5)
    f = account_features(accounts, tx)
    r = relational_features(f, tx)
    assert list(r.columns) == RELATIONAL_FEATURES
    assert r.notna().all().all() and r.index.equals(f.index)
    mule = accounts.set_index("account_id")["is_mule"].reindex(f.index)
    # mules pay a collector that cashes out; ordinary customers almost never do
    assert r.loc[mule == 1, "nbr_dst_cash_out_share"].median() > 0.5
    assert r.loc[mule == 0, "nbr_dst_cash_out_share"].median() < 0.05


def test_hub_expansion_reconnects_a_star_with_low_scoring_collector():
    g = nx.DiGraph()
    for m in ["A00001", "A00002", "A00003"]:
        g.add_edge(m, "A00009", weight=40_000)
    g.add_edge("A00009", "CASH_OUT", weight=60_000)
    g.add_edge("A00001", "CASH_OUT", weight=9_000)
    g.add_edge("A00002", "CASH_OUT", weight=9_000)
    scores = pd.DataFrame({"risk_score": [0.9, 0.8, 0.7, 0.2]}, index=["A00001", "A00002", "A00003", "A00009"])
    assert expand_rings(g, scores, hub_min_seeds=None) == []
    rings = expand_rings(g, scores, hub_min_seeds=2)
    assert rings == [{"A00001", "A00002", "A00003", "A00009"}]  # the cash-out sink is never a member


def test_benchmark_runs_every_config():
    df = run(data_seeds=1, split_seeds=1, n_accounts=900, n_rings=5)
    s = summarise(df)
    assert list(s.index) == list(CONFIGS)
    assert (s["average_precision"] > 0.5).all()

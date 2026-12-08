import pandas as pd

from amlnet.data import generate
from amlnet.features import account_features, build_graph
from amlnet.scoring import apply_rules, expand_rings, score


def test_generator_injects_rings():
    accounts, tx = generate(n_accounts=600, n_rings=4)
    assert accounts["is_mule"].sum() >= 16
    assert (tx["dst"] == "CASH_OUT").any()
    assert tx["timestamp"].is_monotonic_increasing


def test_mules_have_fast_pass_through():
    accounts, tx = generate(n_accounts=600, n_rings=4)
    f = account_features(accounts, tx)
    lab = accounts.set_index("account_id")["is_mule"]
    mules = f[lab.reindex(f.index) == 1]
    normal = f[lab.reindex(f.index) == 0]
    assert mules["median_dwell_h"].median() < normal["median_dwell_h"].median()


def test_rules_return_binary_hits():
    f = pd.DataFrame({"pass_through_ratio": [0.9], "median_dwell_h": [3], "in_n": [8], "near_threshold_n": [4],
                      "account_age_days": [40], "in_degree": [9], "dest_concentration": [0.95], "out_amt": [50000]})
    hits = apply_rules(f)
    assert hits["rule_hits"].iloc[0] == 4


def test_scoring_beats_base_rate_and_finds_rings():
    accounts, tx = generate(n_accounts=1200, n_rings=6)
    f = account_features(accounts, tx)
    labels = accounts.set_index("account_id")["is_mule"].reindex(f.index)
    s, m = score(f, labels)
    assert m["precision@10"] > labels.mean() * 5
    assert len(expand_rings(build_graph(tx), s)) >= 1

"""Ablation benchmark: per-account vs relational features, in-sample vs out-of-fold
training scores, and plain vs shared-counterparty ring expansion.

Every configuration is run on several synthetic ledgers (data seeds) and train/holdout
splits (split seeds) so that differences are not one lucky split.

    python -m amlnet.benchmark --data-seeds 5 --split-seeds 3 --out reports
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import generate
from .features import RELATIONAL_FEATURES, account_features, build_graph, relational_features
from .scoring import FEATURES, expand_rings, score

CONFIGS = {
    "baseline (v0.1)": dict(features=FEATURES, oof=False, hub=None),
    "+ relational features": dict(features=FEATURES + RELATIONAL_FEATURES, oof=False, hub=None),
    "+ out-of-fold train scores": dict(features=FEATURES + RELATIONAL_FEATURES, oof=True, hub=None),
    "+ hub expansion (current)": dict(features=FEATURES + RELATIONAL_FEATURES, oof=True, hub=2),
}


def ring_metrics(accounts: pd.DataFrame, rings: list[set[str]]) -> dict:
    true_rings = accounts[accounts.ring_id >= 0].groupby("ring_id")["account_id"].apply(set)
    flagged = set().union(*rings) if rings else set()
    mule = accounts.set_index("account_id")["is_mule"]
    return {
        "rings_detected_share": sum(any(len(r & t) >= 2 for r in rings) for t in true_rings) / len(true_rings),
        "ring_member_precision": float(mule.reindex(list(flagged)).mean()) if flagged else 0.0,
        "ring_member_recall": len(flagged & set(mule.index[mule == 1])) / int(mule.sum()),
    }


def run(data_seeds: int = 5, split_seeds: int = 3, n_accounts: int = 3000, n_rings: int = 12) -> pd.DataFrame:
    rows = []
    for ds in range(data_seeds):
        accounts, tx = generate(n_accounts, n_rings, seed=ds)
        f = account_features(accounts, tx)
        f = f.join(relational_features(f, tx))
        acc = accounts.set_index("account_id").reindex(f.index)
        g = build_graph(tx)
        for name, c in CONFIGS.items():
            for ss in range(split_seeds):
                s, m = score(f, acc["str_filed"], truth=acc["is_mule"], seed=ss, features=c["features"],
                             oof_train_scores=c["oof"])
                rm = ring_metrics(accounts, expand_rings(g, s, hub_min_seeds=c["hub"]))
                rows.append({"config": name, "data_seed": ds, "split_seed": ss,
                             "average_precision": m["average_precision"], "precision@25": m["precision@25"],
                             "recall@50": m["recall@50"], **rm})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["average_precision", "precision@25", "recall@50", "rings_detected_share",
            "ring_member_precision", "ring_member_recall"]
    return df.groupby("config", sort=False)[cols].mean().round(3)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-seeds", type=int, default=5)
    p.add_argument("--split-seeds", type=int, default=3)
    p.add_argument("--out", default="reports")
    a = p.parse_args(argv)
    df = run(a.data_seeds, a.split_seeds)
    summary = summarise(df)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "ablation_runs.csv", index=False)
    (out / "ablation_summary.json").write_text(json.dumps(summary.to_dict(orient="index"), indent=2))
    print(summary.to_string())


if __name__ == "__main__":
    main()

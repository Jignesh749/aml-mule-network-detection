"""End-to-end run: generate ledger -> features -> scores -> investigator case files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import generate
from .explain import narrate, reason_codes
from .features import RELATIONAL_FEATURES, account_features, build_graph, relational_features
from .scoring import FEATURES, RULES, expand_rings, score


def case_narrative(ring: set[str], f: pd.DataFrame, s: pd.DataFrame, tx: pd.DataFrame, llm=None) -> dict:
    members = sorted(ring, key=lambda a: -s.loc[a, "risk_score"])
    inner = tx[tx["src"].isin(ring) & tx["dst"].isin(ring)]
    collector = inner.groupby("dst")["amount"].sum().idxmax() if len(inner) else members[0]
    fired = [r for r in RULES if s.loc[members, r].sum() > 0]
    facts = {
        "members": members,
        "suspected_collector": collector,
        "internal_flow_cad": round(float(inner["amount"].sum()), 2),
        "cash_out_cad": round(float(f.loc[members, "cash_out_amt"].sum()), 2),
        "median_dwell_hours": round(float(f.loc[members, "median_dwell_h"].median()), 1),
        "rules_fired": fired,
        "max_risk_score": round(float(s.loc[members, "risk_score"].max()), 3),
        "max_str_probability": round(float(s.loc[members, "str_probability"].max()), 3),
    }
    if "reason_codes" in s.columns:
        facts["lead_member_reasons"] = s.loc[members[0], "reason_codes"]
    facts["summary"], facts["summary_source"] = narrate(facts, llm=llm)
    return facts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accounts", type=int, default=3000)
    p.add_argument("--rings", type=int, default=12)
    p.add_argument("--out", default="reports")
    a = p.parse_args(argv)

    accounts, tx = generate(a.accounts, a.rings)
    f = account_features(accounts, tx)
    f = f.join(relational_features(f, tx))
    acc = accounts.set_index("account_id").reindex(f.index)
    s, metrics, art = score(f, acc["str_filed"], truth=acc["is_mule"], return_model=True,
                             features=FEATURES + RELATIONAL_FEATURES)
    top = s.sort_values("risk_score", ascending=False).head(100).index
    s = s.join(reason_codes(art["model"], f[art["features"]].astype(float), top, art["features"]))
    rings = expand_rings(build_graph(tx), s)
    true_rings = accounts[accounts.ring_id >= 0].groupby("ring_id")["account_id"].apply(set)
    found = sum(any(len(r & t) >= 2 for r in rings) for t in true_rings)
    flagged = set().union(*rings) if rings else set()
    metrics["ring_member_precision"] = round(float(acc.loc[list(flagged), "is_mule"].mean()), 3) if flagged else 0.0
    metrics.update({"candidate_rings": len(rings), "true_rings": len(true_rings), "true_rings_detected": found})

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    s.loc[top].round(4).to_csv(out / "alert_queue.csv")
    cases = [case_narrative(r, f, s, tx) for r in sorted(rings, key=len, reverse=True)]
    (out / "case_files.json").write_text(json.dumps(cases, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    if cases:
        print("\nTop case:", cases[0]["summary"])
        print("Lead member reasons:", cases[0].get("lead_member_reasons", ""))


if __name__ == "__main__":
    main()

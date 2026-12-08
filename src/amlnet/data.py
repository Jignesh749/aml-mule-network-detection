"""Synthetic retail-banking transaction ledger with injected money-mule rings.

Normal customers pay merchants and each other. Mule rings follow the typology
seen in Canadian FINTRAC guidance: many victims send funds to a set of mule
accounts, mules quickly forward most of the money (often in amounts just
under the $10,000 reporting threshold) to a collector account, which then
cashes out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-01-01")


def generate(n_accounts: int = 3000, n_rings: int = 12, days: int = 90, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    accounts = pd.DataFrame({
        "account_id": [f"A{i:05d}" for i in range(n_accounts)],
        "account_age_days": rng.integers(30, 4000, n_accounts),
        "segment": rng.choice(["retail", "student", "small_business"], n_accounts, p=[0.75, 0.15, 0.10]),
        "is_mule": 0,
        "ring_id": -1,
    })
    ids = accounts["account_id"].to_numpy()
    rows = []

    # Normal activity: peer-to-peer transfers, payroll-like inflows, bill payments
    n_normal = n_accounts * 25
    src = rng.integers(0, n_accounts, n_normal)
    dst = rng.integers(0, n_accounts, n_normal)
    keep = src != dst
    amt = np.round(rng.lognormal(4.6, 1.1, n_normal), 2)
    ts = START + pd.to_timedelta(rng.uniform(0, days * 24, n_normal), unit="h")
    for s, d, a, t in zip(src[keep], dst[keep], amt[keep], ts[keep]):
        rows.append((ids[s], ids[d], a, t, "e-transfer"))

    # Legitimate look-alikes: small businesses that move money fast, and genuine
    # large payments (rent deposits, used-car purchases) just under $10k
    biz = np.flatnonzero(accounts["segment"].to_numpy() == "small_business")
    for b in rng.choice(biz, size=len(biz) // 3, replace=False):
        suppliers = rng.choice(n_accounts, size=int(rng.integers(4, 10)), replace=False)
        for _ in range(int(rng.integers(8, 20))):
            t_in = START + pd.Timedelta(hours=float(rng.uniform(0, days * 24 - 48)))
            a_in = float(np.round(rng.uniform(800, 6000), 2))
            rows.append((ids[rng.integers(n_accounts)], ids[b], a_in, t_in, "e-transfer"))
            rows.append((ids[b], ids[rng.choice(suppliers)], round(a_in * rng.uniform(0.6, 0.95), 2),
                         t_in + pd.Timedelta(hours=float(rng.uniform(1, 48))), "wire"))
    for _ in range(n_accounts // 10):
        s_, d_ = rng.choice(n_accounts, 2, replace=False)
        rows.append((ids[s_], ids[d_], float(np.round(rng.uniform(9000, 9999), 2)),
                     START + pd.Timedelta(hours=float(rng.uniform(0, days * 24))), "e-transfer"))

    # Mule rings
    used = set()
    for ring in range(n_rings):
        pool = [i for i in range(n_accounts) if i not in used]
        members = rng.choice(pool, size=int(rng.integers(4, 9)), replace=False)
        used.update(members.tolist())
        collector, mules = members[0], members[1:]
        accounts.loc[members, "is_mule"] = 1
        accounts.loc[members, "ring_id"] = ring
        accounts.loc[mules, "account_age_days"] = rng.integers(10, 120, len(mules))  # newly opened
        for m in mules:
            victims = rng.choice(n_accounts, size=int(rng.integers(6, 15)), replace=False)
            for v in victims:
                if v in members:
                    continue
                t_in = START + pd.Timedelta(hours=float(rng.uniform(0, days * 24 - 72)))
                a_in = float(np.round(rng.uniform(1500, 9500), 2))
                rows.append((ids[v], ids[m], a_in, t_in, "e-transfer"))
                # forward 85-97% within hours, sometimes split into sub-threshold chunks
                fwd = a_in * rng.uniform(0.6, 0.97)
                t_out = t_in + pd.Timedelta(hours=float(rng.uniform(0.5, 72)))
                rows.append((ids[m], ids[collector], round(fwd, 2), t_out, "e-transfer"))
        # collector cashes out just under the reporting threshold
        for _ in range(int(rng.integers(5, 12))):
            t = START + pd.Timedelta(hours=float(rng.uniform(24, days * 24)))
            rows.append((ids[collector], "CASH_OUT", float(np.round(rng.uniform(9000, 9990), 2)), t, "cash_withdrawal"))

    tx = pd.DataFrame(rows, columns=["src", "dst", "amount", "timestamp", "channel"])
    tx = tx.sort_values("timestamp").reset_index(drop=True)
    tx.insert(0, "tx_id", [f"T{i:07d}" for i in range(len(tx))])
    # Historical labels are incomplete: only ~65% of mule accounts were ever reported (STR filed),
    # and a few legitimate accounts were reported in error.
    known = (accounts["is_mule"] == 1) & (rng.random(n_accounts) < 0.65)
    false_pos = (accounts["is_mule"] == 0) & (rng.random(n_accounts) < 0.004)
    accounts["str_filed"] = (known | false_pos).astype(int)
    return accounts, tx

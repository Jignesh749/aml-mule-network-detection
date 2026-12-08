# AML Mule-Network Detection

Graph-based detection of money-mule rings for anti-money-laundering (AML) transaction monitoring, with an investigator-ready alert queue and case files.

## Why this matters

Canadian banks must report suspicious transactions to FINTRAC, and money-mule networks (accounts recruited to receive and quickly forward fraud proceeds) are one of the most common typologies. Traditional rule engines look at one account at a time, which produces large alert volumes with low precision and misses the **network** pattern: many victims → several new mule accounts → one collector → cash out just under the $10,000 reporting threshold.

This project scores accounts with a hybrid of typology rules, an unsupervised anomaly model and a supervised model trained on **incomplete historical STR labels**, then expands high-risk accounts into **candidate rings** over the transaction graph so investigators work one case per network instead of one alert per account.

## Approach

| Stage | What it does |
|---|---|
| `data.py` | Synthetic 90-day ledger (≈80k transactions) with injected mule rings, plus legitimate look-alikes: fast-moving small businesses and genuine just-under-$10k payments. Only ~65% of mules have a past STR, and some STRs are false positives. |
| `features.py` | Behavioural + network features: pass-through ratio, median dwell time between inflow and outflow, fan-in, destination concentration, near-threshold count (structuring), cash-out value, PageRank. |
| `scoring.py` | Four typology rules (rapid pass-through, structuring, new-account fan-in, concentrated outflow) + Isolation Forest + gradient-boosted classifier → blended risk score. Rings = connected components of risky accounts linked by material flows (≥ $5k) that contain a strong seed. |
| `cli.py` | Writes `alert_queue.csv`, `case_files.json` (members, suspected collector, flows, typologies, plain-English summary) and `metrics.json`. |

## Results (holdout, synthetic data, seed 7)

| Metric | Hybrid model | Rules only (≥2 rules) |
|---|---|---|
| Precision@10 alerts | **1.00** | – |
| Precision@25 alerts | **0.80** | – |
| Recall@50 alerts | **1.00** | 0.54 |
| Ring members correctly flagged | 96% | – |
| True rings surfaced as cases | 8 / 12 | – |

The hybrid model finds every holdout mule within the top 50 alerts, where the rule engine alone catches about half — while training on labels that miss a third of the real mules.

Example case summary:

> 9 linked accounts moved $322,765 internally; funds were forwarded to A02295 after a median 35.5h dwell. Typologies: R2_structuring, R3_new_account_fan_in, R4_concentrated_outflow.

## Run it

```bash
pip install -e ".[dev]"
aml-mule-network-detection --help
python -m amlnet.cli --accounts 3000 --rings 12 --out reports
pytest -q
```

## Extending to production

- Replace `generate()` with a reader over the core-banking transaction table; features are plain pandas and port directly to Spark/SQL.
- Feed confirmed investigation outcomes back as labels (active learning loop).
- Add temporal graph features (rolling 7/30-day windows) and device/IP links for stronger entity linkage.
- Case files map naturally onto the STR narrative fields.

## Tech

Python · pandas · NetworkX · scikit-learn (HistGradientBoosting, IsolationForest) · pytest · GitHub Actions

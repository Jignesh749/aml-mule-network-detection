# AML Mule-Network Detection

Graph-based detection of money-mule rings for anti-money-laundering (AML) transaction monitoring, with an investigator-ready alert queue and case files.

## Why this matters

Canadian banks must report suspicious transactions to FINTRAC, and money-mule networks (accounts recruited to receive and quickly forward fraud proceeds) are one of the most common typologies. Traditional rule engines look at one account at a time, which produces large alert volumes with low precision and misses the **network** pattern: many victims → several new mule accounts → one collector → cash out just under the $10,000 reporting threshold.

This project scores accounts with a hybrid of typology rules, an unsupervised anomaly model and a supervised model trained on **incomplete historical STR labels**, then expands high-risk accounts into **candidate rings** over the transaction graph so investigators work one case per network instead of one alert per account.

## Approach

| Stage | What it does |
|---|---|
| `data.py` | Synthetic 90-day ledger (≈80k transactions) with injected mule rings, plus legitimate look-alikes: fast-moving small businesses and genuine just-under-$10k payments. Only ~65% of mules have a past STR, and some STRs are false positives. |
| `features.py` | Behavioural + network features: pass-through ratio, median dwell time between inflow and outflow, fan-in, destination concentration, near-threshold count (structuring), cash-out value, PageRank — plus four **relational** features: value-weighted one-hop aggregates of counterparties' own features (do the accounts I pay cash out? are the accounts paying me brand new?). |
| `scoring.py` | Four typology rules (rapid pass-through, structuring, new-account fan-in, concentrated outflow) + Isolation Forest + gradient-boosted classifier → blended risk score. Training accounts are scored out-of-fold. Rings = connected components of risky accounts linked by material flows (≥ $5k) that contain a strong seed, plus any account that receives material flows from ≥ 2 seeds (shared-counterparty expansion). |
| `benchmark.py` | Ablation over 5 synthetic ledgers × 3 train/holdout splits for each upgrade below. |
| `explain.py` | **Detect → attribute → narrate.** Platt calibration fitted on out-of-fold predictions, per-alert reason codes (occlusion attribution in probability points), and case narratives from an optional LLM that must pass a grounding check or fall back to a deterministic template. |
| `cli.py` | Writes `alert_queue.csv` (with `str_probability` and `reason_codes`), `case_files.json` (members, suspected collector, flows, typologies, narrative + its source) and `metrics.json`. |

## Results (holdout, synthetic data, seed 7)

| Metric | Hybrid model | Rules only (≥2 rules) |
|---|---|---|
| Precision@10 alerts | **1.00** | – |
| Precision@25 alerts | **0.92** | – |
| Recall@50 alerts | **1.00** | 0.54 |
| Average precision (holdout) | **0.997** | – |
| Ring members correctly flagged | 100% | – |
| True rings surfaced as cases | **11 / 12** (in 10 cases) | – |

The hybrid model finds every holdout mule within the top 50 alerts, where the rule engine alone catches about half — while training on labels that miss a third of the real mules. Rings 3 and 5 surface as a single 7-account case because they are joined by a material flow; the one ring still missed has a single member above the seed threshold.

### Ablation: what neighbourhood information buys (5 ledgers × 3 splits)

A recent study on a large bank dataset ([Ahmad & Deodhar, arXiv:2610.21314](https://arxiv.org/pdf/2610.21314)) found that graph models with neighbourhood aggregation beat gradient-boosted trees on flat per-account features by about 0.08 PR-AUC, mostly through recall. That raised the question for this repo: what does neighbourhood information add here, cheaply, without a GNN? `python -m amlnet.benchmark` answers it (mean over 15 runs):

| Configuration | Holdout avg. precision | Precision@25 | True rings surfaced | Ring-member precision | Mules covered by a case |
|---|---|---|---|---|---|
| Baseline (v0.1) | 0.977 | 0.941 | 64.4% | 0.990 | 46.4% |
| + relational features | **0.997** | **0.981** | 62.2% | 0.995 | 47.7% |
| + out-of-fold training scores | 0.997 | 0.981 | 65.6% | 1.000 | 49.1% |
| + shared-counterparty expansion (current) | 0.997 | 0.981 | **90.0%** | 0.998 | **67.3%** |

What the diagnosis showed:

- **Relational features fix alert ranking, not case building.** The worst ledger went from 0.951 to 0.991 average precision. They are plain value-weighted group-bys (GraphSAGE-style mean aggregation), use no labels, and port to SQL unchanged.
- **Rings were lost at the collector.** Rings are stars around a collector whose own profile (few senders, cash withdrawals) often scores below the 0.35 member threshold. Without it the star falls apart into isolated mules and no case is opened. Adding any account paid ≥ $5k by two or more seeds recovers 26 points of ring detection while member precision stays at 0.998.
- **In-sample scores were hiding unlabelled mules.** A model scoring the accounts it was trained on pushes the third of mules with no past STR towards zero. Training accounts are now scored out-of-fold. This is a small gain on its own but it matters for any process that scores the whole book.

### Calibration: can an investigator trust the number on an alert?

The ranking above only needs the score to be *ordered* correctly. Alert thresholds, capacity planning and "auto-close below X" policies need it to be a real probability. The raw gradient-boosted score is overconfident, so `str_probability` applies Platt scaling fitted on 5-fold out-of-fold training predictions (monotonic, so every ranking metric above is unchanged).

| Holdout | Raw model score | Calibrated `str_probability` |
|---|---|---|
| Expected calibration error vs STR outcomes | 0.015 | **0.008** |
| Alerts scored ≥ 0.5: mean score vs actual STR rate | 0.81 vs 0.70 (10 alerts) | **0.61 vs 0.60** (5 alerts) |

The fitted slope is 0.31, i.e. the raw model's log-odds are about three times too extreme. Two details mattered: with only a few dozen rare, near-separable positives the textbook MLE diverges to a 0/1 step function, so the fit uses Platt's original smoothed targets; and the probability is calibrated to **STR outcomes, not true mule status**. Because past STRs missed about a third of the mules, it understates true risk (ECE vs ground truth is 0.012), which is why the column is named for what it actually estimates.

### Reason codes on every alert

Each of the top 100 alerts carries the three features that moved its score most, measured by resetting one feature to the population median and recording the drop in model probability (a dependency-free stand-in for TreeSHAP):

> total inflow $89,829 vs typical $5,078 (+92 pts) | recipients' distinct senders (value-weighted) 38 vs typical 28 (+72 pts) | share of outflow to top recipient 85% vs typical 32% (+57 pts)

### Narratives: LLM optional, hallucination not allowed

`narrate(facts, llm=...)` accepts any prompt→text callable (a self-hosted model, an API client). The draft is used only if every account id and dollar amount in it appears in the case facts (amounts within 1%); otherwise, or if the model errors or times out, the deterministic template is used, and `summary_source` records which path was taken and why (e.g. `template_fallback:ungrounded A09999,$250,000`). No API key is needed to run or test the project.

```python
from amlnet.explain import narrate
text, source = narrate(case_facts, llm=lambda prompt: my_local_model.generate(prompt))
```

Example case summary (template path):

> 7 linked accounts moved $226,387 internally; funds were forwarded to A02553 after a median 34.5h dwell. Typologies: R2_structuring, R3_new_account_fan_in, R4_concentrated_outflow.

## Run it

```bash
pip install -e ".[dev]"
aml-mule-network-detection --help
python -m amlnet.cli --accounts 3000 --rings 12 --out reports
python -m amlnet.benchmark --data-seeds 5 --split-seeds 3   # ~2 min
pytest -q
```

## Extending to production

- Replace `generate()` with a reader over the core-banking transaction table; features are plain pandas and port directly to Spark/SQL.
- Feed confirmed investigation outcomes back as labels (active learning loop).
- Add temporal graph features (rolling 7/30-day windows) and device/IP links for stronger entity linkage. Compute relational aggregates only from rows dated before each account's alert date, so a backtest cannot see the future.
- If one-hop aggregates plateau, the next step is a heterogeneous GNN (e.g. GraphSAGE over accounts, devices and payees); keep this benchmark as the bar it must clear.
- Case files map naturally onto the STR narrative fields; keep the grounding check between any LLM and the filed narrative, and log `summary_source` for model-risk review.
- Re-fit the Platt calibrator whenever the model or alert population changes, and monitor ECE monthly alongside precision.
- Swap occlusion reason codes for TreeSHAP if exact additive attributions are needed for model-risk documentation.

## Tech

Python · pandas · NetworkX · scikit-learn (HistGradientBoosting, IsolationForest) · SciPy (calibration fit) · pytest · GitHub Actions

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
| `explain.py` | **Detect → attribute → narrate.** Platt calibration fitted on out-of-fold predictions, per-alert reason codes (occlusion attribution in probability points), and case narratives from an optional LLM that must pass a grounding check or fall back to a deterministic template. |
| `cli.py` | Writes `alert_queue.csv` (with `str_probability` and `reason_codes`), `case_files.json` (members, suspected collector, flows, typologies, narrative + its source) and `metrics.json`. |

## Results (holdout, synthetic data, seed 7)

| Metric | Hybrid model | Rules only (≥2 rules) |
|---|---|---|
| Precision@10 alerts | **1.00** | – |
| Precision@25 alerts | **0.80** | – |
| Recall@50 alerts | **1.00** | 0.54 |
| Ring members correctly flagged | 96% | – |
| True rings surfaced as cases | 8 / 12 | – |

The hybrid model finds every holdout mule within the top 50 alerts, where the rule engine alone catches about half — while training on labels that miss a third of the real mules.

### Calibration: can an investigator trust the number on an alert?

The ranking above only needs the score to be *ordered* correctly. Alert thresholds, capacity planning and "auto-close below X" policies need it to be a real probability. The raw gradient-boosted score is overconfident, so `str_probability` applies Platt scaling fitted on 5-fold out-of-fold training predictions (monotonic, so every ranking metric above is unchanged).

| Holdout | Raw model score | Calibrated `str_probability` |
|---|---|---|
| Expected calibration error vs STR outcomes | 0.016 | **0.008** |
| Alerts scored ≥ 0.5: mean score vs actual STR rate | 0.84 vs 0.60 | **0.62 vs 0.67** |

The fitted slope is 0.30, i.e. the raw model's log-odds are about three times too extreme. Two details mattered: with only a few dozen rare, near-separable positives the textbook MLE diverges to a 0/1 step function, so the fit uses Platt's original smoothed targets; and the probability is calibrated to **STR outcomes, not true mule status**. Because past STRs missed about a third of the mules, it understates true risk (ECE vs ground truth is 0.016), which is why the column is named for what it actually estimates.

### Reason codes on every alert

Each of the top 100 alerts carries the three features that moved its score most, measured by resetting one feature to the population median and recording the drop in model probability (a dependency-free stand-in for TreeSHAP):

> share of outflow to top recipient 86% vs typical 32% (+96 pts) | total inflow $295,516 vs typical $5,078 (+25 pts) | pass-through ratio 0.41 vs typical 1.17 (+3 pts)

### Narratives: LLM optional, hallucination not allowed

`narrate(facts, llm=...)` accepts any prompt→text callable (a self-hosted model, an API client). The draft is used only if every account id and dollar amount in it appears in the case facts (amounts within 1%); otherwise, or if the model errors or times out, the deterministic template is used, and `summary_source` records which path was taken and why (e.g. `template_fallback:ungrounded A09999,$250,000`). No API key is needed to run or test the project.

```python
from amlnet.explain import narrate
text, source = narrate(case_facts, llm=lambda prompt: my_local_model.generate(prompt))
```

Example case summary (template path):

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
- Case files map naturally onto the STR narrative fields; keep the grounding check between any LLM and the filed narrative, and log `summary_source` for model-risk review.
- Re-fit the Platt calibrator whenever the model or alert population changes, and monitor ECE monthly alongside precision.
- Swap occlusion reason codes for TreeSHAP if exact additive attributions are needed for model-risk documentation.

## Tech

Python · pandas · NetworkX · scikit-learn (HistGradientBoosting, IsolationForest) · SciPy (calibration fit) · pytest · GitHub Actions

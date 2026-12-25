# Changelog

## 2026-12-25
- Added four label-free relational features (one-hop, value-weighted counterparty aggregates). Holdout average precision rose from 0.977 to 0.997 (mean of 15 runs).
- Training accounts are now scored out-of-fold, so unlabelled mules in the training split are no longer pushed toward zero.
- Ring expansion now adds shared counterparties: accounts paid ≥ $5k by two or more seeds. True rings surfaced rose from 64% to 90%, and member precision stayed at 0.998.
- Added `amlnet.benchmark` (5 ledgers × 3 splits) and tests for each change.

## 2026-12-18
- Added `explain.py`: out-of-fold Platt calibration (`str_probability`), expected calibration error in `metrics.json`, per-alert reason codes, and LLM-optional case narratives with a grounding check and template fallback.
- Holdout ECE vs STR outcomes improved from 0.016 to 0.008; alert ranking metrics unchanged.

## 2026-12-08
- Initial release: synthetic ledger, behavioural and network features, hybrid rule/anomaly/GBM scoring, ring expansion and investigator case files.

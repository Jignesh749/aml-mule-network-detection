# Changelog

## 2026-12-18
- Added `explain.py`: out-of-fold Platt calibration (`str_probability`), expected calibration error in `metrics.json`, per-alert reason codes, and LLM-optional case narratives with a grounding check and template fallback.
- Holdout ECE vs STR outcomes improved from 0.016 to 0.008; alert ranking metrics unchanged.

## 2026-12-08
- Initial release: synthetic ledger, behavioural and network features, hybrid rule/anomaly/GBM scoring, ring expansion and investigator case files.

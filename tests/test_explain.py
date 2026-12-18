import numpy as np

from amlnet.cli import case_narrative
from amlnet.data import generate
from amlnet.explain import (expected_calibration_error, grounding_violations, narrate, platt_apply,
                            platt_fit, reason_codes)
from amlnet.features import account_features, build_graph
from amlnet.scoring import expand_rings, score

FACTS = {"members": ["A00001", "A00002", "A00003"], "suspected_collector": "A00003",
         "internal_flow_cad": 48210.55, "cash_out_cad": 30000.0, "median_dwell_hours": 6.5,
         "rules_fired": ["R2_structuring"], "max_risk_score": 0.91}


def test_ece_is_zero_for_perfect_calibration_and_large_for_overconfidence():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20_000)
    y = rng.uniform(size=p.size) < p
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.where(p > 0.5, 0.99, 0.01)) > 0.2


def test_platt_is_monotonic_and_stable_on_separable_scores():
    p = np.r_[np.full(500, 1e-6), np.full(10, 0.999)]
    y = np.r_[np.zeros(500), np.ones(10)]
    ab = platt_fit(p, y)
    assert np.isfinite(ab).all() and abs(ab[0]) < 10  # smoothed targets keep it finite
    q = platt_apply(np.linspace(0.01, 0.99, 50), ab)
    assert np.all(np.diff(q) > 0)


def test_calibration_keeps_ranking_and_reports_ece():
    accounts, tx = generate(n_accounts=1200, n_rings=6)
    f = account_features(accounts, tx)
    labels = accounts.set_index("account_id")["is_mule"].reindex(f.index)
    s, m, art = score(f, labels, return_model=True)
    ordered = s.sort_values("model_proba")["str_probability"].to_numpy()
    assert np.all(np.diff(ordered) >= -1e-12)  # monotonic map: alert ranking is unchanged
    assert 0 <= m["ece_calibrated_vs_str"] <= 1
    top = s.nlargest(20, "risk_score").index
    rc = reason_codes(art["model"], f[art["features"]].astype(float), top, art["features"])
    assert len(rc) == 20 and rc["reason_codes"].str.contains("pts").any()
    rings = expand_rings(build_graph(tx), s)
    case = case_narrative(rings[0], f, s.join(rc), tx)
    assert case["summary_source"] == "template" and not grounding_violations(case["summary"], case)


def test_grounded_llm_draft_is_accepted():
    draft = ("Accounts A00001 and A00002 forwarded about $48,211 to collector A00003 within a "
             "median 6.5 hours, with $30,000 withdrawn as cash.")
    text, src = narrate(FACTS, llm=lambda prompt: draft)
    assert src == "llm" and text == draft


def test_hallucinated_llm_draft_falls_back_to_template():
    draft = "A00001 sent $250,000 to A09999, an offshore account."
    text, src = narrate(FACTS, llm=lambda prompt: draft)
    assert src.startswith("template_fallback:ungrounded")
    assert "A09999" in src and "$250,000" in src
    assert "A09999" not in text


def test_llm_errors_never_block_the_case_file():
    def broken(prompt):
        raise TimeoutError("model server down")
    text, src = narrate(FACTS, llm=broken)
    assert src == "template_fallback:llm_error" and "A00003" in text


def test_prompt_contains_only_case_facts():
    seen = {}
    narrate(FACTS, llm=lambda prompt: seen.setdefault("p", prompt) and "")
    assert "A00003" in seen["p"] and "ONLY the facts" in seen["p"]

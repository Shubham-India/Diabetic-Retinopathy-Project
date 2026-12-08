"""
tests/test_decision.py — quality-aware referral rule (pipeline/decision.py).

Rule under test: REFER if calibrated P(grade>=2) >= threshold(quality)
(0.50 GOOD / 0.35 BORDERLINE) OR predicted grade >= 2. Lesion evidence is logged
only. REJECT-quality images must never receive a referral output.
"""

import pytest

from pipeline.decision import apply_referral_rule


def test_grade_0_no_refer():
    r = apply_referral_rule([0.92, 0.06, 0.01, 0.005, 0.005], quality_label="GOOD")
    assert r["referable_decision"] == "NO REFER"
    assert r["grade_alone_decision"] == "NO REFER"
    assert r["is_referable"] is False and r["grade_alone_referable"] is False
    assert r["predicted_grade"] == 0
    assert r["referable_probability"] < 0.10
    assert r["quality_tier"] == "GOOD"
    assert r["trigger"] == "none"
    assert r["rule_name"] == "quality_aware_referral_rule"


def test_high_grade_refer_both_triggers():
    r = apply_referral_rule([0.01, 0.04, 0.15, 0.70, 0.10], quality_label="GOOD")
    assert r["referable_decision"] == "REFER" and r["grade_alone_decision"] == "REFER"
    assert r["predicted_grade"] == 3
    assert r["trigger"] == "both"
    assert "and predicted grade 3 >= 2" in r["reason"]


def test_probability_only_trigger_reason_text():
    # argmax = grade 0 (0.45) but P(grade>=2) = 0.45 >= 0.35 on BORDERLINE quality
    r = apply_referral_rule([0.45, 0.10, 0.20, 0.15, 0.10], quality_label="BORDERLINE")
    assert r["predicted_grade"] == 0
    assert r["referable_decision"] == "REFER"
    assert r["trigger"] == "probability"
    assert "predicted grade 0 is below 2" in r["reason"]
    # The fixed 0.50 threshold does not refer this case.
    assert r["grade_alone_decision"] == "NO REFER"


def test_predicted_grade_only_trigger_reason_text():
    # argmax = grade 2 (0.40) but P(grade>=2) = 0.40 < 0.50 on GOOD quality
    r = apply_referral_rule([0.35, 0.25, 0.40, 0.0, 0.0], quality_label="GOOD")
    assert r["predicted_grade"] == 2
    assert r["referable_probability"] < 0.50
    assert r["referable_decision"] == "REFER"
    assert r["trigger"] == "predicted_grade"
    # The pre-v1.0 text claimed "P >= threshold" here, which was false.
    assert "is below threshold 0.50" in r["reason"]


def test_borderline_threshold_lower_than_good():
    probs = [0.40, 0.20, 0.25, 0.10, 0.05]   # P(grade>=2) = 0.40, argmax 0
    good = apply_referral_rule(probs, quality_label="GOOD")
    border = apply_referral_rule(probs, quality_label="BORDERLINE")
    assert good["threshold_applied"] == pytest.approx(0.50)
    assert border["threshold_applied"] == pytest.approx(0.35)
    assert good["referable_decision"] == "NO REFER"
    assert border["referable_decision"] == "REFER"


def test_threshold_boundary_is_inclusive():
    probs = [0.50, 0.0, 0.25, 0.25, 0.0]       # P(grade>=2) exactly 0.50, argmax 0
    assert apply_referral_rule(probs, quality_label="GOOD")["referable_decision"] == "REFER"


def test_lesion_evidence_is_logged_but_not_used():
    probs = [0.92, 0.06, 0.01, 0.005, 0.005]
    plain = apply_referral_rule(probs, quality_label="GOOD")
    with_lesions = apply_referral_rule(probs, quality_label="GOOD", ma_count=500, he_presence=True, ex_area=0.2)
    assert plain["referable_decision"] == with_lesions["referable_decision"] == "NO REFER"
    assert with_lesions["evidence"] == {"ma_count": 500, "he_presence": True, "ex_area": 0.2}


@pytest.mark.parametrize("label", ["REJECT", "reject", "Reject"])
def test_reject_quality_raises(label):
    with pytest.raises(ValueError, match="REJECT"):
        apply_referral_rule([0.92, 0.06, 0.01, 0.005, 0.005], quality_label=label)


def test_unknown_quality_raises():
    with pytest.raises(ValueError):
        apply_referral_rule([0.92, 0.06, 0.01, 0.005, 0.005], quality_label="UnknownQuality")


def test_quality_label_case_insensitive():
    assert apply_referral_rule([0.9, 0.1, 0, 0, 0], quality_label="Good")["quality_tier"] == "GOOD"


@pytest.mark.parametrize("bad", [[0.5, 0.5], [-0.1, 0.5, 0.2, 0.2, 0.2], [0.0, 0.0, 0.0, 0.0, 0.0]])
def test_invalid_probabilities_raise(bad):
    with pytest.raises(ValueError):
        apply_referral_rule(bad)


def test_accepts_calibration_dict():
    r = apply_referral_rule({"calibrated_probabilities": [0.1, 0.1, 0.6, 0.1, 0.1]}, quality_label="GOOD")
    assert r["referable_decision"] == "REFER"
    assert sum(r["calibrated_probabilities"]) == pytest.approx(1.0)

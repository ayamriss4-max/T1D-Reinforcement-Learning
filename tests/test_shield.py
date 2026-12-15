"""Tests unitaires du bouclier de securite (SafetyShield)."""
from __future__ import annotations
from src.safety.shield import SafetyShield, ShieldConfig

def test_nominal_action_passes_unchanged() -> None:
    shield = SafetyShield(ShieldConfig())
    res = shield.filter_action(1.2, cgm_mgdl=135.0, slope_mgdl_per_min=0.1, iob_u=1.5)
    assert res.safe_dose == 1.2
    assert res.shield_applied is False
    assert res.reason == "nominal"

def test_blocks_insulin_in_hypo_or_falling_trend() -> None:
    shield = SafetyShield(ShieldConfig())
    r_low = shield.filter_action(2.0, cgm_mgdl=72.0, slope_mgdl_per_min=0.0, iob_u=0.0)
    assert r_low.safe_dose == 0.0 and r_low.shield_applied is True
    r_fall = shield.filter_action(1.5, cgm_mgdl=90.0, slope_mgdl_per_min=-1.2, iob_u=1.0)
    assert r_fall.safe_dose == 0.0 and r_fall.shield_applied is True

def test_caps_excessive_dose_and_high_iob() -> None:
    shield = SafetyShield(ShieldConfig(max_dose_u=3.0, max_iob_u=8.0))
    r_cap = shield.filter_action(5.0, cgm_mgdl=190.0, slope_mgdl_per_min=0.5, iob_u=2.0)
    assert r_cap.safe_dose == 3.0 and r_cap.shield_applied is True
    r_iob = shield.filter_action(2.0, cgm_mgdl=160.0, slope_mgdl_per_min=0.0, iob_u=8.5)
    assert r_iob.safe_dose == 0.75 and r_iob.shield_applied is True

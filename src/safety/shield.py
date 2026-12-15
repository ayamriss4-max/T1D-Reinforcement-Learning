"""Bouclier de securite (safety shield) deterministe pour le controle glycemique."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict

@dataclass(frozen=True)
class ShieldConfig:
    min_safe_cgm_mgdl: float = 80.0
    hypo_cutoff_cgm_mgdl: float = 95.0
    falling_slope_threshold_mgdl_per_min: float = -0.8
    max_iob_u: float = 8.0
    max_dose_u: float = 3.0

@dataclass(frozen=True)
class ShieldDecision:
    safe_dose: float
    proposed_dose: float
    shield_applied: bool
    reason: str
    def to_info(self) -> Dict[str, object]:
        return {"proposed_dose": self.proposed_dose, "safe_dose": self.safe_dose, "shield_applied": self.shield_applied, "shield_reason": self.reason}

class SafetyShield:
    def __init__(self, config: ShieldConfig | None = None) -> None:
        self.config = config or ShieldConfig()
    def filter_action(self, proposed_dose: float, *, cgm_mgdl: float, slope_mgdl_per_min: float = 0.0, iob_u: float = 0.0) -> ShieldDecision:
        cfg = self.config
        raw = max(0.0, float(proposed_dose))
        if cgm_mgdl <= cfg.min_safe_cgm_mgdl:
            return ShieldDecision(0.0, raw, raw > 0.0, "cgm_below_min_safe")
        if cgm_mgdl <= cfg.hypo_cutoff_cgm_mgdl and slope_mgdl_per_min < cfg.falling_slope_threshold_mgdl_per_min:
            return ShieldDecision(0.0, raw, raw > 0.0, "hypo_trend_cutoff")
        if iob_u >= cfg.max_iob_u and cgm_mgdl < 140.0:
            return ShieldDecision(0.0, raw, raw > 0.0, "high_iob_cutoff")
        capped = min(raw, cfg.max_dose_u)
        if iob_u >= cfg.max_iob_u:
            capped = min(capped, 0.25 * cfg.max_dose_u)
        applied = abs(capped - raw) > 1e-9
        reason = "max_dose_cap" if applied else "nominal"
        return ShieldDecision(capped, raw, applied, reason)

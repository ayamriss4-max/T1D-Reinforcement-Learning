"""Tests des contrôleurs de référence (Lot 3).

Objectif : figer le comportement **attendu** des baselines avant qu'elles ne
servent de point de comparaison. Un baseline qui dérive sans que personne ne le
remarque fausse toutes les conclusions du Lot 8.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.controllers import load_controller_config, make_controller
from src.controllers.basal_bolus import BasalBolusController, BasalBolusParams
from src.controllers.pid import PIDController, PIDParams

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "controllers.json"


def bb_params(**overrides) -> BasalBolusParams:
    base = dict(
        basal_u_per_h=0.6,
        icr_g_per_u=10.0,
        isf_mgdl_per_u=50.0,
        target_mgdl=110.0,
        hypo_guard_mgdl=90.0,
        bolus_duration_min=30.0,
        correction_duration_min=30.0,
        max_dose_u_per_step=3.0,
    )
    base.update(overrides)
    return BasalBolusParams(**base)


def pid_params(**overrides) -> PIDParams:
    base = dict(kp=0.003, ki=0.0002, kd=0.02, target_mgdl=115.0, integral_limit_u=0.5,
                max_dose_u_per_step=3.0, basal_feedforward_u_per_h=0.0)
    base.update(overrides)
    return PIDParams(**base)


BASAL_STEP = 0.6 * 5.0 / 60.0  # 0.05 U par pas de 5 min


class TestBasalBolus:
    def test_bolus_is_spread_over_injection_window(self) -> None:
        """60 g / ICR 10 = 6 U, étalés sur 30 min, soit 1 U par pas de 5 min."""
        controller = BasalBolusController(bb_params())
        first = controller.dose(110.0, carbs_g=60.0, dt_min=5.0)
        assert first == pytest.approx(BASAL_STEP + 1.0)
        assert controller.pending_u == pytest.approx(5.0)

        delivered = [first]
        for _ in range(5):
            delivered.append(controller.dose(110.0, dt_min=5.0))
        assert controller.pending_u == pytest.approx(0.0)
        bolus_total = sum(delivered) - 6 * BASAL_STEP
        assert bolus_total == pytest.approx(6.0)
        # Le pas suivant ne contient plus que la basale.
        assert controller.dose(110.0, dt_min=5.0) == pytest.approx(BASAL_STEP)

    def test_correction_is_spread_and_uses_isf(self) -> None:
        """BG 200, cible 110, ISF 50 -> 1.8 U, réparties sur 6 pas."""
        controller = BasalBolusController(bb_params())
        dose = controller.dose(200.0, dt_min=5.0)
        assert dose == pytest.approx(BASAL_STEP + 1.8 / 6.0)

    def test_iob_cancels_pending_correction(self) -> None:
        """Une correction déjà active ne doit pas être redemandée."""
        controller = BasalBolusController(bb_params())
        assert controller.dose(200.0, dt_min=5.0, iob_u=2.0) == pytest.approx(BASAL_STEP)

    def test_no_correction_below_hypo_guard(self) -> None:
        controller = BasalBolusController(bb_params())
        assert controller.dose(85.0, dt_min=5.0) == pytest.approx(BASAL_STEP)

    def test_output_is_saturated(self) -> None:
        controller = BasalBolusController(bb_params(max_dose_u_per_step=1.0, isf_mgdl_per_u=20.0))
        assert controller.dose(400.0, dt_min=5.0) == pytest.approx(1.0)

    def test_negative_carbs_rejected(self) -> None:
        controller = BasalBolusController(bb_params())
        with pytest.raises(ValueError):
            controller.dose(120.0, carbs_g=-5.0, dt_min=5.0)

    def test_reset_clears_pending_bolus(self) -> None:
        controller = BasalBolusController(bb_params())
        controller.dose(110.0, carbs_g=60.0, dt_min=5.0)
        assert controller.pending_u > 0.0
        controller.reset()
        assert controller.pending_u == 0.0

    def test_invalid_params_rejected(self) -> None:
        with pytest.raises(ValueError):
            bb_params(icr_g_per_u=0.0)
        with pytest.raises(ValueError):
            bb_params(target_mgdl=110.0, hypo_guard_mgdl=150.0)


class TestPID:
    def test_at_target_outputs_feedforward_only(self) -> None:
        assert PIDController(pid_params()).dose(115.0, dt_min=5.0) == pytest.approx(0.0)
        ff = PIDController(pid_params(basal_feedforward_u_per_h=1.2)).dose(115.0, dt_min=5.0)
        assert ff == pytest.approx(1.2 * 5.0 / 60.0)

    def test_higher_glucose_means_more_insulin(self) -> None:
        controller = PIDController(pid_params())
        d_low = controller.dose(140.0, dt_min=5.0)
        controller.reset()
        d_high = controller.dose(220.0, dt_min=5.0)
        assert d_high > d_low > 0.0

    def test_output_is_bounded(self) -> None:
        controller = PIDController(pid_params(kp=0.5))
        assert controller.dose(400.0, dt_min=5.0) == pytest.approx(3.0)
        controller.reset()
        assert controller.dose(20.0, dt_min=5.0) == pytest.approx(0.0)

    def test_integral_term_is_bounded(self) -> None:
        """500 pas d'hyperglycémie ne doivent pas charger une intégrale géante."""
        controller = PIDController(pid_params())
        for _ in range(500):
            controller.dose(300.0, dt_min=5.0)
        assert controller.integral_u <= 0.5 + 1e-9

    def test_anti_windup_freezes_integral_when_saturated(self) -> None:
        """Sortie saturée haut + erreur positive : l'intégrale ne doit pas bouger."""
        controller = PIDController(pid_params(kp=0.05))
        for _ in range(200):
            controller.dose(300.0, dt_min=5.0)
        assert controller.integral_u == pytest.approx(0.0)

    def test_derivative_brakes_after_a_peak(self) -> None:
        controller = PIDController(pid_params())
        controller.dose(300.0, dt_min=5.0)  # établit l'erreur précédente
        assert controller.dose(115.0, dt_min=5.0) == pytest.approx(0.0)

    def test_reset_clears_state(self) -> None:
        controller = PIDController(pid_params())
        for _ in range(10):
            controller.dose(250.0, dt_min=5.0)
        controller.reset()
        assert controller.integral_u == pytest.approx(0.0)
        assert controller.dose(115.0, dt_min=5.0) == pytest.approx(0.0)

    def test_all_zero_gains_rejected(self) -> None:
        with pytest.raises(ValueError):
            pid_params(kp=0.0, ki=0.0, kd=0.0)

    def test_non_finite_cgm_rejected(self) -> None:
        with pytest.raises(ValueError):
            PIDController(pid_params()).dose(float("nan"), dt_min=5.0)


class TestConfigLoading:
    def test_all_cohorts_load(self) -> None:
        for cohort in ("adult", "adolescent", "child"):
            params = load_controller_config(cohort, CONFIG)
            assert params.basal_bolus.icr_g_per_u > 0.0
            assert params.pid.max_dose_u_per_step > 0.0

    def test_cohorts_have_distinct_parameters(self) -> None:
        """Un enfant et un adulte n'ont pas la même sensibilité : si c'est identique, c'est un bug."""
        adult = load_controller_config("adult", CONFIG)
        child = load_controller_config("child", CONFIG)
        assert adult.basal_bolus.isf_mgdl_per_u != child.basal_bolus.isf_mgdl_per_u

    def test_unknown_cohort_rejected(self) -> None:
        with pytest.raises(ValueError):
            load_controller_config("elderly", CONFIG)

    def test_unknown_key_rejected(self) -> None:
        """Une faute de frappe dans une clé doit échouer, pas retomber sur un défaut."""
        raw = json.loads(CONFIG.read_text(encoding="utf-8"))
        raw["cohorts"]["adult"]["basal_bolus"]["icr_per_u"] = 12.0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with pytest.raises(ValueError):
                load_controller_config("adult", path)

    def test_factory_returns_the_right_type(self) -> None:
        assert isinstance(make_controller("basal_bolus", "adult", CONFIG), BasalBolusController)
        assert isinstance(make_controller("pid", "child", CONFIG), PIDController)
        with pytest.raises(ValueError):
            make_controller("mpc", "adult", CONFIG)
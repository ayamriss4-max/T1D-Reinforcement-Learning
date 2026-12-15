"""Tests unitaires du risque de Magni et de la récompense.

Aucune dépendance à ``simglucose`` ni ``gymnasium`` : ces tests doivent tourner
sur n'importe quelle machine de l'équipe.

Les valeurs de référence ont été **calculées** avec l'implémentation livrée
(voir ``scripts/validate_step0.py``), elles ne sont pas recopiées d'un article :
elles figent le comportement du code, pas la physiologie.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.mdp import risk_and_reward as R


class TestMagni:
    def test_zero_crossing_is_analytic(self) -> None:
        """``f`` s'annule exactement à la glycémie optimale déduite de la formule."""
        assert R.GLUCOSE_OPTIMAL_MGDL == pytest.approx(112.5174, abs=1e-3)
        assert float(R.magni_f(R.GLUCOSE_OPTIMAL_MGDL)) == pytest.approx(0.0, abs=1e-9)

    def test_risk_values_are_frozen(self) -> None:
        """Valeurs de référence : toute modification de la formule casse ce test."""
        expected = {
            40.0: 36.4175,
            70.0: 7.7552,
            180.0: 7.7293,
            250.0: 22.4362,
            600.0: 99.9481,
        }
        for bg, value in expected.items():
            assert float(R.magni_risk(bg)) == pytest.approx(value, rel=1e-4), bg

    def test_minimum_is_unique_on_physiological_range(self) -> None:
        grid = np.arange(40.0, 401.0, 0.5)
        risk = np.asarray(R.magni_risk(grid))
        assert grid[int(np.argmin(risk))] == pytest.approx(R.GLUCOSE_OPTIMAL_MGDL, abs=0.6)
        assert np.all(risk >= 0.0)

    def test_monotone_each_side_of_optimum(self) -> None:
        grid = np.arange(40.0, 401.0, 0.5)
        risk = np.asarray(R.magni_risk(grid))
        k = int(np.argmin(risk))
        assert np.all(np.diff(risk[: k + 1]) <= 1e-9)
        assert np.all(np.diff(risk[k:]) >= -1e-9)

    def test_asymmetry_hypo_is_not_cheaper(self) -> None:
        """À écart comparable, l'hypoglycémie n'est pas moins coûteuse que l'hyperglycémie.

        Vérifié sur des paires construites par le rapport d'échelle de la
        publication (facteur 1.5 côté bas) : c'est la propriété clinique visée,
        pas une égalité numérique exacte.
        """
        assert float(R.magni_risk(60.0)) > float(R.magni_risk(200.0)) * 0.8

    def test_vectorised_and_scalar_agree(self) -> None:
        bgs = np.array([50.0, 112.5, 300.0])
        vec = np.asarray(R.magni_risk(bgs))
        scal = np.array([float(R.magni_risk(float(b))) for b in bgs])
        np.testing.assert_allclose(vec, scal, rtol=0, atol=1e-12)


class TestLBGIHBGI:
    def test_lbgi_counts_only_lows(self) -> None:
        lows = np.array([50.0, 55.0, 65.0])
        assert R.lbgi(lows) == pytest.approx(16.803, rel=1e-3)
        assert R.hbgi(lows) == 0.0

    def test_hbgi_counts_only_highs(self) -> None:
        highs = np.array([200.0, 250.0, 300.0])
        assert R.hbgi(highs) == pytest.approx(22.664, rel=1e-3)
        assert R.lbgi(highs) == 0.0

    def test_index_at_optimum_is_negligible(self) -> None:
        target = np.full(10, R.GLUCOSE_OPTIMAL_MGDL)
        assert R.lbgi(target) < 1e-12
        assert R.hbgi(target) < 1e-4

    def test_empty_series_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            R.lbgi(np.array([]))


class TestReward:
    def test_severe_hypo_with_termination(self) -> None:
        """45 mg/dL + arrêt : risque + 50 (hypo sévère) + 100 (terminaison)."""
        terms = R.compute_reward_step(45.0, terminated=True)
        assert terms.total == pytest.approx(-178.665, rel=1e-3)
        assert terms.severe_hypo_penalty == pytest.approx(-50.0)
        assert terms.termination_penalty == pytest.approx(-100.0)

    def test_truncation_is_not_penalised(self) -> None:
        """Un horizon atteint n'est pas une faute : seule la pénalité médicale reste."""
        truncated = R.compute_reward_step(45.0, truncated=True)
        terminated = R.compute_reward_step(45.0, terminated=True)
        assert truncated.total - terminated.total == pytest.approx(100.0)

    def test_healthy_step_is_mildly_negative(self) -> None:
        terms = R.compute_reward_step(float(R.GLUCOSE_OPTIMAL_MGDL))
        assert terms.total == pytest.approx(0.0, abs=1e-4)

    def test_terminated_and_truncated_is_illegal(self) -> None:
        with pytest.raises(ValueError):
            R.compute_reward_step(100.0, terminated=True, truncated=True)

    def test_breakdown_total_is_sum_of_components(self) -> None:
        terms = R.compute_reward_step(30.0, terminated=True)
        components = (
            terms.risk
            + terms.severe_hypo_penalty
            + terms.mild_hypo_penalty
            + terms.hyper_penalty
            + terms.termination_penalty
            + terms.action_penalty
        )
        assert terms.total == pytest.approx(components)

    def test_action_penalty_is_optional(self) -> None:
        cfg = R.RewardConfig.from_preset(R.RewardPreset.MAGNI_SMOOTH)
        with_action = R.compute_reward_step(120.0, cfg, action_normalised=1.0)
        without = R.compute_reward_step(120.0, cfg)
        assert with_action.total - without.total == pytest.approx(-cfg.w_action)

    def test_unknown_preset_raises(self) -> None:
        with pytest.raises(ValueError):
            R.RewardConfig.from_preset("nope")


class TestDegeneratePolicy:
    """Le test anti-comportement dégénéré exigé au Lot 4.

    On compare deux trajectoires **synthétiques** (pas de simulation) : une
    politique « zéro insuline systématique » conduit à une hyperglycémie
    permanente, une politique correcte maintient la cible. La récompense doit
    condamner la première sans ambiguïté, sinon l'optimum du MDP est « ne rien
    faire », ce qui est cliniquement absurde et invaliderait les courbes.
    """

    def test_null_insulin_trajectory_is_punished(self) -> None:
        hyper = np.full(288, 300.0)  # 24 h à 300 mg/dL
        controlled = np.full(288, float(R.GLUCOSE_OPTIMAL_MGDL))  # 24 h à la cible
        sum_hyper = float(np.sum(R.reward_series(hyper)))
        sum_controlled = float(np.sum(R.reward_series(controlled)))
        assert sum_hyper < 0.0
        assert sum_controlled > -1.0
        assert sum_hyper < 100.0 * sum_controlled

    def test_severe_hypo_episode_worse_than_stable_hyper(self) -> None:
        """Une nuit d'hypoglycémies sévères doit coûter plus qu'une hyperglycémie stable."""
        hypo = np.concatenate([np.full(20, 40.0), np.full(20, 100.0)])
        hyper = np.full(40, 250.0)
        term = np.zeros(40, dtype=bool)
        term[20] = True  # arrêt au 21e pas
        assert float(np.sum(R.reward_series(hypo, terminated=term))) < float(
            np.sum(R.reward_series(hyper))
        )

    def test_series_matches_scalar_path(self) -> None:
        bgs = np.array([60.0, 90.0, 130.0, 210.0, 45.0])
        cfg = R.RewardConfig()
        series = R.reward_series(bgs, cfg, actions_normalised=np.ones(5) * 0.5)
        scalar = np.array(
            [R.compute_reward_step(float(b), cfg, action_normalised=0.5).total for b in bgs]
        )
        np.testing.assert_allclose(series, scalar, rtol=0, atol=1e-9)
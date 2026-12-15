"""Tests d'interface du wrapper Gymnasium (Lot 1).

Ces tests utilisent le backend ``MOCK`` : ils valident la **plomberie**
(espaces, reproductibilitÃ©, terminaison, conversion d'action), pas la
physiologie. Les tests sur les 30 patients ``simglucose`` vivent dans
``tests/integration/`` et sont marquÃ©s ``slow``.

Ils sont ignorÃ©s proprement si ``gymnasium`` n'est pas installÃ©.
"""

from __future__ import annotations

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium", reason="wrapper Gymnasium : installer requirements.txt")

from src.env.observation import ObservationSpec  # noqa: E402
from src.env.simglucose_wrapper import (  # noqa: E402
    ActionMode,
    BackendKind,
    BackendStep,
    EnvConfig,
    MockBackend,
    T1DSimEnv,
)
from src.mdp.meals import NOMINAL_DAY, MealSchedule  # noqa: E402


def make_env(**overrides) -> T1DSimEnv:
    cfg = EnvConfig(backend=BackendKind.MOCK, **overrides)
    return T1DSimEnv(cfg)


class _FixedBackend:
    """Backend de test : renvoie une glycÃ©mie constante, pour tester la terminaison."""

    def __init__(self, cgm: float) -> None:
        self.cgm = float(cgm)
        self.closed = False

    def reset(self, *, seed: int, patient_name: str, schedule: MealSchedule, start_time_min: float) -> BackendStep:
        del seed, patient_name, schedule, start_time_min
        return BackendStep(cgm_mgdl=self.cgm, true_bg_mgdl=self.cgm)

    def step(self, dose_u: float) -> BackendStep:
        del dose_u
        return BackendStep(cgm_mgdl=self.cgm, true_bg_mgdl=self.cgm)

    def close(self) -> None:
        self.closed = True


class TestSpaces:
    def test_observation_space(self) -> None:
        env = make_env()
        assert env.observation_space.shape == (21,)
        assert env.observation_space.dtype == np.float32

    def test_direct_action_space(self) -> None:
        env = make_env(action_mode=ActionMode.DIRECT, max_dose_per_step_u=3.0)
        assert env.action_space.shape == (1,)
        assert float(env.action_space.low[0]) == 0.0
        assert float(env.action_space.high[0]) == 3.0

    def test_residual_action_space_is_centered(self) -> None:
        env = make_env(action_mode=ActionMode.RESIDUAL, residual_scale_u=0.5)
        assert float(env.action_space.low[0]) == pytest.approx(-0.5)
        assert float(env.action_space.high[0]) == pytest.approx(0.5)


class TestResetStep:
    def test_reset_returns_obs_and_info(self) -> None:
        env = make_env()
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert info["cgm_mgdl"] > 0
        assert info["step"] == 0

    def test_step_returns_gymnasium_five_tuple(self) -> None:
        env = make_env()
        env.reset(seed=0)
        out = env.step(np.array([0.05], dtype=np.float32))
        assert len(out) == 5
        obs, reward, terminated, truncated, info = out
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        assert "iob_u" in info and "dose_u" in info and "reward_terms" in info

    def test_action_is_measured_in_units_per_step(self) -> None:
        env = make_env()
        env.reset(seed=0)
        _, _, _, _, info = env.step(np.array([0.42], dtype=np.float32))
        assert info["dose_u"] == pytest.approx(0.42)

    def test_action_above_space_is_clipped_and_flagged(self) -> None:
        env = make_env(max_dose_per_step_u=3.0)
        env.reset(seed=0)
        _, _, _, _, info = env.step(np.array([100.0], dtype=np.float32))
        assert info["dose_u"] == pytest.approx(3.0)
        assert info["action_clipped"] is True

    def test_residual_mode_offsets_reference_basal(self) -> None:
        env = make_env(action_mode=ActionMode.RESIDUAL, reference_basal_u_per_h=1.2)
        env.reset(seed=0)
        _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        # 1.2 U/h * (5/60) h = 0.1 U
        assert info["dose_u"] == pytest.approx(0.12, abs=1e-6)

    def test_dose_never_negative_even_in_residual_mode(self) -> None:
        env = make_env(action_mode=ActionMode.RESIDUAL, reference_basal_u_per_h=0.0, residual_scale_u=0.5)
        env.reset(seed=0)
        _, _, _, _, info = env.step(np.array([-0.5], dtype=np.float32))
        assert info["dose_u"] == 0.0

    def test_iob_grows_with_doses(self) -> None:
        env = make_env()
        env.reset(seed=0)
        _, _, _, _, info0 = env.step(np.array([0.5], dtype=np.float32))
        _, _, _, _, info1 = env.step(np.array([0.5], dtype=np.float32))
        assert info0["iob_u"] > 0.0
        assert info1["iob_u"] > info0["iob_u"]


class TestReproducibility:
    def test_same_seed_same_trajectory(self) -> None:
        """MÃªme graine + mÃªme suite d'actions => observations bit Ã  bit identiques."""
        actions = [0.10 * k for k in range(20)]
        trajectories = []
        for env in (make_env(), make_env()):
            env.reset(seed=123)
            obs_seq = []
            for a in actions:
                obs, _, done, truncated, _ = env.step(np.array([a], dtype=np.float32))
                obs_seq.append(obs)
                if done or truncated:
                    break
            env.close()
            trajectories.append(obs_seq)
        assert len(trajectories[0]) == len(trajectories[1])
        for a, b in zip(*trajectories):
            np.testing.assert_array_equal(a, b)

    def test_different_seed_changes_noise(self) -> None:
        env_a, env_b = make_env(), make_env()
        obs_a, _ = env_a.reset(seed=1)
        obs_b, _ = env_b.reset(seed=2)
        assert not np.array_equal(obs_a, obs_b)


class TestTermination:
    def test_hyperglycaemia_triggers_termination_with_penalty(self) -> None:
        env = T1DSimEnv(EnvConfig(backend=BackendKind.MOCK, terminate_hyper_mgdl=400.0), backend=_FixedBackend(500.0))
        env.reset(seed=0)
        _, reward, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
        assert terminated is True
        assert truncated is False
        assert info["terminated_reason"] == "severe_hyper"
        assert info["reward_terms"].termination_penalty == pytest.approx(-100.0)
        assert reward < -100.0

    def test_severe_hypo_triggers_termination(self) -> None:
        env = T1DSimEnv(EnvConfig(backend=BackendKind.MOCK, terminate_hypo_mgdl=40.0), backend=_FixedBackend(35.0))
        env.reset(seed=0)
        _, reward, terminated, _, info = env.step(np.array([0.0], dtype=np.float32))
        assert terminated is True
        assert info["terminated_reason"] == "severe_hypo"
        assert reward <= -100.0

    def test_time_limit_truncates_without_penalty(self) -> None:
        env = make_env(episode_days=10.0 / 1440.0)  # horizon = 2 pas de 5 min
        env.reset(seed=0)
        _, _, terminated, truncated, _ = env.step(np.array([0.0], dtype=np.float32))
        assert (terminated, truncated) == (False, False)
        _, reward, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
        assert truncated is True and terminated is False
        assert info["reward_terms"].termination_penalty == 0.0
        assert reward > -5.0  # seule l'hyperglycÃ©mie naissante pÃ¨se

    def test_close_is_idempotent(self) -> None:
        backend = _FixedBackend(120.0)
        env = T1DSimEnv(EnvConfig(backend=BackendKind.MOCK), backend=backend)
        env.reset(seed=0)
        env.close()
        env.close()
        assert backend.closed


class TestConfigValidation:
    def test_control_step_must_be_multiple_of_backend_step(self) -> None:
        with pytest.raises(ValueError):
            EnvConfig(control_step_min=5.0, backend_step_min=2.0)

    def test_observation_step_must_match_control_step(self) -> None:
        """Un pas d'observation diffÃ©rent du pas de contrÃ´le fausse les unitÃ©s de pente."""
        with pytest.raises(ValueError):
            EnvConfig(control_step_min=5.0, observation=ObservationSpec(sample_time_min=1.0))

    def test_horizon_steps(self) -> None:
        assert make_env(episode_days=1.0).config.horizon_steps == 240
        assert make_env(episode_days=3.0).config.horizon_steps == 720


class TestMockBackendSanity:
    """Le backend jouet doit rester dÃ©terministe et rÃ©actif Ã  l'insuline.

    Ces tests protÃ¨gent la plomberie : si le mock devenait insensible aux
    actions, les tests de reproductibilitÃ© passeraient encore mais ne
    testeraient plus rien.
    """

    def test_insulin_lowers_glucose(self) -> None:
        low_dose, high_dose = MockBackend(), MockBackend()
        low_dose.reset(seed=0, patient_name="x", schedule=NOMINAL_DAY, start_time_min=0.0)
        high_dose.reset(seed=0, patient_name="x", schedule=NOMINAL_DAY, start_time_min=0.0)
        for _ in range(12):
            low_dose.step(0.1)
            high_dose.step(2.0)
        assert high_dose._bg < low_dose._bg  # noqa: SLF001 - test interne assumÃ©

    def test_meals_raise_glucose(self) -> None:
        backend = MockBackend()
        backend.reset(seed=0, patient_name="x", schedule=NOMINAL_DAY, start_time_min=400.0)
        for _ in range(30):
            backend.step(0.1)  # 150 min : traverse le petit-dÃ©jeuner de 07:00
        assert backend._bg > backend.params.glucose_basal_mgdl  # noqa: SLF001
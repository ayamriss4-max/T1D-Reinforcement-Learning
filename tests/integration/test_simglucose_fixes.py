"""Tests d integration simglucose : debit en U/h et repas sur grille de 3 min."""
from __future__ import annotations
import numpy as np
import pytest
pytest.importorskip("simglucose", reason="necessite simglucose")
from src.env.config import BackendKind, EnvConfig
from src.env.observation import ObservationSpec
from src.env.simglucose_wrapper import T1DSimEnv
from src.mdp.meals import MealEvent, MealSchedule

@pytest.mark.slow
def test_hour_rate_scaling_lowers_bg_vs_zero() -> None:
    empty = MealSchedule(events=(MealEvent(0.0, 0.0, announced=False, label="none"),))
    cfg = EnvConfig(backend=BackendKind.SIMGLUCOSE, patient_name="adult#001", control_step_min=6.0, backend_step_min=3.0, episode_days=0.25)
    env0 = T1DSimEnv(cfg)
    env1 = T1DSimEnv(cfg)
    try:
        env0.reset(seed=42, options={"schedule": empty})
        env1.reset(seed=42, options={"schedule": empty})
        bg0, bg1 = [], []
        for _ in range(30):
            _, _, d0, t0, i0 = env0.step(np.array([0.0], dtype=np.float32))
            _, _, d1, t1, i1 = env1.step(np.array([0.5], dtype=np.float32))
            bg0.append(float(i0["cgm_mgdl"]))
            bg1.append(float(i1["cgm_mgdl"]))
            if d0 or t0 or d1 or t1:
                break
        assert np.mean(bg1) < np.mean(bg0)
    finally:
        env0.close()
        env1.close()

@pytest.mark.slow
def test_scheduled_meal_raises_cgm_on_3min_grid() -> None:
    sched = MealSchedule(events=(MealEvent(0.0, 0.0, announced=False, label="init"), MealEvent(18.0, 80.0, announced=True, label="test_meal")))
    cfg = EnvConfig(backend=BackendKind.SIMGLUCOSE, patient_name="adult#001", control_step_min=3.0, backend_step_min=3.0, episode_days=0.1, observation=ObservationSpec(sample_time_min=3.0))
    env = T1DSimEnv(cfg)
    try:
        _, info0 = env.reset(seed=10, options={"schedule": sched})
        cgm_vals = [float(info0["cgm_mgdl"])]
        for _ in range(35):
            _, _, done, trunc, info = env.step(np.array([0.0], dtype=np.float32))
            cgm_vals.append(float(info["cgm_mgdl"]))
            if done or trunc:
                break
        assert max(cgm_vals[6:]) > cgm_vals[0] + 5.0
    finally:
        env.close()

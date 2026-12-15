"""Test d'intégration : agent aléatoire sur les 30 patients ``simglucose`` (Lot 1).

Ce test est le seul du dépôt qui touche le vrai simulateur. Il est :
- ignoré si ``simglucose`` n'est pas installé (``importorskip``) ;
- marqué ``slow`` : 30 patients x 1 jour, à lancer explicitement
  ``pytest -m slow tests/integration`` et non dans la boucle de développement.

Il ne mesure **aucune** performance : il vérifie que le contrat d'interface
tient sur les trois cohortes (dimensions, bornes, absence de NaN, terminaison).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("simglucose", reason="test d'intégration : nécessite simglucose")

from src.env.simglucose_wrapper import BackendKind, EnvConfig, T1DSimEnv

SPLIT = json.loads((Path(__file__).resolve().parents[2] / "configs" / "split_patients.json").read_text(encoding="utf-8"))
ALL_PATIENTS = SPLIT["train"] + SPLIT["test_unseen"]


@pytest.mark.slow
@pytest.mark.parametrize("patient_name", ALL_PATIENTS)
def test_random_agent_stays_inside_the_interface(patient_name: str) -> None:
    """Un agent uniforme ne doit jamais casser le wrapper, quelle que soit la cohorte."""
    env = T1DSimEnv(EnvConfig(backend=BackendKind.SIMGLUCOSE, patient_name=patient_name, episode_days=1.0))
    try:
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs), patient_name
        assert np.all(np.isfinite(obs))
        rng = np.random.default_rng(0)
        n_steps = 0
        while n_steps < 288:
            action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs), patient_name
            assert np.all(np.isfinite(obs)), patient_name
            assert np.isfinite(reward), patient_name
            n_steps += 1
            if terminated or truncated:
                break
        assert n_steps > 0
    finally:
        env.close()


@pytest.mark.slow
def test_zero_insulin_causes_hyperglycaemia() -> None:
    """Sanity-check physiologique : sans insuline, la glycémie doit monter.

    Si ce test échoue, le sens de l'action (ou son unité) est probablement
    inversé : c'est le premier piège d'intégration de ``simglucose``.
    """
    env = T1DSimEnv(EnvConfig(backend=BackendKind.SIMGLUCOSE, patient_name="adult#001", episode_days=0.5))
    try:
        env.reset(seed=0)
        for _ in range(int(0.5 * 1440 / env.config.control_step_min) - 1):
            _, _, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
            if terminated or truncated:
                break
        final = info.get("bg_mgdl") or info["cgm_mgdl"]
        assert final > 180.0
    finally:
        env.close()
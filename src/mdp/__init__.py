"""Spécification du Markov Decision Process (Lot 4).

Modules :

- ``risk_and_reward`` : indice de risque de Magni, LBGI/HBGI, fonction de récompense.
- ``iob``             : estimation d'insuline active (feature d'observation).
- ``meals``           : calendrier des repas (scénarios du Lot 2, ablation d'annonce).
"""

from __future__ import annotations

from src.mdp.iob import IOBConfig, IOBTracker, DecayModel
from src.mdp.meals import MealEvent, MealSchedule, MealInfoMode, meal_features
from src.mdp.risk_and_reward import (
    GLUCOSE_OPTIMAL_MGDL,
    RewardBreakdown,
    RewardConfig,
    RewardPreset,
    compute_reward_step,
    hbgi,
    lbgi,
    magni_f,
    magni_risk,
    reward_series,
)

__all__ = [
    "IOBConfig",
    "IOBTracker",
    "DecayModel",
    "MealEvent",
    "MealSchedule",
    "MealInfoMode",
    "meal_features",
    "GLUCOSE_OPTIMAL_MGDL",
    "RewardBreakdown",
    "RewardConfig",
    "RewardPreset",
    "compute_reward_step",
    "reward_series",
    "lbgi",
    "hbgi",
    "magni_f",
    "magni_risk",
]
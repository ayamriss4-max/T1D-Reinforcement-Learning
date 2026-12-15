"""Configuration de l'environnement (Lot 1 / Lot 4) — importable **sans** ``gymnasium``.

Séparé de :mod:`src.env.simglucose_wrapper` pour une raison de couche : les
configurations doivent pouvoir être lues, exportées et vérifiées (scripts de
figement, contrôles d'intégration continue, rapports) sur une machine où
``gymnasium`` n'est pas installé. Le wrapper, lui, est un ``gymnasium.Env`` et
ne peut pas se passer de cette dépendance.

Ce module ne contient aucune donnée de simulation : uniquement la description
du protocole expérimental, figée et partagée par les trois membres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

import numpy as np

from src.env.observation import ObservationSpec
from src.mdp.iob import IOBConfig
from src.mdp.meals import MealInfoMode
from src.mdp.risk_and_reward import RewardConfig

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class BackendKind(str, Enum):
    """Quel backend produit les glycémies.

    - ``SIMGLUCOSE`` : vrai simulateur Hovorka — seul valable pour un résultat
      publié dans le rapport ;
    - ``MOCK`` : modèle jouet déterministe, pour tester la **plomberie**
      (espaces, terminaison, reproductibilité) sans simulateur installé. Ses
      sorties ne doivent jamais apparaître dans un tableau du rapport.
    """

    SIMGLUCOSE = "simglucose"
    MOCK = "mock"


class ActionMode(str, Enum):
    """Paramétrage de l'espace d'action (Lot 4 / ablation Lot 6)."""

    DIRECT = "direct"
    RESIDUAL = "residual"


class RewardBasis(str, Enum):
    """Signal sur lequel la récompense et la terminaison sont évaluées."""

    CGM = "cgm"
    TRUE_BG = "true_bg"


@dataclass(frozen=True)
class EnvConfig:
    """Paramètres de l'environnement. Tous sont exportés dans les artefacts.

    Les valeurs par défaut sont des **hypothèses** : elles doivent être figées
    dans ``configs/env.json`` avant la première campagne, puis jamais modifiées
    sans redémarrer toutes les expériences (sinon les courbes d'apprentissage
    ne sont plus comparables).
    """

    # --- patient / simulation ---
    backend: BackendKind = BackendKind.SIMGLUCOSE
    patient_name: str = "adult#001"
    control_step_min: float = 6.0
    backend_step_min: float = 3.0
    episode_days: float = 1.0
    start_time_min: float = 0.0
    seed: int = 20240101

    # --- action ---
    action_mode: ActionMode = ActionMode.DIRECT
    max_dose_per_step_u: float = 3.0
    residual_scale_u: float = 0.5
    reference_basal_u_per_h: float = 1.0
    backend_action_units: str = "units_per_hour"  # "units_per_hour" | "units_per_step" | "units_per_min"

    # --- état ---
    observation: ObservationSpec = field(default_factory=ObservationSpec)
    meal_info: MealInfoMode = MealInfoMode.ANNOUNCED_ONLY
    iob: IOBConfig = field(default_factory=IOBConfig)

    # --- terminaison / récompense ---
    reward_basis: RewardBasis = RewardBasis.CGM
    terminate_hypo_mgdl: float = 40.0
    terminate_hyper_mgdl: float = 600.0
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        if self.control_step_min <= 0.0 or self.backend_step_min <= 0.0:
            raise ValueError("Les pas de temps doivent être strictement positifs.")
        ratio = self.control_step_min / self.backend_step_min
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(
                f"control_step_min ({self.control_step_min}) doit être un multiple "
                f"de backend_step_min ({self.backend_step_min})."
            )
        if self.episode_days <= 0.0:
            raise ValueError("episode_days doit être strictement positif.")
        if self.max_dose_per_step_u <= 0.0:
            raise ValueError("max_dose_per_step_u doit être strictement positif.")
        if self.observation.sample_time_min != self.control_step_min:
            raise ValueError(
                "observation.sample_time_min doit être égal à control_step_min : "
                "sinon la pente de CGM est mal normalisée (unités incohérentes)."
            )
        if self.terminate_hypo_mgdl >= self.terminate_hyper_mgdl:
            raise ValueError("Le seuil d'arrêt bas doit être inférieur au seuil haut.")
        if self.backend_action_units not in ("units_per_hour", "units_per_step", "units_per_min"):
            raise ValueError(f"backend_action_units inconnu : {self.backend_action_units!r}")

    # -- dérivés ------------------------------------------------------------
    @property
    def horizon_steps(self) -> int:
        """Nombre de pas de contrôle dans un épisode."""
        return int(round(self.episode_days * 1440.0 / self.control_step_min))

    @property
    def n_substeps(self) -> int:
        """Sous-pas de simulateur par pas de contrôle."""
        return int(round(self.control_step_min / self.backend_step_min))

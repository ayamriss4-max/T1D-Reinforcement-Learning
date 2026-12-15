"""Contrôleur Basal-Bolus (Lot 3) — la référence « ce que fait un patient standard ».

Principe
--------
Trois composantes, additionnées à chaque pas de contrôle :

1. **basale** : débit continu ``basal_u_per_h × dt/60``, couvre le besoin de fond ;
2. **bolus repas** : ``glucides / ICR``, déclenché sur annonce, réparti sur
   ``bolus_duration_min`` (un bolus de 7 U ne peut pas sortir en un seul pas de
   5 min sans heurter la borne d'action de 3 U/pas — et une pompe réelle étale
   de toute façon l'injection) ;
3. **correction** : ``max(0, (BG − cible)/ISF − IOB)``, répartie sur
   ``correction_duration_min``. La soustraction de l'IOB évite le sur-dosage en
   cascade : la correction déjà délivrée mais pas encore active n'est pas
   redemandée à chaque pas.

Ce que ce contrôleur **n'est pas**
----------------------------------
Ce n'est pas un algorithme de référence clinique, ni une recommandation de
posologie. Les paramètres ICR/ISF sont des **hypothèses par cohorte**
(``configs/controllers.json``) et doivent être réglés sur l'ensemble
d'entraînement, jamais sur les patients de test.

Il ne compense pas non plus l'activité physique, la maladie, ni les erreurs de
comptage : c'est précisément ce que l'on attend des agents RL en comparaison.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque

import numpy as np


@dataclass(frozen=True)
class BasalBolusParams:
    """Paramètres du contrôleur Basal-Bolus (par patient ou par cohorte).

    Unités : ``basal_u_per_h`` en U/h, ``icr`` en g par U, ``isf`` en mg/dL par U.
    """

    basal_u_per_h: float = 1.0
    icr_g_per_u: float = 10.0
    isf_mgdl_per_u: float = 50.0
    target_mgdl: float = 110.0
    hypo_guard_mgdl: float = 90.0
    bolus_duration_min: float = 30.0
    correction_duration_min: float = 30.0
    max_dose_u_per_step: float = 3.0

    def __post_init__(self) -> None:
        for field_name in ("basal_u_per_h", "icr_g_per_u", "isf_mgdl_per_u"):
            if float(getattr(self, field_name)) <= 0.0:
                raise ValueError(f"{field_name} doit être strictement positif.")
        if not (0.0 < self.hypo_guard_mgdl <= self.target_mgdl):
            raise ValueError("Il faut 0 < seuil de garde hypoglycémique <= cible.")
        if self.bolus_duration_min <= 0.0 or self.correction_duration_min <= 0.0:
            raise ValueError("Les durées de répartition doivent être positives.")
        if self.max_dose_u_per_step <= 0.0:
            raise ValueError("max_dose_u_per_step doit être positif.")


class BasalBolusController:
    """Basal-Bolus avec bolus étalé et correction compensée par l'IOB."""

    name = "basal_bolus"

    def __init__(self, params: BasalBolusParams | None = None) -> None:
        self.params = params or BasalBolusParams()
        self._queue: Deque[float] = deque()
        self.reset()

    # -- cycle de vie -------------------------------------------------------
    def reset(self) -> None:
        """Vide la file de bolus en attente (début d'épisode)."""
        self._queue.clear()

    # -- décision -----------------------------------------------------------
    def dose(
        self,
        cgm_mgdl: float,
        *,
        carbs_g: float = 0.0,
        dt_min: float = 5.0,
        iob_u: float = 0.0,
    ) -> float:
        """Dose du pas courant, en U (voir la docstring du module)."""
        p = self.params
        if carbs_g < 0.0:
            raise ValueError("Glucides annoncés négatifs : incohérence d'entrée.")
        if dt_min <= 0.0:
            raise ValueError("dt_min doit être strictement positif.")
        if not np.isfinite(cgm_mgdl):
            raise ValueError("CGM non finie.")

        # 1) Bolus repas réparti sur la durée d'injection.
        if carbs_g > 0.0:
            bolus_u = carbs_g / p.icr_g_per_u
            n_steps = max(1, int(round(p.bolus_duration_min / dt_min)))
            for _ in range(n_steps):
                self._queue.append(bolus_u / n_steps)

        # 2) Basale continue.
        basal_u = p.basal_u_per_h * (dt_min / 60.0)

        # 3) Part de bolus échue à ce pas.
        pending_u = self._queue.popleft() if self._queue else 0.0

        # 4) Correction, uniquement au-dessus du seuil de garde et après déduction de l'IOB.
        correction_u = 0.0
        if cgm_mgdl > p.hypo_guard_mgdl:
            deficit_u = (cgm_mgdl - p.target_mgdl) / p.isf_mgdl_per_u - max(iob_u, 0.0)
            if deficit_u > 0.0:
                n_corr = max(1, int(round(p.correction_duration_min / dt_min)))
                correction_u = deficit_u / n_corr

        return float(np.clip(basal_u + pending_u + correction_u, 0.0, p.max_dose_u_per_step))

    # -- lecture ------------------------------------------------------------
    @property
    def pending_u(self) -> float:
        """Insuline encore en file (bolus annoncés, pas encore délivrés)."""
        return float(sum(self._queue))

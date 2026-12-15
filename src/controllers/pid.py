"""Contrôleur PID de référence avec anti-emballement intégral (Lot 3).

Forme
-----
``u_t = clip(ff + Kp·e_t + Ki·Σe + Kd·(e_t − e_{t−1}), 0, u_max)``
avec ``e_t = CGM_t − cible`` et ``ff`` une avance de phase basale optionnelle.

Trois précautions, chacune testée
---------------------------------
1. **Anti-emballement (*anti-windup*) conditionnel** : l'intégrale n'accumule
   que si la sortie n'est pas déjà saturée dans le sens de l'erreur. Sans cela,
   après une hyperglycémie prolongée, l'intégrale chargerait pendant des heures
   et provoquerait une hypoglycémie sévère à la redescente — c'est *le* défaut
   classique du PID en boucle fermée glycémique.
2. **Bornage explicite du terme intégral** (``integral_limit_u``), redondant avec
   le précédent : deux garde-fous valent mieux qu'un.
3. **Saturation de sortie** sur ``[0, u_max]`` : une pompe ne retire pas
   d'insuline, et la borne haute doit rester compatible avec l'espace d'action
   du wrapper (sinon le shield et le contrôleur ne parlent pas le même langage).

Réglage
-------
Les gains par cohorte vivent dans ``configs/controllers.json``. Ce sont des
**valeurs de départ non réglées** : le Lot 3 impose de les régler sur les seuls
patients d'entraînement, et de les geler avant le premier appel aux patients
non vus (sinon la comparaison avec les agents RL est biaisée en faveur de la
baseline).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PIDParams:
    """Gains et limites du PID.

    ``kp`` en U par mg/dL, ``ki`` en U par (mg/dL · pas), ``kd`` en U par
    (mg/dL · pas) — l'unité du terme dérivé dépend du pas, d'où l'interdiction
    de changer ``control_step_min`` sans re-régler.
    """

    kp: float = 0.003
    ki: float = 0.0002
    kd: float = 0.02
    target_mgdl: float = 115.0
    integral_limit_u: float = 0.5
    max_dose_u_per_step: float = 3.0
    basal_feedforward_u_per_h: float = 0.0

    def __post_init__(self) -> None:
        if self.kp < 0.0 or self.ki < 0.0 or self.kd < 0.0:
            raise ValueError("Les gains du PID doivent être positifs ou nuls.")
        if self.kp == 0.0 and self.ki == 0.0 and self.kd == 0.0:
            raise ValueError("Tous les gains sont nuls : le contrôleur ne ferait rien.")
        if self.integral_limit_u <= 0.0:
            raise ValueError("integral_limit_u doit être strictement positif.")
        if self.max_dose_u_per_step <= 0.0:
            raise ValueError("max_dose_u_per_step doit être strictement positif.")
        if self.basal_feedforward_u_per_h < 0.0:
            raise ValueError("L'avance de phase basale ne peut pas être négative.")


class PIDController:
    """PID à sortie bornée, avec anti-emballement conditionnel."""

    name = "pid"

    def __init__(self, params: PIDParams | None = None) -> None:
        self.params = params or PIDParams()
        self._integral_mgdl = 0.0  # somme des erreurs, en mg/dL
        self._previous_error: float | None = None
        self.reset()

    # -- cycle de vie -------------------------------------------------------
    def reset(self) -> None:
        self._integral_mgdl = 0.0
        self._previous_error = None

    # -- décision -----------------------------------------------------------
    def dose(
        self,
        cgm_mgdl: float,
        *,
        carbs_g: float = 0.0,
        dt_min: float = 5.0,
        iob_u: float = 0.0,
    ) -> float:
        """Dose du pas courant (U). ``carbs_g`` et ``iob_u`` sont ignorés par le PID.

        Ils figurent dans la signature pour respecter le contrat commun : un PID
        « aveugle aux repas » est justement la baseline que l'on veut comparer à
        un contrôleur qui les voit.
        """
        del carbs_g, iob_u
        p = self.params
        if not np.isfinite(cgm_mgdl):
            raise ValueError("CGM non finie.")
        if dt_min <= 0.0:
            raise ValueError("dt_min doit être strictement positif.")

        error = float(cgm_mgdl) - p.target_mgdl
        proportional = p.kp * error

        # Terme dérivé : première différence, nulle au premier pas (pas de saut artificiel).
        if self._previous_error is None:
            derivative = 0.0
        else:
            derivative = p.kd * (error - self._previous_error)

        integral_candidate = self._integral_mgdl + error
        integral_term = float(np.clip(p.ki * integral_candidate, -p.integral_limit_u, p.integral_limit_u))

        feedforward = p.basal_feedforward_u_per_h * (dt_min / 60.0)
        raw = feedforward + proportional + integral_term + derivative

        # Anti-emballement : on n'accumule pas si la sortie bute déjà dans le sens de l'erreur.
        saturated_high = raw >= p.max_dose_u_per_step and error > 0.0
        saturated_low = raw <= 0.0 and error < 0.0
        if not (saturated_high or saturated_low):
            self._integral_mgdl = integral_candidate

        self._previous_error = error
        return float(np.clip(raw, 0.0, p.max_dose_u_per_step))

    # -- lecture ------------------------------------------------------------
    @property
    def integral_u(self) -> float:
        """Terme intégral courant, en U (borné par ``integral_limit_u``)."""
        return float(np.clip(self.params.ki * self._integral_mgdl, -self.params.integral_limit_u, self.params.integral_limit_u))

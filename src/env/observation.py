"""Construction normalisée de l'observation du MDP (Lot 4).

Ce module est volontairement **sans dépendance à Gymnasium ni à simglucose** :
l'encodage de l'état est la partie la plus retouchée d'un projet de ce type
(Lots 4 et 6), donc elle doit être testable et rejouable isolément.

Format de l'observation, bloc par bloc, dans l'ordre ``OBS_SECTIONS`` :

===== ================== ====================================================
Bloc  Dimensions       Normalisation
===== ================== ====================================================
cgm   ``k_cgm``        ``(BG - cgm_center) / cgm_scale``, écrêté à ±3
slope 1                ``d(BG)/dt`` en mg/dL/min, divisé par 2, écrêté à ±3
iob   1                ``IOB / 10 U``, écrêté à 3, borné à 0 (pas d'IOB négatif)
meal  4                cf. :func:`src.mdp.meals.meal_features`
tod   2                ``sin`` / ``cos`` de l'heure de la journée (période 1440 min)
act   1                dernière dose exécutée, divisée par la dose maximale
===== ================== ====================================================

Total : ``k_cgm + 1 + 1 + 4 + 2 + 1`` = 21 avec ``k_cgm = 12``.

Choix explicités (à justifier dans le rapport, jamais « ajustés après test ») :

* **historique de 12 mesures = 1 h de CGM** : la tendance courte est ce qui
  permet de distinguer un repas d'un déréglement ;
* **l'heure du jour est encodée sin/cos** et non en valeur brute : l'heure est
  une variable circulaire (23:59 est proche de 00:00) ;
* **aucune valeur NaN** : l'absence d'information est encodée par 0, jamais par
  NaN ;
* **normalisation en bornes fixes** et non ``VecNormalize`` : les bornes sont
  explicites et auditables, ce qui évite les statistiques de normalisation qui
  diffèrent d'une graine à l'autre. ``VecNormalize`` reste utilisé **uniquement
  sur la récompense** (Lot 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

OBS_SECTIONS: Tuple[str, ...] = ("cgm", "slope", "iob", "meal", "tod", "act")
"""Ordre canonique des blocs de l'observation. Un changement est une rupture
d'interface : l'agent entraîné avant l'irréversible ne serait pas comparable à
celui entraîné après. À faire valider par les trois membres avant gel."""

MEAL_FEATURE_DIM: int = 4


@dataclass(frozen=True)
class ObservationSpec:
    """Paramètres d'encodage de l'observation.

    Toutes les constantes sont des **hypothèses de modélisation**. Elles sont
    figées ici (et exportées dans ``configs/mdp.json``) pour que les trois
    membres travaillent sur la même interface.
    """

    k_cgm: int = 12
    sample_time_min: float = 6.0
    cgm_center_mgdl: float = 140.0
    cgm_scale_mgdl: float = 60.0
    slope_scale_mgdl_per_min: float = 2.0
    iob_scale_u: float = 10.0
    carbs_scale_g: float = 100.0
    time_scale_min: float = 240.0
    meal_horizon_min: float = 180.0
    clip: float = 3.0

    def __post_init__(self) -> None:
        if self.k_cgm < 2:
            raise ValueError("k_cgm doit être >= 2 pour pouvoir calculer une tendance.")
        if self.sample_time_min <= 0.0:
            raise ValueError("sample_time_min doit être strictement positif.")
        if self.cgm_scale_mgdl <= 0.0 or self.slope_scale_mgdl_per_min <= 0.0:
            raise ValueError("Les échelles de normalisation doivent être positives.")
        if self.iob_scale_u <= 0.0 or self.carbs_scale_g <= 0.0:
            raise ValueError("Les échelles de normalisation doivent être positives.")
        if self.clip <= 0.0:
            raise ValueError("Le clip doit être strictement positif.")

    # -- métriques d'interface --------------------------------------------
    @property
    def dim(self) -> int:
        """Dimension totale de l'observation."""
        return self.k_cgm + 1 + 1 + MEAL_FEATURE_DIM + 2 + 1

    @property
    def slice_sizes(self) -> Tuple[int, ...]:
        """Tailles des blocs, dans l'ordre de :data:`OBS_SECTIONS`."""
        return (self.k_cgm, 1, 1, MEAL_FEATURE_DIM, 2, 1)

    def slices(self) -> List[Tuple[str, slice]]:
        """Découpe de l'observation en ``(nom_bloc, slice)`` pour le débogage."""
        out: List[Tuple[str, slice]] = []
        offset = 0
        for name, size in zip(OBS_SECTIONS, self.slice_sizes):
            out.append((name, slice(offset, offset + size)))
            offset += size
        return out

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Bornes ``(low, high)`` du ``Box`` d'observation, sous forme de tableaux.

        Utile pour ``observation_space.contains(obs)`` et pour détecter une
        normalisation dérivante au fil des pas.
        """
        low: List[float] = []
        high: List[float] = []
        low += [-self.clip] * self.k_cgm
        high += [self.clip] * self.k_cgm
        low += [-self.clip, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0]
        high += [self.clip, 3.0, self.clip, self.clip, 1.0, 1.0, 1.0, 1.0, 1.0]
        return (
            np.asarray(low, dtype=np.float32),
            np.asarray(high, dtype=np.float32),
        )


def normalized_cgm(history: np.ndarray, spec: ObservationSpec) -> np.ndarray:
    """Normalise la fenêtre de CGM : écrêtage puis centrage/réduction."""
    arr = np.asarray(history, dtype=np.float64).reshape(-1)
    if arr.size != spec.k_cgm:
        raise ValueError(f"Historique CGM de taille {arr.size}, attendu {spec.k_cgm}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("NaN/inf dans l'historique de CGM : signal non mesuré, à traiter.")
    out = (arr - spec.cgm_center_mgdl) / spec.cgm_scale_mgdl
    return np.clip(out, -spec.clip, spec.clip)


def cgm_slope(history: np.ndarray, sample_time_min: float) -> float:
    """Tendance de la CGM, en mg/dL **par minute**.

    Régression linéaire par moindres carrés sur les ``k_cgm`` points ; avec un
    espacement constant et centré, le coefficient directeur se calcule sans
    matrice ni inversion :

    ``slope_per_sample = sum((x - xbar) * (y - ybar)) / sum((x - xbar)^2)``

    Pour un historique constant (démarrage à froid) la pente vaut exactement 0,
    ce qui est l'encodage voulu. La pente est ensuite divisée par
    ``sample_time_min`` pour passer de « mg/dL par mesure » à « mg/dL par minute ».
    """
    arr = np.asarray(history, dtype=np.float64).reshape(-1)
    n = arr.size
    if n < 2:
        raise ValueError("Il faut au moins deux mesures pour calculer une tendance.")
    if sample_time_min <= 0.0:
        raise ValueError("sample_time_min doit être strictement positif.")
    x = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    centered = arr - arr.mean()
    denom = float(x @ x)
    if denom == 0.0:  # défensif : impossible avec n >= 2
        return 0.0
    return float((x @ centered) / denom) / float(sample_time_min)


def build_observation(
    cgm_history: np.ndarray,
    iob_u: float,
    meal_block: np.ndarray,
    time_min: float,
    last_action_norm: float,
    spec: ObservationSpec = ObservationSpec(),
) -> np.ndarray:
    """Assemble l'observation normalisée complète (``float32``, forme ``(dim,)``).

    Parameters
    ----------
    cgm_history
        Fenêtre des ``k_cgm`` dernières mesures, **dans l'ordre chronologique**
        (la plus ancienne en premier).
    iob_u
        IOB estimée en unités, au moment de l'observation.
    meal_block
        Vecteur ``(4,)`` de :func:`src.mdp.meals.meal_features`.
    time_min
        Heure absolue, en minutes depuis minuit.
    last_action_norm
        Dose exécutée au pas précédent, normalisée sur ``[0, 1]``.
    spec
        Spécification d'encodage (partagée par les trois membres).

    Returns
    -------
    np.ndarray
        ``float32``, borne par les bornes de :meth:`ObservationSpec.bounds`.

    Raises
    ------
    ValueError
        Si une entrée est non finie ou de mauvaise forme. Un NaN ne doit jamais
        atteindre l'agent : c'est le type d'erreur qui corrompt silencieusement
        une campagne d'entraînement.
    """
    cgm = normalized_cgm(cgm_history, spec)

    slope = cgm_slope(cgm_history, spec.sample_time_min)
    slope_norm = float(np.clip(slope / spec.slope_scale_mgdl_per_min, -spec.clip, spec.clip))

    iob = float(iob_u)
    if not np.isfinite(iob):
        raise ValueError(f"IOB non finie : {iob!r}")
    iob_norm = float(np.clip(iob / spec.iob_scale_u, 0.0, spec.clip))

    meals = np.asarray(meal_block, dtype=np.float64).reshape(-1)
    if meals.size != MEAL_FEATURE_DIM:
        raise ValueError(f"Bloc repas de taille {meals.size}, attendu {MEAL_FEATURE_DIM}.")
    if not np.all(np.isfinite(meals)):
        raise ValueError("NaN dans le bloc repas.")
    # Écrêtage défensif : le bloc doit rester dans le `Box` même si un scénario
    # perturbé annonce un repas hors échelle (erreur de comptage du Lot 2).
    meals = np.clip(meals, np.array([0.0, 0.0, 0.0, 0.0]), np.array([spec.clip, 1.0, spec.clip, 1.0]))

    angle = 2.0 * np.pi * (float(time_min) % 1440.0) / 1440.0
    tod = np.asarray([np.sin(angle), np.cos(angle)], dtype=np.float64)

    last_action = float(np.clip(last_action_norm, 0.0, 1.0))
    if not np.isfinite(last_action):
        raise ValueError(f"Dose normalisée non finie : {last_action_norm!r}")

    obs = np.concatenate([cgm, [slope_norm], [iob_norm], meals, tod, [last_action]])
    if obs.size != spec.dim:
        raise AssertionError(f"Dimension d'observation {obs.size} != {spec.dim}")
    if not np.all(np.isfinite(obs)):
        raise ValueError("NaN/inf dans l'observation assemblée.")
    return obs.astype(np.float32)
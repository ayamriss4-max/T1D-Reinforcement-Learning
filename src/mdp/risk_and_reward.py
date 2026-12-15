"""Indice de risque glycémique de Magni, indices LBGI / HBGI et fonction de récompense.

Toutes les grandeurs de ce module sont calculées sur des trajectoires générées
par ``simglucose``. **Rien ici n'a de portée thérapeutique** : c'est de
l'analyse de données *in silico* de patients virtuels.

Conventions
-----------
* glycémie : ``mg/dL`` ;
* temps    : ``minutes`` ;
* les entrées sont bornées à ``[GLUCOSE_CLIP_MIN_MGDL, GLUCOSE_CLIP_MAX_MGDL]``
  avant l'application du logarithme : ``log`` diverge pour ``BG -> 0`` et le
  modèle de Magni n'est calibré que dans la plage physiologique. Le clip de
  basse (10 mg/dL) est sous le seuil de terminaison (40 mg/dL) : aucune
  trajectoire valide n'est tronquée, on évite simplement une explosion
  numérique sur une donnée pathologique. À documenter dans le rapport.

Références
----------
* Magni E. et al. (2007), *Evaluating the efficacy of closed-loop glucose
  regulation via the control-variability grid analysis*, J Diabetes Sci Technol.
* Kovatchev B. et al. (2008), *Symmetrization of the blood glucose measurement
  scale for use in closed-loop systems*, J Diabetes Sci Technol.

Fichiers dépendants : aucun (module ``numpy`` pur), ce qui permet de le tester
sans ``gymnasium`` ni ``simglucose`` installés.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional, Union

import numpy as np

GlucoseLike = Union[float, np.ndarray]
"""Type accepté par les fonctions du module : scalaire ou tableau NumPy."""

# ---------------------------------------------------------------------------
# Constantes de la courbe de risque de Magni
# ---------------------------------------------------------------------------

GLUCOSE_CLIP_MIN_MGDL: float = 10.0
GLUCOSE_CLIP_MAX_MGDL: float = 600.0
MAGNI_A: float = 1.509
MAGNI_B: float = 1.084
MAGNI_C: float = 5.381
RISK_SCALE: float = 10.0

#: Glycémie qui annule ``magni_f`` et minimise donc le risque. On la déduit
#: analytiquement : ``log(BG)^1.084 = 5.381`` => ``BG = exp(5.381**(1/1.084))``.
#: Sert de valeur de cible implicite et de point de test unitaire.
GLUCOSE_OPTIMAL_MGDL: float = float(np.exp(MAGNI_C ** (1.0 / MAGNI_B)))


def _clip_glucose(bg: GlucoseLike) -> np.ndarray:
    """Ramène la glycémie dans la plage de calibration et renvoie un tableau float64."""
    arr = np.asarray(bg, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("La glycémie fournie est vide.")
    return np.clip(arr, GLUCOSE_CLIP_MIN_MGDL, GLUCOSE_CLIP_MAX_MGDL)


def _maybe_scalar(result: np.ndarray, reference: GlucoseLike) -> GlucoseLike:
    """Renvoie un ``float`` si l'entrée était scalaire, sinon le tableau."""
    return float(result) if np.ndim(reference) == 0 else result


# ---------------------------------------------------------------------------
# Indice de risque de Magni
# ---------------------------------------------------------------------------


def magni_f(bg: GlucoseLike) -> GlucoseLike:
    """Fonction de symétrisation de Magni : ``f(BG) = 1.509 * (log(BG)^1.084 - 5.381)``.

    ``f < 0`` côté hypoglycémie, ``f > 0`` côté hyperglycémie, ``f = 0`` en
    ``BG ~= 112.6 mg/dL``. La composante quadratique introduit une asymétrie
    clinique : à écart égal autour de la cible, l'hypoglycémie est plus coûteuse
    que l'hyperglycémie.
    """
    clipped = _clip_glucose(bg)
    out = MAGNI_A * (np.power(np.log(clipped), MAGNI_B) - MAGNI_C)
    return _maybe_scalar(out, bg)


def magni_risk(bg: GlucoseLike) -> GlucoseLike:
    """Risque instantané de Magni : ``risk(BG) = 10 * f(BG)^2`` (toujours positif)."""
    f = np.asarray(magni_f(bg), dtype=np.float64)
    out = RISK_SCALE * f * f
    return _maybe_scalar(out, bg)


def low_bg_risk(bg: GlucoseLike) -> GlucoseLike:
    """Composante *hypoglycémique* : ``10 * min(f, 0)^2`` (nulle au-dessus de la cible)."""
    f = np.asarray(magni_f(bg), dtype=np.float64)
    out = RISK_SCALE * np.minimum(f, 0.0) ** 2
    return _maybe_scalar(out, bg)


def high_bg_risk(bg: GlucoseLike) -> GlucoseLike:
    """Composante *hyperglycémique* : ``10 * max(f, 0)^2`` (nulle sous la cible)."""
    f = np.asarray(magni_f(bg), dtype=np.float64)
    out = RISK_SCALE * np.maximum(f, 0.0) ** 2
    return _maybe_scalar(out, bg)


def lbgi(bg_series: GlucoseLike) -> float:
    """Low Blood Glucose Index : moyenne de la composante hypoglycémique d'une série.

    Le LBGI est une moyenne temporelle : deux épisodes de même longueur avec
    la même glycémie minimale donnent le même LBGI, indépendamment du patient.
    """
    series = np.atleast_1d(np.asarray(bg_series, dtype=np.float64))
    if series.size == 0:
        raise ValueError("Série glycémique vide : LBGI non défini.")
    f = np.asarray(magni_f(series), dtype=np.float64)
    return float(np.mean(RISK_SCALE * np.minimum(f, 0.0) ** 2))


def hbgi(bg_series: GlucoseLike) -> float:
    """High Blood Glucose Index : moyenne de la composante hyperglycémique d'une série."""
    series = np.atleast_1d(np.asarray(bg_series, dtype=np.float64))
    if series.size == 0:
        raise ValueError("Série glycémique vide : HBGI non défini.")
    f = np.asarray(magni_f(series), dtype=np.float64)
    return float(np.mean(RISK_SCALE * np.maximum(f, 0.0) ** 2))


# ---------------------------------------------------------------------------
# Fonction de récompense
# ---------------------------------------------------------------------------


class RewardPreset(str, Enum):
    """Variantes de récompense exigées par le Lot 6 (ablations).

    - ``MAGNI``          : le réglage de référence du projet (risque de Magni + pénalités).
    - ``MAGNI_SMOOTH``   : même chose + régularisation sur la dose injectée
      (à comparer dans l'ablation « action directe vs résiduelle », le terme
      régularise un signal de dose déjà borné par le shield).
    """

    MAGNI = "magni"
    MAGNI_SMOOTH = "magni_smooth"


@dataclass(frozen=True)
class RewardConfig:
    """Poids et seuils de la récompense par pas de contrôle.

    Ordre de grandeur, pour donner une échelle unique au rapport :

    - ``risk(BG)`` vaut ~0.13 en 112 mg/dL, ~7.8 en 70 ou 180 mg/dL, ~36 en 40 mg/dL
      (valeurs à re-vérifier par exécution, cf. ``scripts``) ;
    - ``w_severe_hypo`` domine donc largement le risque sur un événement < 54 mg/dL ;
    - ``w_termination`` rend l'arrêt d'épisode sur hypoglycémie sévère toujours
      plus coûteux que de rester en hyperglycémie profonde pendant quelques pas.

    Ces poids sont des **hypothèses de modélisation**, à figer dans
    ``configs/reward.json`` avant toute comparaison d'agents, et à tester par
    l'ablation des récompenses.
    """

    w_risk: float = 1.0
    w_severe_hypo: float = 50.0
    w_mild_hypo: float = 0.0
    w_hyper: float = 0.0
    w_termination: float = 100.0
    w_action: float = 0.0
    severe_hypo_mgdl: float = 54.0
    mild_hypo_mgdl: float = 70.0
    hyper_mgdl: float = 250.0

    @classmethod
    def from_preset(cls, preset: RewardPreset | str = RewardPreset.MAGNI) -> "RewardConfig":
        """Fabrique une configuration à partir d'une variante nommée."""
        key = preset.value if isinstance(preset, RewardPreset) else str(preset)
        if key == RewardPreset.MAGNI.value:
            return cls()
        if key == RewardPreset.MAGNI_SMOOTH.value:
            return replace(cls(), w_action=0.01)
        raise ValueError(f"Variante de récompense inconnue : {key!r}")


DEFAULT_REWARD_CONFIG: RewardConfig = RewardConfig()


@dataclass(frozen=True)
class RewardBreakdown:
    """Décomposition transparente d'une récompense : à logger dans ``info``.

    Le champ ``total`` est la seule valeur vue par l'agent ; les autres servent
    à l'analyse de trajectoire et à l'ablation « les pénalités servent-elles ? ».
    """

    risk: float
    severe_hypo_penalty: float
    mild_hypo_penalty: float
    hyper_penalty: float
    termination_penalty: float
    action_penalty: float
    total: float

    @classmethod
    def assemble(cls, **terms: float) -> "RewardBreakdown":
        """Construit le ``total`` à partir des composantes nommées."""
        total = sum(terms.get(name, 0.0) for name in cls.__dataclass_fields__ if name != "total")
        return cls(total=total, **terms)


def compute_reward_step(
    bg_next_mgdl: float,
    cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
    *,
    action_normalised: Optional[float] = None,
    terminated: bool = False,
    truncated: bool = False,
) -> RewardBreakdown:
    """Récompense d'un pas de contrôle.

    Parameters
    ----------
    bg_next_mgdl
        Signal de contrôle du **prochain** état (CGM par défaut, cf.
        ``EnvConfig.reward_basis``) : le coût est appliqué à l'état obtenu après
        l'action, pas à l'état de départ.
    cfg
        Poids et seuils.
    action_normalised
        Dose exécutée ramenée à ``[0, 1]`` ; nécessaire seulement si
        ``cfg.w_action > 0``. Ignoré si ``None`` (pas de pénalité).
    terminated
        ``True`` si l'épisode s'est arrêté pour raison médicale : la pénalité de
        terminaison s'applique alors (hypoglycémie/hyperglycémie critique).
    truncated
        ``True`` si l'épisode s'est arrêté par la **limite de durée** : aucune
        pénalité, un horizon fini n'est pas une faute du contrôle.

    Returns
    -------
    RewardBreakdown
        Décomposition ; ``.total`` est la récompense à retourner à Gymnasium.

    Notes
    -----
    Le module ne pénalise jamais la terminaison tronquée : sans cette règle, un
    agent apprendrait à forcer l'arrêt pour accumuler des pénalités négatives
    plus tôt — ou, inversement, à les éviter. C'est un point de test unitaire.
    """
    bg = float(np.clip(float(bg_next_mgdl), GLUCOSE_CLIP_MIN_MGDL, GLUCOSE_CLIP_MAX_MGDL))

    risk_term = cfg.w_risk * float(magni_risk(bg))
    severe_hypo = cfg.w_severe_hypo if bg < cfg.severe_hypo_mgdl else 0.0
    mild_hypo = cfg.w_mild_hypo if cfg.mild_hypo_mgdl > cfg.severe_hypo_mgdl and bg < cfg.mild_hypo_mgdl else 0.0
    hyper = cfg.w_hyper if bg > cfg.hyper_mgdl else 0.0
    termination = cfg.w_termination if terminated else 0.0
    if action_normalised is not None and cfg.w_action > 0.0:
        action_term = cfg.w_action * float(np.clip(float(action_normalised), 0.0, 1.0)) ** 2
    else:
        action_term = 0.0
    if terminated and truncated:
        raise ValueError("Un pas ne peut pas être à la fois terminated et truncated.")

    return RewardBreakdown.assemble(
        risk=-risk_term,
        severe_hypo_penalty=-severe_hypo,
        mild_hypo_penalty=-mild_hypo,
        hyper_penalty=-hyper,
        termination_penalty=-termination,
        action_penalty=-action_term,
    )


def reward_series(
    bg_next_mgdl: GlucoseLike,
    cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
    *,
    actions_normalised: Optional[GlucoseLike] = None,
    terminated: Optional[GlucoseLike] = None,
    truncated: Optional[GlucoseLike] = None,
) -> np.ndarray:
    """Récompense vectorisée sur une trajectoire, pour l'évaluation hors ligne.

    Sert au tableau de récompense des scénarios perturbés (Lot 8) et aux
    contre-factuels « injecter zéro toujours » : on peut calculer la récompense
    d'une même trajectoire glycémique sous deux politiques sans re-simuler,
    **à condition** que la trajectoire glycémique elle-même ne change pas.

    Parameters
    ----------
    bg_next_mgdl
        Série ``(n,)`` des glycémies d'arrivée.
    actions_normalised
        Séries optionnelles des doses normalisées, de même forme.
    terminated, truncated
        Masques booléens optionnels de terminaison / troncature.

    Returns
    -------
    np.ndarray
        Récompenses ``(n,)``.
    """
    bgs = np.atleast_1d(np.asarray(bg_next_mgdl, dtype=np.float64))
    n = bgs.shape[0]

    def _expand(value: Optional[GlucoseLike], default: float) -> np.ndarray:
        if value is None:
            return np.full(n, default, dtype=np.float64)
        arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
        if arr.shape[0] != n:
            raise ValueError(f"Masque de longueur {arr.shape[0]} != {n} glycémies.")
        return arr

    term = _expand(terminated, 0.0).astype(bool)
    trunc = _expand(truncated, 0.0).astype(bool)
    if np.any(term & trunc):
        raise ValueError("Masques terminated et truncated superposés.")

    if actions_normalised is None:
        action_penalty = np.zeros(n, dtype=np.float64)
    else:
        acts = _expand(actions_normalised, 0.0)
        action_penalty = cfg.w_action * np.clip(acts, 0.0, 1.0) ** 2

    risks = np.asarray(magni_risk(bgs), dtype=np.float64)
    return (
        -cfg.w_risk * risks
        - cfg.w_severe_hypo * (bgs < cfg.severe_hypo_mgdl)
        - cfg.w_mild_hypo * (bgs < cfg.mild_hypo_mgdl) * (cfg.mild_hypo_mgdl > cfg.severe_hypo_mgdl)
        - cfg.w_hyper * (bgs > cfg.hyper_mgdl)
        - cfg.w_termination * term
        - action_penalty
    )
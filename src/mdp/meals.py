"""Calendrier des repas : scénario nominal et encodage de l'information « repas ».

Ce module porte la frontière entre trois choses qu'il ne faut pas confondre :

1. **le scénario** (ce que le patient mange réellement, injecté dans
   ``simglucose``) — Lot 2 ;
2. **l'annonce** (ce que le patient *déclare* à son dispositif, éventuellement
   faux ou absente) — c'est ce que l'agent peut voir ;
3. **la vérité terrain** (les glucides effectivement absorbés), conservée pour
   l'analyse mais interdite en entrée du MDP hors mode ``ORACLE``.

Le wrapper ne réinjecte jamais les repas : il lit le même objet
``MealSchedule`` que celui utilisé pour construire le scénario du simulateur,
ce qui garantit la cohérence annonce/scénario par construction. Toute
perturbation du Lot 2 (décalage horaire, variation de glucides, repas sauté,
collation non annoncée, erreur de comptage) doit donc être produite **ici**,
avant l'épisode, et figée dans un fichier versionné.

Convention de temps : ``time_min`` est exprimé en minutes **absolues** depuis
minuit (07:00 -> 420). L'heure de départ de l'épisode est
``EnvConfig.start_time_min``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

MEAL_FEATURE_DIM: int = 4
"""Dimension du bloc « repas » de l'observation (cf. :func:`meal_features`)."""


class MealInfoMode(str, Enum):
    """Quantité d'information sur les repas mise à disposition de l'agent.

    - ``NONE``            : aucun repas visible. C'est le régime réaliste d'une
      boucle fermée non assistée (le patient ne saisit rien).
    - ``ANNOUNCED_ONLY``  : seules les annonces du patient sont visibles. Une
      collation non annoncée reste invisible — c'est le mode par défaut.
    - ``ORACLE``          : tous les repas sont visibles, y compris non annoncés.
      Mode « borne supérieure » réservé aux ablations du Lot 6 ; son usage en
      évaluation principale serait une fuite d'information.

    L'ablation « annonce des repas » du Lot 6 se lit donc comme la comparaison
    ``NONE`` / ``ANNOUNCED_ONLY`` / ``ORACLE`` à scénario figé.
    """

    NONE = "none"
    ANNOUNCED_ONLY = "announced_only"
    ORACLE = "oracle"


@dataclass(frozen=True, order=True)
class MealEvent:
    """Un repas du scénario.

    Parameters
    ----------
    time_min
        Heure du repas, en minutes depuis minuit.
    carbs_g
        Glucides réellement ingérés (grammes).
    announced
        ``True`` si le patient a annoncé ce repas à son dispositif.
    announced_carbs_g
        Glucides *déclarés* (utile pour l'erreur de comptage du Lot 2) ;
        ``None`` signifie « déclaration = vérité terrain ».
    label
        Étiquette libre (``"breakfast"``, ``"unannounced_snack"``...).
    """

    time_min: float
    carbs_g: float
    announced: bool = True
    announced_carbs_g: Optional[float] = None
    label: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.time_min < 1440.0):
            raise ValueError(f"time_min doit être dans [0, 1440[ : {self.time_min!r}")
        if self.carbs_g < 0.0:
            raise ValueError("Les glucides ne peuvent pas être négatifs.")
        if self.announced_carbs_g is not None and self.announced_carbs_g < 0.0:
            raise ValueError("Les glucides annoncés ne peuvent pas être négatifs.")

    @property
    def declared_carbs_g(self) -> float:
        """Glucides annoncés (retombe sur la vérité terrain si non renseigné)."""
        return self.carbs_g if self.announced_carbs_g is None else float(self.announced_carbs_g)


@dataclass(frozen=True)
class MealSchedule:
    """Suite ordonnée de repas sur une journée type (ou un horizon donné)."""

    events: Tuple[MealEvent, ...] = ()

    def __post_init__(self) -> None:
        times = [e.time_min for e in self.events]
        if times != sorted(times):
            raise ValueError("Les repas doivent être triés par heure croissante.")

    # -- constructeurs ------------------------------------------------------
    @classmethod
    def from_iterable(cls, events: Iterable[MealEvent]) -> "MealSchedule":
        return cls(events=tuple(sorted(events)))

    # -- lecture ------------------------------------------------------------
    def within(self, start_min: float, end_min: float) -> Tuple[MealEvent, ...]:
        """Repas dont l'heure appartient à ``[start_min, end_min)``."""
        return tuple(e for e in self.events if start_min <= e.time_min < end_min)

    def total_carbs_g(self, start_min: float = 0.0, end_min: float = 1440.0) -> float:
        return float(sum(e.carbs_g for e in self.within(start_min, end_min)))

    def to_scenario_frame(self, start_time_min: float = 0.0, base_date: str = "2026-01-01"):
        """DataFrame ``(time, CHO)`` compatible ``simglucose.simulation.scenarios``.

        Le recours à ``pandas`` est local à cette méthode : le reste du module,
        et donc les tests du MDP, restent en NumPy pur.

        La date de base est **fixe** pour la reproductibilité (pas de fuseau
        horaire, pas d'heure d'été). ``simglucose`` attend des horodatages
        absolus, d'où la conversion.
        """
        import pandas as pd

        base = pd.Timestamp(base_date) + pd.Timedelta(minutes=float(start_time_min))
        times = [base + pd.Timedelta(minutes=float(e.time_min)) for e in self.events]
        return pd.DataFrame({"time": times, "CHO": [float(e.carbs_g) for e in self.events]})


#: Journée nominale du scénario de référence (Lot 2, à figer/versionner).
#: Trois repas + une collation, tous annoncés. Les valeurs sont des hypothèses
#: de travail plausibles pour un adulte, **pas** des recommandations
#: nutritionnelles ; elles doivent être validées par l'encadrant et figées
#: avant toute campagne d'entraînement.
NOMINAL_DAY: MealSchedule = MealSchedule(
    events=(
        MealEvent(7 * 60 + 0, 45.0, label="breakfast"),
        MealEvent(12 * 60 + 30, 70.0, label="lunch"),
        MealEvent(16 * 60 + 0, 20.0, label="snack"),
        MealEvent(19 * 60 + 0, 60.0, label="dinner"),
    )
)


def _visible_events(schedule: MealSchedule, mode: MealInfoMode) -> Tuple[MealEvent, ...]:
    if mode is MealInfoMode.NONE:
        return ()
    if mode is MealInfoMode.ORACLE:
        return schedule.events
    return tuple(e for e in schedule.events if e.announced)


def meal_features(
    schedule: MealSchedule,
    time_min: float,
    mode: MealInfoMode = MealInfoMode.ANNOUNCED_ONLY,
    *,
    carbs_scale_g: float = 100.0,
    time_scale_min: float = 240.0,
    horizon_min: float = 180.0,
) -> np.ndarray:
    """Bloc « repas » de l'observation, de dimension :data:`MEAL_FEATURE_DIM`.

    Composantes (dans cet ordre) :

    0. glucides annoncés du **dernier** repas visible, divisés par ``carbs_scale_g`` ;
    1. temps écoulé depuis ce repas, divisé par ``time_scale_min`` puis écrêté à 1 ;
    2. glucides annoncés du **prochain** repas visible, divisés par ``carbs_scale_g`` ;
    3. délai avant ce repas, divisé par ``horizon_min`` puis écrêté à 1.

    Les composantes 0-1 valent 0 s'il n'y a pas encore eu de repas visible
    (ambiguïté « rien mangé » = « repas non annoncé », assumée et documentée),
    les composantes 2-3 valent 0 s'il n'y a plus de repas dans l'horizon. Avec
    ``mode=NONE`` le bloc est intégralement nul : l'agent ne dispose d'aucune
    information sur les repas, ce qui est le cas d'usage réaliste.

    Returns
    -------
    np.ndarray
        Vecteur ``float32`` de forme ``(4,)``, sans NaN (les valeurs manquantes
        sont encodées par 0, jamais par NaN : un réseau de neurones propagerait
        le NaN).
    """
    features = np.zeros(MEAL_FEATURE_DIM, dtype=np.float64)
    events = _visible_events(schedule, mode)
    if not events:
        return features.astype(np.float32)

    t = float(time_min)
    past = [e for e in events if e.time_min <= t]
    future = [e for e in events if e.time_min > t]

    if past:
        last = past[-1]
        features[0] = last.declared_carbs_g / carbs_scale_g
        features[1] = min((t - last.time_min) / time_scale_min, 1.0)
    if future:
        nxt = future[0]
        delay = nxt.time_min - t
        if delay <= horizon_min:
            features[2] = nxt.declared_carbs_g / carbs_scale_g
            features[3] = min(delay / horizon_min, 1.0)
        # Au-delà de l'horizon, le repas n'est pas « annoncé » à l'agent : 0.

    return features.astype(np.float32)
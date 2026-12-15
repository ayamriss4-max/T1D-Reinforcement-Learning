"""Estimation de l'insuline active (IOB) utilisée comme variable d'état.

Pourquoi ce module existe
-------------------------
``simglucose`` expose l'état interne du patient Hovorka (compartiments
d'insuline, glucose plasmatique...), mais un algorithme embarqué **n'y a pas
accès** : il ne voit que la CGM, la pompe et son propre journal de doses. L'IOB
de l'observation doit donc être *estimée* à partir des doses réellement
délivrées, exactement comme le ferait un contrôleur commercial.

C'est une **hypothèse de modélisation** explicite :

* l'IOB sert uniquement de *feature* d'observation (elle n'entre pas dans la
  récompense et n'est jamais réinjectée dans le simulateur) ;
* la courbe de décroissance est une approximation pharmacocinétique, pas le
  modèle Hovorka : elle est trop grossière pour être interprétée cliniquement ;
* le choix ``EXPONENTIAL``/``LINEAR`` et les constantes doivent être figés dans
  ``configs/mdp.json`` et vérifiés par ablation (Lot 6), pas ajustés à la main
  après avoir vu les résultats de test.

Deux modèles classiques sont fournis :

* ``EXPONENTIAL`` : ``r(t) = exp(-t / tau)``, tronqué à ``DIA`` (durée d'action).
  Modèle lisse, standard dans les pompes à boucle fermée.
* ``LINEAR`` : ``r(t) = max(0, 1 - t / DIA)``. Volontairement pauvre, utile
  comme contrôle de robustesse : si un agent s'effondre quand on remplace une
  décroissance par l'autre, il exploite l'artefact d'observation.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Iterator, Tuple

import numpy as np

Dose = Tuple[float, float]  # (temps de délivrance en minutes, dose en U)


class DecayModel(str, Enum):
    """Forme de la décroissance de l'insuline active."""

    EXPONENTIAL = "exponential"
    LINEAR = "linear"


@dataclass(frozen=True)
class IOBConfig:
    """Paramètres de l'estimateur d'IOB.

    Parameters
    ----------
    model
        Forme de la décroissance.
    dia_min
        Durée d'action de l'insuline (minutes). Au-delà, la dose est considérée
        comme totalement consommée. Valeur par défaut 240 min, valeur usuelle
        pour une insuline rapide ; à justifier dans le rapport.
    tau_min
        Constante de temps du modèle exponentiel. ``exp(-240/70) ~= 0.03`` :
        la troncature à ``DIA`` reste marginale, ce qui évite une discontinuité
        visible dans l'observation.
    max_doses
        Taille maximale de l'historique conservé (garde-fou mémoire).
    """

    model: DecayModel = DecayModel.EXPONENTIAL
    dia_min: float = 240.0
    tau_min: float = 70.0
    max_doses: int = 4096

    def __post_init__(self) -> None:
        if self.dia_min <= 0.0:
            raise ValueError("dia_min doit être strictement positif.")
        if self.tau_min <= 0.0:
            raise ValueError("tau_min doit être strictement positif.")
        if self.max_doses <= 0:
            raise ValueError("max_doses doit être strictement positif.")

    def remaining_fraction(self, elapsed_min: np.ndarray | float) -> np.ndarray:
        """Fraction de dose encore active après ``elapsed_min`` minutes.

        Renvoie 1.0 à ``t = 0``, décroît strictement, et vaut 0 au-delà de ``DIA``.
        Vectorisé : accepte un scalaire ou un tableau (utilisé tel quel dans les tests).
        """
        t = np.asarray(elapsed_min, dtype=np.float64)
        if np.any(t < 0.0):
            raise ValueError("Le temps écoulé ne peut pas être négatif.")
        if self.model is DecayModel.LINEAR:
            frac = 1.0 - t / self.dia_min
        else:  # EXPONENTIAL
            frac = np.exp(-t / self.tau_min)
        frac = np.where(t > self.dia_min, 0.0, frac)
        return np.clip(frac, 0.0, 1.0)


class IOBTracker:
    """Journal des doses délivrées + calcul de l'IOB à un instant donné.

    Le tracker est volontairement *passif* : il n'anticipe rien, ne modélise pas
    la pompe, et n'est jamais consulté par la récompense. Il doit être
    ``reset()`` entre deux épisodes, sous peine de fuite d'information d'un
    épisode sur l'autre.

    Examples
    --------
    >>> tracker = IOBTracker()
    >>> tracker.add_dose(1.0, time_min=0.0)
    >>> round(tracker.iob(0.0), 6)
    1.0
    >>> tracker.iob(1000.0) < 1e-6   # au-delà de la DIA, plus rien d'actif
    True
    """

    def __init__(self, config: IOBConfig | None = None) -> None:
        self.config = config or IOBConfig()
        self._doses: Deque[Dose] = deque(maxlen=self.config.max_doses)

    # -- cycle de vie -------------------------------------------------------
    def reset(self) -> None:
        """Vide l'historique (début d'épisode)."""
        self._doses.clear()

    # -- écriture -----------------------------------------------------------
    def add_dose(self, dose_u: float, time_min: float) -> None:
        """Enregistre une dose délivrée à ``time_min``.

        Les doses nulles ou négatives sont ignorées : une pompe ne retire pas
        d'insuline. Le contrôle de positivité est fait ici *et* dans le shield
        (Lot 6), la redondance étant intentionnelle.
        """
        dose = float(dose_u)
        if dose < 0.0:
            raise ValueError(f"Dose négative interdite : {dose_u!r}")
        if math.isnan(dose) or math.isinf(dose):
            raise ValueError(f"Dose non finie : {dose_u!r}")
        if dose == 0.0:
            return
        self._doses.append((float(time_min), dose))

    def prune(self, now_min: float) -> None:
        """Oublie les doses plus vieilles que ``DIA`` (borne la mémoire)."""
        limit = float(now_min) - self.config.dia_min
        while self._doses and self._doses[0][0] < limit:
            self._doses.popleft()

    # -- lecture ------------------------------------------------------------
    def iob(self, now_min: float) -> float:
        """Insuline encore active à ``now_min``, en unités (U)."""
        if not self._doses:
            return 0.0
        times, doses = zip(*self._doses)
        elapsed = float(now_min) - np.asarray(times, dtype=np.float64)
        if np.any(elapsed < 0.0):
            raise ValueError("IOB demandé avant la délivrance d'une dose : incohérence de temps.")
        fractions = self.config.remaining_fraction(elapsed)
        return float(np.dot(fractions, np.asarray(doses, dtype=np.float64)))

    def doses(self) -> Iterator[Dose]:
        """Itère sur ``(temps, dose)`` dans l'ordre de délivrance (journalisation)."""
        return iter(tuple(self._doses))

    def __len__(self) -> int:
        return len(self._doses)
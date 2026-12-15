"""Enveloppe de simulation et construction de l'observation.

- ``observation``         : normalisation de l'état (NumPy pur, testable **sans**
  ``gymnasium`` ni ``simglucose`` installés) ;
- ``simglucose_wrapper``  : ``gymnasium.Env`` complet, backend ``simglucose``
  ou backend jouet.

L'import de ``observation`` est volontairement indépendant de celui du wrapper :
dans le bac à sable, ou dans une machine de calcul sans ``gymnasium``, les tests
du MDP (récompense, IOB, encodage de l'état) doivent pouvoir s'exécuter quand
même. L'import du wrapper est donc **paresseux** via ``__getattr__``.
"""

from __future__ import annotations

from typing import Any

from src.env.config import ActionMode, BackendKind, EnvConfig, RewardBasis
from src.env.observation import ObservationSpec, build_observation, cgm_slope, normalized_cgm

__all__ = [
    "ObservationSpec",
    "build_observation",
    "cgm_slope",
    "normalized_cgm",
    "EnvConfig",
    "BackendKind",
    "ActionMode",
    "RewardBasis",
    "T1DSimEnv",
]


def __getattr__(name: str) -> Any:
    """Import différé du wrapper Gymnasium (dépend de ``gymnasium``)."""
    if name in ("T1DSimEnv", "MockBackend", "SimglucoseBackend", "BackendStep", "BackendCapabilityError"):
        from src.env import simglucose_wrapper as _wrapper

        return getattr(_wrapper, name)
    raise AttributeError(f"module {__name__!r} n'a pas d'attribut {name!r}")
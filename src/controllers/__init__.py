"""Contrôleurs de référence (Lot 3) : Basal-Bolus et PID anti-emballement.

Ces deux contrôleurs sont le **plancher** auquel les agents RL sont comparés.
Ils doivent rester simples, déterministes et auditables : toute sophistication
supplémentaire rendrait la comparaison moins lisible, pas plus juste.

Les paramètres par cohorte vivent dans ``configs/controllers.json`` et sont des
**hypothèses de départ**, à régler sur les seuls patients d'entraînement
(``scripts/tune_baselines.py``), puis à geler.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict

from src.controllers.base import Controller
from src.controllers.basal_bolus import BasalBolusController, BasalBolusParams
from src.controllers.pid import PIDController, PIDParams

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "controllers.json"


@dataclass(frozen=True)
class CohortParams:
    """Jeu de paramètres d'une cohorte (adult / adolescent / child)."""

    basal_bolus: BasalBolusParams
    pid: PIDParams


def _build(dataclass_type: Any, raw: Dict[str, Any], label: str) -> Any:
    """Construit un dataclass de paramètres en refusant les clés inconnues.

    Une faute de frappe (``"icr_g_per_u"`` -> ``"icr_per_u"``) passerait
    silencieusement avec un ``**kwargs`` permissif, et le contrôleur tournerait
    avec la valeur par défaut sans que personne ne s'en aperçoive.
    """
    allowed = {f.name for f in fields(dataclass_type)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{label} : clés inconnues {unknown} (autorisées : {sorted(allowed)})")
    return dataclass_type(**raw)


def load_controller_config(
    cohort: str,
    path: str | Path | None = None,
) -> CohortParams:
    """Charge les paramètres d'une cohorte et les valide.

    Parameters
    ----------
    cohort
        ``"adult"``, ``"adolescent"`` ou ``"child"``.
    path
        Chemin du JSON ; par défaut ``configs/controllers.json``.

    Raises
    ------
    ValueError
        Cohorte absente, clé inconnue, ou paramètre hors plage (validé par les
        ``__post_init__`` des dataclasses).
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cohorts = raw.get("cohorts", {})
    if cohort not in cohorts:
        raise ValueError(f"Cohorte {cohort!r} absente de {config_path.name} (présentes : {sorted(cohorts)}).")
    block = cohorts[cohort]
    return CohortParams(
        basal_bolus=_build(BasalBolusParams, block.get("basal_bolus", {}), f"{cohort}.basal_bolus"),
        pid=_build(PIDParams, block.get("pid", {}), f"{cohort}.pid"),
    )


def make_controller(kind: str, cohort: str = "adult", path: str | Path | None = None) -> Controller:
    """Fabrique un contrôleur nommé pour une cohorte (``"basal_bolus"`` ou ``"pid"``).

    Sert aux scripts d'évaluation : le choix du contrôleur est une chaîne
    (``--controller basal_bolus``), jamais un import ad hoc.
    """
    params = load_controller_config(cohort, path)
    key = kind.lower()
    if key in ("basal_bolus", "basal-bolus", "bb"):
        return BasalBolusController(params.basal_bolus)
    if key == "pid":
        return PIDController(params.pid)
    raise ValueError(f"Contrôleur inconnu : {kind!r} (attendu 'basal_bolus' ou 'pid').")


__all__ = [
    "Controller",
    "BasalBolusController",
    "BasalBolusParams",
    "PIDController",
    "PIDParams",
    "CohortParams",
    "load_controller_config",
    "make_controller",
    "DEFAULT_CONFIG_PATH",
]
"""Scénarios de repas perturbés (Lot 2).

Rôle dans le projet
-------------------
Le Lot 2 fournit les conditions d'évaluation : un agent qui ne tient que sur le
petit-déjeuner de 07:00 n'a pas appris à contrôler la glycémie, il a appris le
calendrier. Les perturbations ci-dessous cassent volontairement cette mémoire.

Deux familles, **jamais mélangées** :

* ``configs/scenarios_train.json`` : familles de perturbations décrites par
  intervalles, échantillonnées à chaque épisode avec la graine de l'épisode.
  C'est l'augmentation d'entraînement (Lot 5) ;
* ``configs/scenarios_test.json`` : valeurs **figées**, écrites une fois et
  jamais rejouées pendant l'entraînement. C'est la mesure de généralisation
  (Lot 8). Les modifier après avoir vu les résultats invalide la mesure.

Un scénario est **pur** : il transforme un ``MealSchedule`` de départ en un
autre ``MealSchedule``, sans accès au simulateur ni à l'état du patient. Deux
appels identiques donnent le même calendrier, ce qui permet de l'utiliser comme
option ``reset(options={"schedule": ...})`` du wrapper.

Limites assumées
----------------
* Un repas décalé hors de la journée est **écrêté** sur ``[0, 1440[``, pas
  supprimé : sinon un décalage de ±1 h se comporterait comme un repas sauté et
  les deux familles se confondraient.
* La perturbation porte sur l'**annonce** et sur les **glucides réels**
  indépendamment : c'est ce qui permet de modéliser l'erreur de comptage sans
  trahir le patient.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.mdp.meals import NOMINAL_DAY, MealEvent, MealSchedule

# ---------------------------------------------------------------------------
# Types de perturbation
# ---------------------------------------------------------------------------

KIND_SHIFT = "shift_min"
KIND_CARBS_SCALE = "carbs_scale"
KIND_SKIP = "skip_meal"
KIND_SNACK = "add_unannounced_snack"
KIND_COUNT_ERROR = "count_error"
KIND_NONE = "none"

KINDS: Tuple[str, ...] = (
    KIND_NONE,
    KIND_SHIFT,
    KIND_CARBS_SCALE,
    KIND_SKIP,
    KIND_SNACK,
    KIND_COUNT_ERROR,
)

DAY_MIN = 1440.0
MINUTE_STEP = 5.0


@dataclass(frozen=True)
class Perturbation:
    """Une transformation élémentaire d'un calendrier de repas.

    Parameters
    ----------
    kind
        Type de perturbation (constantes ``KIND_*``).
    value
        Paramètre numérique : décalage en minutes (``shift_min``), facteur sans
        dimension (``carbs_scale``), minute d'insertion (``add_unannounced_snack``).
    target
        Libellé du repas cible (``"breakfast"``…) ou ``"all"``.
    carbs_g
        Glucides de la collation ajoutée (``add_unannounced_snack``).

    Notes
    -----
    Les champs non utilisés par le ``kind`` doivent rester à ``None`` : c'est
    validé, pour empêcher une perturbation ambigüe du type « décalage *et*
    facteur de glucides » dont personne ne saurait dire l'ordre d'application.
    """

    kind: str
    value: Optional[float] = None
    target: Optional[str] = None
    carbs_g: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"Perturbation inconnue : {self.kind!r} (attendu parmi {KINDS})")
        used = {
            KIND_NONE: (),
            KIND_SHIFT: ("value", "target"),
            KIND_CARBS_SCALE: ("value", "target"),
            KIND_SKIP: ("target",),
            KIND_SNACK: ("value", "carbs_g"),
            KIND_COUNT_ERROR: ("value", "target"),
        }[self.kind]
        declared = {
            "value": self.value,
            "target": self.target,
            "carbs_g": self.carbs_g,
        }
        for name, val in declared.items():
            if name in used:
                if val is None:
                    raise ValueError(f"Perturbation {self.kind!r} exige le champ {name!r}.")
            elif val is not None:
                raise ValueError(f"Perturbation {self.kind!r} ignore le champ {name!r}.")
        if self.kind in (KIND_SHIFT, KIND_CARBS_SCALE, KIND_COUNT_ERROR):
            if float(self.value) <= 0.0 and self.kind == KIND_CARBS_SCALE:
                raise ValueError("carbs_scale doit être strictement positif.")
            if self.kind == KIND_COUNT_ERROR and float(self.value) <= 0.0:
                raise ValueError("count_error doit être strictement positif.")
            if self.kind == KIND_CARBS_SCALE and float(self.value) > 5.0:
                raise ValueError("carbs_scale > 5 est hors plage plausible.")
        if self.kind == KIND_SNACK and float(self.carbs_g) < 0.0:
            raise ValueError("Les glucides de la collation ne peuvent pas être négatifs.")


# ---------------------------------------------------------------------------
# Application des perturbations
# ---------------------------------------------------------------------------


def _targeted(schedule: MealSchedule, target: Optional[str]) -> List[MealEvent]:
    """Sélectionne les repas visés, ou lève si aucun ne l'est."""
    if target is None or target == "all":
        return list(schedule.events)
    hits = [e for e in schedule.events if e.label == target]
    if not hits:
        labels = sorted({e.label for e in schedule.events})
        raise ValueError(f"Aucun repas étiqueté {target!r} (étiquettes présentes : {labels}).")
    return hits


def _shift(schedule: MealSchedule, pert: Perturbation) -> MealSchedule:
    delta = float(pert.value)
    targets = {id(e) for e in _targeted(schedule, pert.target)}
    events = []
    for e in schedule.events:
        if id(e) in targets:
            events.append(replace(e, time_min=float(np.clip(e.time_min + delta, 0.0, DAY_MIN - MINUTE_STEP))))
        else:
            events.append(e)
    return MealSchedule.from_iterable(events)


def _scale_carbs(schedule: MealSchedule, pert: Perturbation) -> MealSchedule:
    factor = float(pert.value)
    targets = {id(e) for e in _targeted(schedule, pert.target)}
    events = []
    for e in schedule.events:
        if id(e) in targets:
            declared = None if e.announced_carbs_g is None else e.announced_carbs_g * factor
            events.append(replace(e, carbs_g=e.carbs_g * factor, announced_carbs_g=declared))
        else:
            events.append(e)
    return MealSchedule.from_iterable(events)


def _skip(schedule: MealSchedule, pert: Perturbation) -> MealSchedule:
    targets = {id(e) for e in _targeted(schedule, pert.target)}
    kept = [e for e in schedule.events if id(e) not in targets]
    if not kept:
        raise ValueError("La suppression laisserait un scénario sans repas.")
    return MealSchedule.from_iterable(kept)


def _add_snack(schedule: MealSchedule, pert: Perturbation) -> MealSchedule:
    """Insère une collation **non annoncée** — invisible pour l'agent en mode ANNOUNCED_ONLY."""
    snack = MealEvent(
        time_min=float(pert.value),
        carbs_g=float(pert.carbs_g),
        announced=False,
        label="unannounced_snack",
    )
    return MealSchedule.from_iterable([*schedule.events, snack])


def _count_error(schedule: MealSchedule, pert: Perturbation) -> MealSchedule:
    """Le patient mange la vérité terrain mais déclare un pourcentage : erreur de comptage.

    C'est le cas où la CGM « ne colle pas » à l'annonce : un agent qui corrige
    mécaniquement l'annonce sur- ou sous-dose.
    """
    factor = float(pert.value)
    targets = {id(e) for e in _targeted(schedule, pert.target)}
    events = []
    for e in schedule.events:
        if id(e) in targets:
            events.append(replace(e, announced=True, announced_carbs_g=e.carbs_g * factor))
        else:
            events.append(e)
    return MealSchedule.from_iterable(events)


_BUILDERS: Dict[str, Callable[[MealSchedule, Perturbation], MealSchedule]] = {
    KIND_NONE: lambda schedule, pert: schedule,
    KIND_SHIFT: _shift,
    KIND_CARBS_SCALE: _scale_carbs,
    KIND_SKIP: _skip,
    KIND_SNACK: _add_snack,
    KIND_COUNT_ERROR: _count_error,
}


# ---------------------------------------------------------------------------
# Spécification de scénario
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioSpec:
    """Un scénario nommé, défini par une composition de perturbations.

    Parameters
    ----------
    name
        Identifiant unique, utilisé comme clé dans les fichiers JSON.
    role
        ``"train"`` ou ``"test"``. Un scénario ``test`` ne doit **jamais** être
        échantillonné pendant l'entraînement (règle du Lot 0).
    perturbations
        Chaîne de transformations, appliquées **dans l'ordre**.
    description
        Phrase à recopier dans le rapport.
    """

    name: str
    role: str = "train"
    perturbations: Tuple[Perturbation, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if self.role not in ("train", "test"):
            raise ValueError(f"role doit être 'train' ou 'test', reçu {self.role!r}")
        if not self.name:
            raise ValueError("Un scénario doit avoir un nom.")

    def build(self, base: MealSchedule = NOMINAL_DAY) -> MealSchedule:
        """Construit le calendrier final. Purn : deux appels donnent le même objet égal."""
        schedule = base
        for pert in self.perturbations:
            schedule = _BUILDERS[pert.kind](schedule, pert)
        return schedule

    # -- lecture ------------------------------------------------------------
    @property
    def carbs_total_g(self) -> float:
        """Glucides totaux du calendrier construit, pour contrôle de cohérence."""
        return float(sum(e.carbs_g for e in self.build().events))


def load_scenarios(path: str | Path) -> Dict[str, ScenarioSpec]:
    """Charge un fichier de scénarios (``train`` ou ``test``) en ``ScenarioSpec``.

    Les noms doivent être uniques : une collision silencieuse ferait écraser un
    scénario de test par un autre, sans erreur.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    specs: Dict[str, ScenarioSpec] = {}
    for item in raw.get("scenarios", []):
        perturbations = tuple(
            Perturbation(
                kind=p["kind"],
                value=p.get("value"),
                target=p.get("target"),
                carbs_g=p.get("carbs_g"),
            )
            for p in item.get("perturbations", [])
        )
        spec = ScenarioSpec(
            name=item["name"],
            role=item.get("role", "train"),
            perturbations=perturbations,
            description=item.get("description", ""),
        )
        if spec.name in specs:
            raise ValueError(f"Nom de scénario dupliqué : {spec.name!r}")
        specs[spec.name] = spec
    if not specs:
        raise ValueError(f"Aucun scénario dans {path}")
    return specs


def scenarios_by_role(specs: Dict[str, ScenarioSpec], role: str) -> Dict[str, ScenarioSpec]:
    """Filtre par rôle (``train`` / ``test``) — le garde-fou anti-fuite du Lot 0."""
    selected = {name: spec for name, spec in specs.items() if spec.role == role}
    if not selected:
        raise ValueError(f"Aucun scénario de rôle {role!r}.")
    return selected


# ---------------------------------------------------------------------------
# Échantillonnage d'entraînement (jamais sur les familles de test)
# ---------------------------------------------------------------------------


def sample_training_scenario(
    rng: np.random.Generator,
    base: MealSchedule = NOMINAL_DAY,
) -> Tuple[ScenarioSpec, MealSchedule]:
    """Échantillonne une perturbation d'**entraînement** et renvoie le calendrier.

    Les familles de perturbations sont distinctes des valeurs figées de
    ``configs/scenarios_test.json`` : c'est la règle de non-contamination du
    Lot 0. La fonction est déterministe pour une graine donnée — condition
    nécessaire pour comparer deux agents sur les mêmes épisodes.

    Les cibles sont choisies sur le calendrier **tel qu'il est à ce moment-là**
    de la chaîne, puis enregistrées : rejouer les perturbations dans l'ordre
    (``spec.build(base)``) reproduit exactement le même calendrier, ce qui rend
    l'épisode journalisable et rejouable a posteriori.

    Parameters
    ----------
    rng
        Générateur déjà amorcé par la graine de l'épisode.
    base
        Calendrier de départ (nominal par défaut).

    Returns
    -------
    (ScenarioSpec, MealSchedule)
        Le scénario décrit (pour le journal) et le calendrier construit.
    """
    schedule = base
    applied: List[Perturbation] = []

    if float(rng.random()) < 0.30:
        target = str(rng.choice([e.label for e in schedule.events]))
        delta = float(rng.choice([-60.0, -30.0, 30.0, 60.0]))
        pert = Perturbation(kind=KIND_SHIFT, value=delta, target=target)
        schedule, applied = _apply(schedule, pert, applied)

    if float(rng.random()) < 0.50:
        pert = Perturbation(kind=KIND_CARBS_SCALE, value=float(rng.uniform(0.7, 1.5)), target="all")
        schedule, applied = _apply(schedule, pert, applied)

    if float(rng.random()) < 0.30:
        countable = [e.label for e in schedule.events if e.announced]
        if countable:
            pert = Perturbation(
                kind=KIND_COUNT_ERROR,
                value=float(rng.uniform(0.7, 1.3)),
                target=str(rng.choice(countable)),
            )
            schedule, applied = _apply(schedule, pert, applied)

    if float(rng.random()) < 0.30:
        pert = Perturbation(
            kind=KIND_SNACK,
            value=float(rng.integers(10 * 60, 22 * 60)),
            carbs_g=float(rng.uniform(10.0, 40.0)),
        )
        schedule, applied = _apply(schedule, pert, applied)

    if float(rng.random()) < 0.20:
        skippable = [e.label for e in schedule.events if e.label != "breakfast"]
        if skippable:
            pert = Perturbation(kind=KIND_SKIP, target=str(rng.choice(skippable)))
            schedule, applied = _apply(schedule, pert, applied)

    spec = ScenarioSpec(
        name="sampled_train",
        role="train",
        perturbations=tuple(applied),
        description="Échantillon d'entraînement généré par sample_training_scenario.",
    )
    return spec, schedule


def _apply(
    schedule: MealSchedule, pert: Perturbation, applied: List[Perturbation]
) -> Tuple[MealSchedule, List[Perturbation]]:
    """Applique une perturbation et la journalise (ordre conservé, rejouable)."""
    return _BUILDERS[pert.kind](schedule, pert), [*applied, pert]


def carbs_announced_between(schedule: MealSchedule, time_min: float, dt_min: float) -> float:
    """Glucides **annoncés** pendant la fenêtre ``[time_min, time_min + dt_min)``.

    C'est le signal d'entrée des contrôleurs et des agents pour le repas courant :
    un contrôleur ne voit un repas qu'au moment où le patient l'annonce, pas à
    l'avance. Deux filtres, tous deux essentiels :

    * seuls les repas ``announced=True`` comptent — une collation non annoncée
      est invisible pour le dispositif, même si elle existe dans le scénario ;
    * la quantité utilisée est ``declared_carbs_g`` (déclarée) et non la vérité
      terrain : l'erreur de comptage doit se ressentir côté contrôleur.
    """
    if dt_min <= 0.0:
        raise ValueError("dt_min doit être strictement positif.")
    return float(
        sum(e.declared_carbs_g for e in schedule.within(time_min, time_min + dt_min) if e.announced)
    )


def available_roles() -> Tuple[str, ...]:
    """Rôles de scénario supportés (utile pour les messages d'erreur)."""
    return ("train", "test")
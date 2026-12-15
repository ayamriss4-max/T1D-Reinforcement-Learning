"""Découpage des patients (Lot 0) et garde-fous anti-fuite (Lot 8).

Ce module est la **seule** source autorisée pour lister les patients à
entraîner ou à évaluer. Un script qui irait chercher ses patients dans une
autre source — ou qui construirait ses propres listes — reintroduirait le risque
exact que le Lot 0 veut éviter : un patient de test dans l'entraînement.

Toute fonction qui liste des patients pour une campagne doit passer par ici et
affirmer, à l'exécution, qu'aucun patient de test n'est touché.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

DEFAULT_SPLIT_PATH = Path(__file__).resolve().parents[2] / "configs" / "split_patients.json"

COHORTS = ("adult", "adolescent", "child")
"""Cohortes attendues ; chaque cohorte contient exactement 10 patients virtuels."""


def load_split(path: str | Path | None = None) -> Dict[str, object]:
    """Charge ``configs/split_patients.json`` et vérifie sa cohérence de base."""
    split_path = Path(path) if path is not None else DEFAULT_SPLIT_PATH
    split = json.loads(split_path.read_text(encoding="utf-8"))
    for key in ("train", "test_unseen", "cohorts"):
        if key not in split:
            raise ValueError(f"{split_path.name} : clé {key!r} absente.")
    train: List[str] = list(split["train"])
    test: List[str] = list(split["test_unseen"])
    if set(train) & set(test):
        raise ValueError(f"{split_path.name} : recouvrement train/test {sorted(set(train) & set(test))}.")
    if len(train) + len(test) != 30:
        raise ValueError(f"{split_path.name} : {len(train)} + {len(test)} patients, attendu 30.")
    return split


def cohort_of(patient_name: str) -> str:
    """Cohorte d'un nom de patient (``adult#007`` -> ``adult``)."""
    cohort = patient_name.split("#")[0]
    if cohort not in COHORTS:
        raise ValueError(f"Cohorte inconnue pour {patient_name!r} (attendu {COHORTS}).")
    return cohort


def load_train_patients(cohort: str, path: str | Path | None = None) -> List[str]:
    """Patients **d'entraînement** d'une cohorte (7 par cohorte)."""
    split = load_split(path)
    patients = [p for p in split["train"] if cohort_of(p) == cohort]
    if not patients:
        raise ValueError(f"Aucun patient d'entraînement pour la cohorte {cohort!r}.")
    return patients


def load_test_patients(path: str | Path | None = None) -> List[str]:
    """Patients **jamais vus** (9 au total, 3 par cohorte)."""
    return list(load_split(path)["test_unseen"])


def assert_no_test_patient(patients: List[str], path: str | Path | None = None) -> None:
    """Garde-fou à appeler avant toute campagne d'entraînement.

    Lève si un patient du jeu de test apparaît dans la liste fournie. C'est une
    vérification d'exécution, pas seulement de conception : la règle de
    non-contamination doit être vérifiable au moment de l'exécution, sinon elle
    ne tient qu'à la bonne volonté du rédacteur du script.
    """
    unseen: Set[str] = set(load_test_patients(path))
    overlap = sorted(unseen.intersection(patients))
    if overlap:
        raise ValueError(f"Fuite de données : patients de test dans la campagne {overlap}.")


def cohorts() -> tuple:
    """Cohortes disponibles."""
    return COHORTS
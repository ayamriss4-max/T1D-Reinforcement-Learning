"""Expérimentation (Lots 5, 8, 10) : découpage des patients, campagnes, figures.

Les modules de ce paquet doivent être **reproductibles par eux-mêmes** : chaque
script d'expérimentation écrit son JSON de configuration, sa liste de graines et
son fichier de sortie, de sorte qu'une figure puisse être régénérée plus tard
sans re-courir après une hypothèse oubliée.
"""

from __future__ import annotations

from src.experiments.splits import (
    assert_no_test_patient,
    cohort_of,
    load_split,
    load_test_patients,
    load_train_patients,
)

__all__ = [
    "load_split",
    "load_train_patients",
    "load_test_patients",
    "assert_no_test_patient",
    "cohort_of",
]
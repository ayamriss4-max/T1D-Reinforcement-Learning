"""Tests du découpage train / test des patients (Lot 0).

Un déséquilibre ou un recouvrement ici invaliderait **toutes** les conclusions
de généralisation du Lot 8 : ce sont les tests les moins coûteux et les plus
importants du dépôt.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "split_patients.json"


@pytest.fixture(scope="module")
def split() -> dict:
    with CONFIG.open(encoding="utf-8") as fh:
        return json.load(fh)


def test_train_and_test_are_disjoint(split: dict) -> None:
    assert set(split["train"]).isdisjoint(set(split["test_unseen"]))


def test_all_thirty_patients_covered_exactly_once(split: dict) -> None:
    all_patients = split["train"] + split["test_unseen"]
    assert len(all_patients) == 30
    assert len(set(all_patients)) == 30
    cohort = [p.split("#")[0] for p in all_patients]
    assert cohort.count("adult") == 10
    assert cohort.count("adolescent") == 10
    assert cohort.count("child") == 10


def test_three_unseen_patients_per_cohort(split: dict) -> None:
    unseen = split["test_unseen"]
    for name in ("adult", "adolescent", "child"):
        assert len([p for p in unseen if p.startswith(name + "#")]) == 3


def test_cohort_lists_are_consistent(split: dict) -> None:
    declared = {p for patients in split["cohorts"].values() for p in patients}
    used = set(split["train"]) | set(split["test_unseen"])
    assert declared == used


def test_no_patient_appears_twice_in_train(split: dict) -> None:
    assert len(split["train"]) == len(set(split["train"]))
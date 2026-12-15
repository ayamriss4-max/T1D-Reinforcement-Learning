"""Tests du découpage des patients et des garde-fous anti-fuite (Lots 0 / 8)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.experiments.splits import (
    assert_no_test_patient,
    cohort_of,
    load_split,
    load_test_patients,
    load_train_patients,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "split_patients.json"


class TestSplit:
    def test_seven_train_three_test_per_cohort(self) -> None:
        for cohort in ("adult", "adolescent", "child"):
            assert len(load_train_patients(cohort, CONFIG)) == 7
        unseen = load_test_patients(CONFIG)
        assert len(unseen) == 9
        for cohort in ("adult", "adolescent", "child"):
            assert len([p for p in unseen if p.startswith(cohort + "#")]) == 3

    def test_cohort_parsing(self) -> None:
        assert cohort_of("adult#001") == "adult"
        assert cohort_of("child#010") == "child"
        with pytest.raises(ValueError):
            cohort_of("robot#001")

    def test_unknown_cohort_raises(self) -> None:
        with pytest.raises(ValueError):
            load_train_patients("elderly", CONFIG)


class TestLeakGuard:
    def test_train_list_passes_the_guard(self) -> None:
        patients = load_train_patients("adult", CONFIG)
        assert_no_test_patient(patients, CONFIG)  # ne doit pas lever

    def test_test_patient_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            assert_no_test_patient(["adult#008"], CONFIG)

    def test_overlap_in_config_is_rejected(self) -> None:
        """Un fichier de split incohérent doit échouer au chargement, pas au résultat."""
        raw = json.loads(CONFIG.read_text(encoding="utf-8"))
        raw["train"].append(raw["test_unseen"][0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_split.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with pytest.raises(ValueError):
                load_split(path)

    def test_wrong_total_is_rejected(self) -> None:
        raw = json.loads(CONFIG.read_text(encoding="utf-8"))
        raw["test_unseen"] = raw["test_unseen"][:5]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short_split.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with pytest.raises(ValueError):
                load_split(path)
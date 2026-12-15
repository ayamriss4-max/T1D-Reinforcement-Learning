"""Tests des scénarios de repas perturbés (Lot 2).

Ce que ces tests protègent : la **non-contamination** entre les familles
d'entraînement et le jeu de test figé, et la pureté des transformations (un
scénario ne doit jamais modifier le calendrier qu'on lui donne).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.mdp.meals import NOMINAL_DAY, MealInfoMode, MealSchedule, meal_features
from src.mdp.scenarios import (
    KIND_CARBS_SCALE,
    KIND_COUNT_ERROR,
    KIND_SHIFT,
    KIND_SKIP,
    KIND_SNACK,
    Perturbation,
    ScenarioSpec,
    carbs_announced_between,
    load_scenarios,
    sample_training_scenario,
    scenarios_by_role,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def specs() -> dict:
    """Jeu de test figé, chargé une fois pour toute la classe de tests."""
    return load_scenarios(CONFIGS / "scenarios_test.json")


def by_label(schedule: MealSchedule, label: str):
    return next(e for e in schedule.events if e.label == label)


class TestPerturbationValidation:
    def test_unknown_kind_rejected(self) -> None:
        with pytest.raises(ValueError):
            Perturbation(kind="teleport")

    def test_missing_field_rejected(self) -> None:
        with pytest.raises(ValueError):
            Perturbation(kind=KIND_SHIFT, target="breakfast")  # value manquante

    def test_superfluous_field_rejected(self) -> None:
        """Une perturbation ambiguë (décalage + glucides) est refusée."""
        with pytest.raises(ValueError):
            Perturbation(kind=KIND_SHIFT, value=-60.0, target="breakfast", carbs_g=30.0)

    def test_negative_carbs_scale_rejected(self) -> None:
        with pytest.raises(ValueError):
            Perturbation(kind=KIND_CARBS_SCALE, value=-0.5, target="all")


class TestTransformations:
    def test_nominal_scenario_is_identity(self) -> None:
        spec = ScenarioSpec(name="nominal", role="test")
        assert spec.build().events == NOMINAL_DAY.events

    def test_build_is_pure(self) -> None:
        """Construire un scénario ne doit pas altérer le calendrier d'origine."""
        before = NOMINAL_DAY.events
        spec = ScenarioSpec(name="s", perturbations=(Perturbation(kind=KIND_SKIP, target="lunch"),))
        spec.build()
        assert NOMINAL_DAY.events == before

    def test_build_is_deterministic(self) -> None:
        spec = ScenarioSpec(
            name="s",
            perturbations=(
                Perturbation(kind=KIND_SHIFT, value=-60.0, target="breakfast"),
                Perturbation(kind=KIND_SNACK, value=840.0, carbs_g=35.0),
            ),
        )
        assert spec.build().events == spec.build().events

    def test_shift_moves_only_target(self) -> None:
        spec = ScenarioSpec(name="s", perturbations=(Perturbation(kind=KIND_SHIFT, value=-60.0, target="breakfast"),))
        built = spec.build()
        assert by_label(built, "breakfast").time_min == 360.0
        assert by_label(built, "lunch").time_min == 750.0

    def test_shift_is_clipped_inside_the_day(self) -> None:
        """Un repas poussé hors de la journée est écrêté, pas supprimé."""
        spec = ScenarioSpec(name="s", perturbations=(Perturbation(kind=KIND_SHIFT, value=-500.0, target="breakfast"),))
        built = spec.build()
        assert by_label(built, "breakfast").time_min >= 0.0
        assert len(built.events) == len(NOMINAL_DAY.events)

    def test_carbs_scale_updates_true_and_declared(self) -> None:
        spec = ScenarioSpec(
            name="s", perturbations=(Perturbation(kind=KIND_CARBS_SCALE, value=1.35, target="all"),)
        )
        built = spec.build()
        assert built.total_carbs_g() == pytest.approx(195.0 * 1.35)
        assert by_label(built, "lunch").declared_carbs_g == pytest.approx(70.0 * 1.35)

    def test_skip_removes_the_meal(self) -> None:
        spec = ScenarioSpec(name="s", perturbations=(Perturbation(kind=KIND_SKIP, target="lunch"),))
        built = spec.build()
        assert len(built.events) == 3
        assert "lunch" not in {e.label for e in built.events}
        assert built.total_carbs_g() == pytest.approx(125.0)

    def test_skip_unknown_label_is_loud(self) -> None:
        """Un scénario qui ne supprime rien doit échouer, pas passer silencieusement."""
        spec = ScenarioSpec(name="s", perturbations=(Perturbation(kind=KIND_SKIP, target="brunch"),))
        with pytest.raises(ValueError):
            spec.build()

    def test_count_error_changes_declaration_only(self) -> None:
        spec = ScenarioSpec(
            name="s", perturbations=(Perturbation(kind=KIND_COUNT_ERROR, value=0.7, target="breakfast"),)
        )
        built = spec.build()
        breakfast = by_label(built, "breakfast")
        assert breakfast.carbs_g == 45.0  # vérité terrain inchangée
        assert breakfast.declared_carbs_g == pytest.approx(31.5)

    def test_unannounced_snack_is_invisible_in_announced_mode(self) -> None:
        spec = ScenarioSpec(
            name="s", perturbations=(Perturbation(kind=KIND_SNACK, value=840.0, carbs_g=35.0),)
        )
        built = spec.build()
        snack = by_label(built, "unannounced_snack")
        assert snack.announced is False
        assert built.total_carbs_g() == pytest.approx(230.0)

        at_1430 = meal_features(built, 14 * 60 + 30.0, MealInfoMode.ANNOUNCED_ONLY)
        # Le dernier repas *visible* reste le déjeuner (70 g) : la collation de 35 g
        # de 14:00 est invisible, celle de 16:00 n'a pas encore eu lieu.
        assert at_1430[0] == pytest.approx(70.0 / 100.0)
        oracle = meal_features(built, 14 * 60 + 30.0, MealInfoMode.ORACLE)
        assert oracle[0] == pytest.approx(35.0 / 100.0)  # la vérité terrain, elle, la voit


    def test_carbs_announced_between_is_a_step_signal(self) -> None:
        """Les glucides ne sont vus qu'au pas de leur annonce, et en version déclarée."""
        # Petit-déjeuner à 07:00 (420 min), 45 g annoncés.
        assert carbs_announced_between(NOMINAL_DAY, 420.0, 5.0) == pytest.approx(45.0)
        # La fenêtre précédente ne contient pas encore le repas.
        assert carbs_announced_between(NOMINAL_DAY, 415.0, 5.0) == pytest.approx(0.0)
        # Les autres pas sont vides.
        assert carbs_announced_between(NOMINAL_DAY, 425.0, 5.0) == pytest.approx(0.0)

    def test_carbs_announced_between_uses_declared_amounts(self) -> None:
        """L'erreur de comptage doit se sentir du côté du contrôleur."""
        spec = ScenarioSpec(
            name="s", perturbations=(Perturbation(kind=KIND_COUNT_ERROR, value=0.7, target="breakfast"),)
        )
        built = spec.build()
        assert carbs_announced_between(built, 420.0, 5.0) == pytest.approx(31.5)

    def test_unannounced_snack_is_never_announced(self) -> None:
        """Une collation non annoncée n'apparaît jamais dans le signal d'entrée du contrôleur."""
        spec = ScenarioSpec(
            name="s", perturbations=(Perturbation(kind=KIND_SNACK, value=840.0, carbs_g=35.0),)
        )
        assert carbs_announced_between(spec.build(), 840.0, 5.0) == pytest.approx(0.0)

    def test_invalid_window_rejected(self) -> None:
        with pytest.raises(ValueError):
            carbs_announced_between(NOMINAL_DAY, 420.0, 0.0)


class TestFrozenTestScenarios:
    def test_file_loads_and_is_frozen_test_role(self, specs: dict) -> None:
        assert len(specs) == 9
        assert all(spec.role == "test" for spec in specs.values())
        assert scenarios_by_role(specs, "test") == specs

    def test_every_scenario_builds(self, specs: dict) -> None:
        for name, spec in specs.items():
            built = spec.build()
            assert 1 <= len(built.events) <= 6, name
            assert built.total_carbs_g() > 0.0, name
            times = [e.time_min for e in built.events]
            assert times == sorted(times), name

    def test_all_families_are_represented(self, specs: dict) -> None:
        kinds = {p.kind for spec in specs.values() for p in spec.perturbations}
        assert {KIND_SHIFT, KIND_CARBS_SCALE, KIND_SKIP, KIND_SNACK, KIND_COUNT_ERROR} <= kinds

    def test_expected_carbs_and_times(self, specs: dict) -> None:
        assert specs["breakfast_minus_60"].build().events[0].time_min == 360.0
        assert specs["lunch_carbs_minus_40"].build().total_carbs_g() == pytest.approx(167.0)
        assert specs["all_carbs_plus_35"].build().total_carbs_g() == pytest.approx(263.25)
        assert specs["skip_lunch"].build().total_carbs_g() == pytest.approx(125.0)
        assert specs["unannounced_snack_14h"].build().total_carbs_g() == pytest.approx(230.0)
        assert specs["breakfast_undercounted_70"].build().events[0].declared_carbs_g == pytest.approx(31.5)

    def test_hard_day_combines_everything(self, specs: dict) -> None:
        built = specs["hard_day"].build()
        assert by_label(built, "breakfast").time_min == 360.0
        assert built.total_carbs_g() == pytest.approx(195.0 * 1.35 + 35.0)
        dinner = by_label(built, "dinner")
        assert dinner.declared_carbs_g == pytest.approx(60.0 * 1.35 * 0.7)


class TestTrainingSampling:
    def test_sampling_is_deterministic(self) -> None:
        a, sched_a = sample_training_scenario(np.random.default_rng(7))
        b, sched_b = sample_training_scenario(np.random.default_rng(7))
        assert a.perturbations == b.perturbations
        assert sched_a.events == sched_b.events

    def test_sampling_never_produces_a_test_role(self) -> None:
        for seed in range(50):
            spec, _ = sample_training_scenario(np.random.default_rng(seed))
            assert spec.role == "train"

    def test_sampled_scenarios_are_valid_schedules(self) -> None:
        for seed in range(50):
            _, schedule = sample_training_scenario(np.random.default_rng(seed))
            assert schedule.total_carbs_g() > 0.0
            times = [e.time_min for e in schedule.events]
            assert times == sorted(times)
            assert all(0.0 <= t < 1440.0 for t in times)

    def test_sampled_scenario_can_be_replayed_from_its_log(self) -> None:
        """Le scénario journalisé doit rejouer exactement : c'est ce qui rend l'épisode reproductible."""
        replayed = 0
        for seed in range(50):
            spec, schedule = sample_training_scenario(np.random.default_rng(seed))
            assert spec.role == "train"
            if spec.perturbations:
                replayed += 1
            assert spec.build().events == schedule.events
        assert replayed > 0, "aucune perturbation échantillonnée sur 50 graines"

    def test_training_config_file_is_readable(self) -> None:
        raw = json.loads((CONFIGS / "scenarios_train.json").read_text(encoding="utf-8"))
        assert raw["role"] == "train"
        assert len(raw["sampling"]["families"]) >= 4
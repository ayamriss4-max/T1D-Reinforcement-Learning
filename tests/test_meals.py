"""Tests unitaires du calendrier de repas et de l'encodage « annonce ». """

from __future__ import annotations

import numpy as np
import pytest

from src.mdp.meals import (
    MEAL_FEATURE_DIM,
    NOMINAL_DAY,
    MealEvent,
    MealInfoMode,
    MealSchedule,
    meal_features,
)


class TestScheduleValidation:
    def test_events_must_be_sorted(self) -> None:
        with pytest.raises(ValueError):
            MealSchedule(events=(MealEvent(600.0, 50.0), MealEvent(500.0, 30.0)))

    def test_hour_must_be_in_a_day(self) -> None:
        with pytest.raises(ValueError):
            MealEvent(1500.0, 50.0)
        with pytest.raises(ValueError):
            MealEvent(600.0, -1.0)

    def test_total_carbs_within_horizon(self) -> None:
        assert NOMINAL_DAY.total_carbs_g(0.0, 1440.0) == pytest.approx(195.0)
        assert NOMINAL_DAY.total_carbs_g(0.0, 12 * 60) == pytest.approx(45.0)

    def test_from_iterable_sorts(self) -> None:
        schedule = MealSchedule.from_iterable([MealEvent(600.0, 50.0), MealEvent(400.0, 30.0)])
        assert [e.time_min for e in schedule.events] == [400.0, 600.0]


class TestMealFeatures:
    def test_dimension_is_fixed(self) -> None:
        assert meal_features(NOMINAL_DAY, 500.0).shape == (MEAL_FEATURE_DIM,)
        assert meal_features(NOMINAL_DAY, 500.0).dtype == np.float32

    def test_none_mode_returns_zeros(self) -> None:
        """Mode réaliste : aucun repas visible, aucune information fuitée."""
        np.testing.assert_array_equal(
            meal_features(NOMINAL_DAY, 500.0, MealInfoMode.NONE), np.zeros(4, dtype=np.float32)
        )

    def test_last_meal_is_encoded(self) -> None:
        # 07:30 : petit-déjeuner (45 g) mangé il y a 30 min.
        f = meal_features(NOMINAL_DAY, 7 * 60 + 30.0, MealInfoMode.ANNOUNCED_ONLY)
        assert f[0] == pytest.approx(45.0 / 100.0)
        assert f[1] == pytest.approx(30.0 / 240.0)
        # Le déjeuner est à 300 min : au-delà de l'horizon, il n'est pas « annoncé ».
        assert f[2] == 0.0
        assert f[3] == 0.0

    def test_next_meal_beyond_horizon_is_hidden(self) -> None:
        # 08:30 : le déjeuner est à 240 min, au-delà de l'horizon de 180 min
        f = meal_features(NOMINAL_DAY, 8 * 60 + 30.0, MealInfoMode.ANNOUNCED_ONLY)
        assert f[2] == 0.0
        assert f[3] == 0.0

    def test_next_meal_inside_horizon(self) -> None:
        # 10:30 : le déjeuner est à 120 min
        f = meal_features(NOMINAL_DAY, 10 * 60 + 30.0, MealInfoMode.ANNOUNCED_ONLY)
        assert f[2] == pytest.approx(0.70)
        assert f[3] == pytest.approx(120.0 / 180.0)

    def test_unannounced_snack_is_invisible_but_oracle_sees_it(self) -> None:
        schedule = MealSchedule(
            events=(
                MealEvent(7 * 60.0, 45.0, announced=True, label="breakfast"),
                MealEvent(10 * 60.0, 30.0, announced=False, label="unannounced_snack"),
            )
        )
        t = 10 * 60 + 10.0
        announced = meal_features(schedule, t, MealInfoMode.ANNOUNCED_ONLY)
        oracle = meal_features(schedule, t, MealInfoMode.ORACLE)
        assert announced[0] == pytest.approx(0.45)  # dernier repas *visible*
        assert oracle[0] == pytest.approx(0.30)  # vérité terrain

    def test_declared_carbs_used_not_true_carbs(self) -> None:
        """Erreur de comptage : l'agent voit l'annonce, pas les glucides réels."""
        schedule = MealSchedule(
            events=(MealEvent(600.0, 80.0, announced=True, announced_carbs_g=50.0),)
        )
        f = meal_features(schedule, 610.0, MealInfoMode.ANNOUNCED_ONLY)
        assert f[0] == pytest.approx(0.50)

    def test_before_first_meal_is_zero(self) -> None:
        f = meal_features(NOMINAL_DAY, 6 * 60.0, MealInfoMode.ANNOUNCED_ONLY)
        assert f[0] == 0.0 and f[1] == 0.0
        assert f[2] == pytest.approx(0.45)
        assert f[3] == pytest.approx(60.0 / 180.0)
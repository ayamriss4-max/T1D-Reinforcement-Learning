"""Tests unitaires de l'encodage de l'observation (Lot 4).

Ces tests sont la garantie que l'interface « état » n'a pas bougé silencieusement
entre les lots : les trois membres (1, 2, 3) entraînent des agents sur la même
dimension et le même ordre de blocs.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.env.observation import ObservationSpec, build_observation, cgm_slope, normalized_cgm
from src.mdp.meals import NOMINAL_DAY, MealInfoMode, meal_features


@pytest.fixture()
def spec() -> ObservationSpec:
    return ObservationSpec()


class TestLayout:
    def test_dimension_and_slices(self, spec: ObservationSpec) -> None:
        assert spec.dim == 21  # 12 CGM + 1 pente + 1 IOB + 4 repas + 2 heure + 1 action
        assert sum(spec.slice_sizes) == spec.dim
        names = [name for name, _ in spec.slices()]
        assert names == list(("cgm", "slope", "iob", "meal", "tod", "act"))
        last = 0
        for _, sl in spec.slices():
            assert sl.start == last and sl.stop == last + (sl.stop - sl.start)
            last = sl.stop

    def test_bounds_have_dimension(self, spec: ObservationSpec) -> None:
        low, high = spec.bounds()
        assert low.shape == (spec.dim,)
        assert high.shape == (spec.dim,)
        assert np.all(low < high)

    def test_invalid_spec_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            ObservationSpec(k_cgm=1)
        with pytest.raises(ValueError):
            ObservationSpec(sample_time_min=0.0)
        with pytest.raises(ValueError):
            ObservationSpec(cgm_scale_mgdl=-1.0)


class TestNormalisation:
    def test_cgm_is_centered_and_clipped(self, spec: ObservationSpec) -> None:
        # 140 mg/dL -> 0 ; 500 mg/dL -> clip haut (7.67 ramené à 3) ; 20 mg/dL -> -2.0
        hist = np.full(spec.k_cgm, 140.0)
        hist[1], hist[2] = 500.0, 20.0
        out = normalized_cgm(hist, spec)
        assert out[0] == pytest.approx(0.0)
        assert out[1] == pytest.approx(spec.clip)
        assert out[2] == pytest.approx(-2.0)
        # Le clip bas n'est jamais atteint sur une glycémie physiologique : la
        # borne -3 du Box est une enveloppe de sécurité, pas une échelle utile.
        assert float(np.min(out)) >= -spec.clip

    def test_nan_cgm_is_rejected(self, spec: ObservationSpec) -> None:
        with pytest.raises(ValueError):
            normalized_cgm(np.array([np.nan, 100.0, 100.0]), spec)

    def test_cold_start_gives_zero_slope(self) -> None:
        """Histoire amorcée en répétition -> tendance exactement nulle, pas un artefact."""
        assert cgm_slope(np.full(12, 118.0), 5.0) == 0.0

    def test_slope_units_are_mgdl_per_minute(self) -> None:
        # 30 mg/dL en 11 intervalles de 5 min -> 0.5455 mg/dL/min
        hist = np.linspace(100.0, 130.0, 12)
        assert cgm_slope(hist, 5.0) == pytest.approx(30.0 / 11.0 / 5.0)

    def test_slope_is_symmetric_in_time(self) -> None:
        rising = cgm_slope(np.linspace(100.0, 130.0, 12), 5.0)
        falling = cgm_slope(np.linspace(130.0, 100.0, 12), 5.0)
        assert rising == pytest.approx(-falling)

    def test_bad_history_shape_is_rejected(self, spec: ObservationSpec) -> None:
        with pytest.raises(ValueError):
            normalized_cgm(np.full(3, 100.0), spec)


class TestBuild:
    def test_output_type_and_dimension(self, spec: ObservationSpec) -> None:
        obs = build_observation(
            cgm_history=np.full(spec.k_cgm, 120.0),
            iob_u=1.5,
            meal_block=meal_features(NOMINAL_DAY, 450.0),
            time_min=450.0,
            last_action_norm=0.25,
            spec=spec,
        )
        assert obs.dtype == np.float32
        assert obs.shape == (spec.dim,)

    def test_observation_stays_inside_the_box(self, spec: ObservationSpec) -> None:
        """Aucun débordement même avec des extrêmes (les bornes du Box doivent tenir)."""
        low, high = spec.bounds()
        for bg in (39.0, 120.0, 550.0):
            hist = np.full(spec.k_cgm, bg)
            obs = build_observation(
                cgm_history=hist,
                iob_u=15.0,
                meal_block=meal_features(NOMINAL_DAY, 450.0),
                time_min=450.0,
                last_action_norm=1.5,  # volontairement hors échelle : écrêté
                spec=spec,
            )
            assert np.all(obs >= low - 1e-6)
            assert np.all(obs <= high + 1e-6)

    def test_time_of_day_is_circular(self, spec: ObservationSpec) -> None:
        """00:00 et 23:55 doivent être voisins dans le plan de l'agent."""
        def tod(t: float) -> np.ndarray:
            return build_observation(
                np.full(spec.k_cgm, 120.0), 1.0, np.zeros(4, dtype=np.float32), t, 0.0, spec
            )[spec.slices()[4][1]]

        distance = np.linalg.norm(tod(0.0) - tod(1440.0 - 5.0))
        assert distance < np.linalg.norm(tod(0.0) - tod(12 * 60.0))

    def test_non_finite_iob_is_rejected(self, spec: ObservationSpec) -> None:
        with pytest.raises(ValueError):
            build_observation(
                np.full(spec.k_cgm, 120.0),
                float("nan"),
                np.zeros(4, dtype=np.float32),
                0.0,
                0.0,
                spec,
            )
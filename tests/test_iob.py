"""Tests unitaires de l'estimateur d'insuline active (IOB)."""

from __future__ import annotations

import numpy as np
import pytest

from src.mdp.iob import DecayModel, IOBConfig, IOBTracker


class TestDecay:
    def test_starts_at_one(self) -> None:
        for model in DecayModel:
            cfg = IOBConfig(model=model)
            assert float(cfg.remaining_fraction(0.0)) == pytest.approx(1.0)

    def test_strictly_decreasing(self) -> None:
        cfg = IOBConfig()
        t = np.linspace(0.0, cfg.dia_min, 100)
        frac = cfg.remaining_fraction(t)
        assert np.all(np.diff(frac) < 0.0)

    def test_zero_beyond_dia(self) -> None:
        for model in DecayModel:
            cfg = IOBConfig(model=model)
            assert float(cfg.remaining_fraction(cfg.dia_min + 1.0)) == 0.0

    def test_linear_model_exact_half_life(self) -> None:
        cfg = IOBConfig(model=DecayModel.LINEAR, dia_min=240.0)
        assert float(cfg.remaining_fraction(120.0)) == pytest.approx(0.5)

    def test_negative_time_rejected(self) -> None:
        with pytest.raises(ValueError):
            IOBConfig().remaining_fraction(-1.0)


class TestTracker:
    def test_single_dose_decays(self) -> None:
        tracker = IOBTracker(IOBConfig(model=DecayModel.LINEAR, dia_min=240.0))
        tracker.add_dose(2.0, time_min=0.0)
        assert tracker.iob(0.0) == pytest.approx(2.0)
        assert tracker.iob(120.0) == pytest.approx(1.0)
        assert tracker.iob(240.0) == pytest.approx(0.0)
        assert tracker.iob(1000.0) == pytest.approx(0.0)

    def test_superposition_of_doses(self) -> None:
        tracker = IOBTracker(IOBConfig(model=DecayModel.LINEAR, dia_min=240.0))
        tracker.add_dose(1.0, time_min=0.0)
        tracker.add_dose(3.0, time_min=120.0)
        # à t=120 : 0.5 U restants de la première + 3.0 U de la seconde
        assert tracker.iob(120.0) == pytest.approx(3.5)

    def test_zero_and_negative_doses(self) -> None:
        tracker = IOBTracker()
        tracker.add_dose(0.0, 0.0)  # ignorée, pas d'erreur
        assert len(tracker) == 0
        with pytest.raises(ValueError):
            tracker.add_dose(-0.5, 0.0)
        with pytest.raises(ValueError):
            tracker.add_dose(float("nan"), 0.0)

    def test_reset_between_episodes(self) -> None:
        tracker = IOBTracker()
        tracker.add_dose(1.0, 0.0)
        tracker.reset()
        assert tracker.iob(10.0) == 0.0
        assert len(tracker) == 0

    def test_query_before_dose_is_incoherent(self) -> None:
        """Une dose « dans le futur » révèle un bug d'horloge : on lève, on ne masque pas."""
        tracker = IOBTracker()
        tracker.add_dose(1.0, time_min=100.0)
        with pytest.raises(ValueError):
            tracker.iob(0.0)

    def test_pruning_bounds_memory(self) -> None:
        tracker = IOBTracker(IOBConfig(dia_min=60.0, max_doses=1000))
        for k in range(80):
            tracker.add_dose(0.1, float(k))
        tracker.prune(now_min=200.0)
        assert len(tracker) == 0
        assert tracker.iob(200.0) == 0.0
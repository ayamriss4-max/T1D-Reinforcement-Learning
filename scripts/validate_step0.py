"""Validation hors ligne du socle (Lots 0, 1 et 4) — sans pytest ni simglucose.

Usage ::

    python scripts/validate_step0.py

Affiche les grandeurs du MDP (risque de Magni, récompenses de référence,
IOB) pour vérification croisée à la main, et signale si ``gymnasium`` /
``simglucose`` sont absents. Ne remplace pas ``pytest`` : c'est un garde-fou
pour les machines où seule la bibliothèque scientifique est installée.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.env.observation import ObservationSpec, build_observation  # noqa: E402
from src.mdp import risk_and_reward as R  # noqa: E402
from src.mdp.iob import IOBConfig, IOBTracker  # noqa: E402
from src.mdp.meals import NOMINAL_DAY, MealInfoMode, meal_features  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def main() -> int:
    print("Validation du socle T1D-RL (in silico, sans portée thérapeutique)")

    hr("1. Risque de Magni")
    print(f"glycémie optimale : {R.GLUCOSE_OPTIMAL_MGDL:.4f} mg/dL")
    for bg in (40, 54, 70, 112.5, 180, 250, 400):
        print(
            f"  BG={bg:>6.1f} mg/dL  f={float(R.magni_f(bg)):+.4f}  "
            f"risque={float(R.magni_risk(bg)):8.4f}"
        )

    hr("2. LBGI / HBGI sur courbes synthétiques")
    print(f"  24 h à 60 mg/dL  -> LBGI={R.lbgi(np.full(288, 60.0)):.3f}  HBGI={R.hbgi(np.full(288, 60.0)):.3f}")
    print(f"  24 h à 115 mg/dL -> LBGI={R.lbgi(np.full(288, 115.0)):.3f}  HBGI={R.hbgi(np.full(288, 115.0)):.3f}")
    print(f"  24 h à 250 mg/dL -> LBGI={R.lbgi(np.full(288, 250.0)):.3f}  HBGI={R.hbgi(np.full(288, 250.0)):.3f}")

    hr("3. Récompense de référence")
    for label, kw in (
        ("pas sain (112 mg/dL)", {}),
        ("hypo sévère 45 mg/dL, arrêt", {"terminated": True}),
        ("hypo sévère 45 mg/dL, horizon", {"truncated": True}),
    ):
        terms = R.compute_reward_step(45.0 if "45" in label else 112.0, **kw)
        print(f"  {label:<32s} total={terms.total:>10.3f}")

    hr("4. Anti-comportement dégénéré (24 h, trajectoires synthétiques)")
    for bg in (115.0, 180.0, 250.0, 300.0):
        total = float(np.sum(R.reward_series(np.full(288, bg))))
        print(f"  glycémie constante {bg:>5.1f} mg/dL -> cumul={total:>12.2f}")

    hr("5. Insuline active (IOB)")
    tracker = IOBTracker(IOBConfig())
    tracker.add_dose(4.0, time_min=0.0)
    for t in (0, 30, 60, 120, 240):
        print(f"  t={t:>3d} min -> IOB={tracker.iob(float(t)):.3f} U")

    hr("6. Observation")
    spec = ObservationSpec()
    obs = build_observation(
        np.linspace(110.0, 145.0, spec.k_cgm), 2.0, meal_features(NOMINAL_DAY, 450.0), 450.0, 0.1, spec
    )
    low, high = spec.bounds()
    print(f"  dimension={spec.dim}  blocs={spec.slice_sizes}")
    print(f"  dans les bornes : {bool(np.all(obs >= low) and np.all(obs <= high))}")
    print(f"  mode repas par défaut : {MealInfoMode.ANNOUNCED_ONLY.value}")

    hr("7. Dépendances optionnelles")
    for module in ("gymnasium", "simglucose"):
        try:
            __import__(module)
            print(f"  {module:<12s} : présent")
        except ImportError:
            print(f"  {module:<12s} : absent (tests d'interface correspondants ignorés)")

    split = json.loads((ROOT / "configs" / "split_patients.json").read_text(encoding="utf-8"))
    hr("8. Découpage des patients")
    print(f"  entraînement={len(split['train'])}  test non vu={len(split['test_unseen'])}")
    print(f"  recouvrement={len(set(split['train']) & set(split['test_unseen']))}")

    print("\nOK — socle cohérent (aucune conclusion de performance n'est tirée ici).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Réglage des contrôleurs de référence — **sur les patients d'entraînement uniquement**.

⚠️ Script **non exécuté** dans l'environnement de rédaction (pas de
``simglucose``, pas de réseau). Il est fourni prêt à l'emploi ; ses sorties
n'ont donc aucune valeur tant qu'il n'a pas tourné chez vous.

Règle du Lot 0, appliquée ici par construction
----------------------------------------------
* patients : uniquement ``split["train"]`` — les 9 patients jamais vus ne sont
  jamais instanciés par ce script ;
* scénarios : « nominal » + perturbations échantillonnées par
  ``sample_training_scenario``. Jamais ``configs/scenarios_test.json`` ;
* objectif : risque moyen de Magni (à minimiser) — un critère continu, donc
  plus stable qu'un TIR en plateau ; le TIR est reporté à titre informatif.

Usage ::

    python scripts/tune_baselines.py --controller pid --cohort adult --evals 30
    python scripts/tune_baselines.py --controller basal_bolus --cohort child --evals 20

Sortie : ``reports/tables/tuning_<controller>_<cohort>.csv``, triée par objectif.
Le meilleur jeu de paramètres doit ensuite être recopié **à la main** dans
``configs/controllers.json`` puis gelé (le script n'écrit jamais la config :
un réglage silencieux serait invisible dans l'historique).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.controllers.basal_bolus import BasalBolusController, BasalBolusParams  # noqa: E402
from src.controllers.pid import PIDController, PIDParams  # noqa: E402
from src.env.config import BackendKind, EnvConfig  # noqa: E402
from src.env.simglucose_wrapper import T1DSimEnv  # noqa: E402
from src.experiments.splits import load_train_patients  # noqa: E402
from src.mdp.meals import NOMINAL_DAY, MealSchedule  # noqa: E402
from src.mdp.risk_and_reward import magni_risk  # noqa: E402
from src.mdp.scenarios import carbs_announced_between, sample_training_scenario  # noqa: E402


def run_episode(controller: Any, patient: str, schedule: MealSchedule, seed: int) -> Dict[str, float]:
    """Déroule un épisode et renvoie les métriques utiles au réglage."""
    env = T1DSimEnv(EnvConfig(backend=BackendKind.SIMGLUCOSE, patient_name=patient, episode_days=1.0))
    dt = env.config.control_step_min
    try:
        obs, info = env.reset(seed=seed, options={"schedule": schedule, "patient_name": patient})
        del obs
        controller.reset()
        cgm_trace: List[float] = []
        time_min = env.config.start_time_min
        terminated = truncated = False
        while not (terminated or truncated):
            dose = controller.dose(
                float(info["cgm_mgdl"]),
                carbs_g=carbs_announced_between(schedule, time_min, dt),
                dt_min=dt,
                iob_u=float(info["iob_u"]),
            )
            _, _, terminated, truncated, info = env.step(np.asarray([dose], dtype=np.float32))
            cgm_trace.append(float(info["cgm_mgdl"]))
            time_min += dt
    finally:
        env.close()

    cgm = np.asarray(cgm_trace, dtype=float)
    return {
        "mean_risk": float(np.mean(np.asarray(magni_risk(cgm)))),
        "tir_pct": float(100.0 * np.mean((cgm >= 70.0) & (cgm <= 180.0))),
        "tbr54_pct": float(100.0 * np.mean(cgm < 54.0)),
        "mean_cgm": float(np.mean(cgm)),
        "n_steps": float(cgm.size),
    }


def sample_params(kind: str, ranges: Dict[str, List[float]], rng: np.random.Generator, base: Any) -> Any:
    """Tire un jeu de paramètres dans les plages déclarées, autour du défaut."""
    overrides: Dict[str, float] = {}
    for name in ("basal_u_per_h", "icr_g_per_u", "isf_mgdl_per_u") if kind == "basal_bolus" else ("kp", "ki", "kd"):
        low, high = ranges[name]
        overrides[name] = float(rng.uniform(low, high))
    return replace(base, **overrides)


def main() -> int:
    parser = argparse.ArgumentParser(description="Réglage des baselines sur l'ensemble d'entraînement.")
    parser.add_argument("--controller", choices=["pid", "basal_bolus"], default="pid")
    parser.add_argument("--cohort", choices=["adult", "adolescent", "child"], default="adult")
    parser.add_argument("--evals", type=int, default=20, help="nombre de jeux de paramètres tirés")
    parser.add_argument("--episodes-per-params", type=int, default=3, help="épisodes par jeu (patients/scénarios)")
    parser.add_argument("--seed", type=int, default=777, help="graine de réglage (configs/seeds.json)")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    config = json.loads((ROOT / "configs" / "controllers.json").read_text(encoding="utf-8"))
    ranges = config["ranges_to_tune_on_train_set"]
    block = config["cohorts"][args.cohort][args.controller]
    base = PIDParams(**block) if args.controller == "pid" else BasalBolusParams(**block)
    patients = load_train_patients(args.cohort)

    rows: List[Dict[str, Any]] = []
    for evaluation in range(args.evals):
        params = sample_params(args.controller, ranges, rng, base)
        metrics = []
        for episode in range(args.episodes_per_params):
            patient = patients[episode % len(patients)]
            schedule = NOMINAL_DAY if episode == 0 else sample_training_scenario(rng)[1]
            controller = PIDController(params) if args.controller == "pid" else BasalBolusController(params)
            metrics.append(run_episode(controller, patient, schedule, seed=int(rng.integers(0, 2**31 - 1))))
        row = {"eval": evaluation, "params": json.dumps(asdict(params), default=str)}
        for key in ("mean_risk", "tir_pct", "tbr54_pct", "mean_cgm"):
            row[key] = float(np.mean([m[key] for m in metrics]))
        rows.append(row)
        print(f"[{evaluation + 1}/{args.evals}] risque={row['mean_risk']:.3f} TIR={row['tir_pct']:.1f}% {row['params']}")

    out = ROOT / "reports" / "tables" / f"tuning_{args.controller}_{args.cohort}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: r["mean_risk"])
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best = rows[0]
    print(f"\nmeilleur : risque={best['mean_risk']:.3f} TIR={best['tir_pct']:.1f}%")
    print(f"paramètres : {best['params']}")
    print(f"écrit     : {out.relative_to(ROOT)}")
    print("\nRecopier ces paramètres dans configs/controllers.json, puis geler (scripts/freeze_configs.py --check).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
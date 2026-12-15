from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.controllers.basal_bolus import BasalBolusController, BasalBolusParams
from src.controllers.pid import PIDController, PIDParams
from src.env.config import BackendKind, EnvConfig
from src.env.simglucose_wrapper import T1DSimEnv
from src.experiments.splits import (
    assert_no_test_patient,
    cohort_of,
    load_test_patients,
    load_train_patients,
)
from src.mdp.meals import NOMINAL_DAY, MealSchedule
from src.mdp.risk_and_reward import hbgi, lbgi
from src.mdp.scenarios import carbs_announced_between


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_backend(backend: Any) -> BackendKind:
    if isinstance(backend, BackendKind):
        return backend
    key = str(backend).strip().lower()
    if key == "mock":
        return BackendKind.MOCK
    if key == "simglucose":
        return BackendKind.SIMGLUCOSE
    raise ValueError(f"Backend inconnu : {backend!r}")


def _build_controller(name: str, cohort_cfg: Dict[str, Any]):
    if name == "pid":
        return PIDController(PIDParams(**cohort_cfg["pid"]))
    if name == "basal_bolus":
        return BasalBolusController(BasalBolusParams(**cohort_cfg["basal_bolus"]))
    raise ValueError(f"Controleur inconnu : {name!r}")


def _patients_for_split(split_name: str, cohorts: List[str]) -> List[str]:
    if split_name == "train":
        selected: List[str] = []
        for c in cohorts:
            selected.extend(load_train_patients(c))
        assert_no_test_patient(selected)
        return selected
    if split_name == "test_unseen":
        all_test = load_test_patients()
        return [p for p in all_test if cohort_of(p) in cohorts]
    raise ValueError(f"Split inconnu : {split_name!r}")


def _resolve_schedule(env: T1DSimEnv) -> MealSchedule:
    sched = getattr(env, "schedule", None)
    if isinstance(sched, MealSchedule):
        return sched
    inner = getattr(env, "_schedule", None)
    if isinstance(inner, MealSchedule):
        return inner
    return NOMINAL_DAY


def _run_episode(
    patient: str,
    controller_name: str,
    cohort_cfg: Dict[str, Any],
    days: float,
    seed: int,
    backend: Any = BackendKind.SIMGLUCOSE,
) -> Dict[str, Any]:
    env_cfg = EnvConfig(
        episode_days=days,
        patient_name=patient,
        backend=_resolve_backend(backend),
    )
    env = T1DSimEnv(env_cfg)
    ctrl = _build_controller(controller_name, cohort_cfg)
    ctrl.reset()

    schedule = _resolve_schedule(env)
    obs, info = env.reset(seed=seed)
    terminated = False
    truncated = False
    elapsed_min = 0.0

    bgs: List[float] = []
    rewards: List[float] = []
    doses: List[float] = []

    while not (terminated or truncated):
        dt_min = float(getattr(getattr(env, "config", env_cfg), "control_step_min", 5.0))
        cgm = float(info.get("cgm_mgdl", info.get("bg_mgdl", obs[0])))
        carbs = float(carbs_announced_between(schedule, elapsed_min, dt_min))
        iob = float(info.get("iob_u", 0.0))

        dose_u = float(ctrl.dose(cgm, carbs_g=carbs, dt_min=dt_min, iob_u=iob))
        obs, reward, terminated, truncated, info = env.step(
            np.array([dose_u], dtype=np.float32)
        )

        bg_val = float(info.get("cgm_mgdl", info.get("bg_mgdl", cgm)))
        bgs.append(bg_val)
        rewards.append(float(reward))
        doses.append(float(info.get("dose_u", dose_u)))
        elapsed_min += dt_min

    env.close()
    bg_arr = np.asarray(bgs, dtype=np.float64)
    tir = float(np.mean((bg_arr >= 70.0) & (bg_arr <= 180.0)) * 100.0) if bg_arr.size else 0.0
    tbr = float(np.mean(bg_arr < 70.0) * 100.0) if bg_arr.size else 0.0
    tar = float(np.mean(bg_arr > 180.0) * 100.0) if bg_arr.size else 0.0

    return {
        "split": "",
        "cohort": cohort_of(patient),
        "patient": patient,
        "controller": controller_name,
        "seed": seed,
        "steps": len(bgs),
        "terminated": terminated,
        "truncated": truncated,
        "reward_sum": float(np.sum(rewards)),
        "cgm_mean": float(np.mean(bg_arr)) if bg_arr.size else 0.0,
        "tir_70_180_pct": tir,
        "tbr_lt70_pct": tbr,
        "tar_gt180_pct": tar,
        "lbgi": float(lbgi(bg_arr)) if bg_arr.size else 0.0,
        "hbgi": float(hbgi(bg_arr)) if bg_arr.size else 0.0,
        "total_insulin_u": float(np.sum(doses)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation des controleurs de reference.")
    parser.add_argument("--split", choices=["train", "test_unseen"], default="train")
    parser.add_argument(
        "--controllers",
        nargs="+",
        choices=["pid", "basal_bolus"],
        default=["pid", "basal_bolus"],
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        choices=["adult", "adolescent", "child"],
        default=["adult", "adolescent", "child"],
    )
    parser.add_argument(
        "--backend",
        choices=["simglucose", "mock"],
        default="simglucose",
    )
    parser.add_argument("--days", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    controllers_cfg = _load_json(ROOT / "configs" / "controllers.json")
    cohorts_map = controllers_cfg["cohorts"]
    patients = _patients_for_split(args.split, args.cohorts)

    rows: List[Dict[str, Any]] = []
    for ctrl_name in args.controllers:
        for patient in patients:
            c_name = cohort_of(patient)
            row = _run_episode(
                patient,
                ctrl_name,
                cohorts_map[c_name],
                days=args.days,
                seed=args.seed,
                backend=_resolve_backend(args.backend),
            )
            row["split"] = args.split
            rows.append(row)

    if not rows:
        raise RuntimeError("Aucun episode evalue : verifiez --split et --cohorts.")

    out_path = args.out or (ROOT / "reports" / "tables" / f"eval_baselines_{args.split}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Ecrit :", out_path, len(rows), "lignes")


if __name__ == "__main__":
    main()
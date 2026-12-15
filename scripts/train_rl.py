from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env.config import ActionMode, BackendKind, EnvConfig
from src.env.simglucose_wrapper import T1DSimEnv
from src.experiments.splits import assert_no_test_patient, load_train_patients


def _collect_train_patients(cohorts: List[str]) -> List[str]:
    patients: List[str] = []
    for c in cohorts:
        patients.extend(load_train_patients(c))
    assert_no_test_patient(patients)
    return patients


def _build_model(algo: str, env: Monitor, seed: int):
    if algo == "ppo":
        return PPO("MlpPolicy", env, seed=seed, verbose=0)
    if algo == "sac":
        return SAC("MlpPolicy", env, seed=seed, verbose=0)
    raise ValueError(f"Algorithme non supporte : {algo!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement RL sur T1DSimEnv.")
    parser.add_argument(
        "--algo",
        choices=["sac", "ppo"],
        default="sac",
        help="Algorithme RL a entrainer.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        choices=["adult", "adolescent", "child"],
        default=["adult"],
    )
    parser.add_argument(
        "--action-mode",
        choices=["direct", "residual"],
        default="residual",
    )
    parser.add_argument(
        "--backend",
        choices=["simglucose", "mock"],
        default="simglucose",
    )
    parser.add_argument("--days", type=float, default=1.0)
    parser.add_argument("--timesteps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rl_smoke"))
    args = parser.parse_args()

    train_patients = _collect_train_patients(args.cohorts)
    action_mode = ActionMode.RESIDUAL if args.action_mode == "residual" else ActionMode.DIRECT
    backend_kind = BackendKind.SIMGLUCOSE if args.backend == "simglucose" else BackendKind.MOCK

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = None
    total_patients = len(train_patients)

    for idx, patient in enumerate(train_patients, start=1):
        t0 = time.perf_counter()
        print(
            f"[{idx}/{total_patients}] Patient {patient} | {args.algo.upper()} | {args.timesteps} pas ({args.action_mode})...",
            flush=True,
        )
        env_cfg = EnvConfig(
            patient_name=patient,
            episode_days=args.days,
            action_mode=action_mode,
            backend=backend_kind,
            seed=args.seed + idx,
        )
        env = Monitor(T1DSimEnv(env_cfg))
        if model is None:
            model = _build_model(args.algo, env, seed=args.seed)
        else:
            model.set_env(env)
        model.learn(total_timesteps=args.timesteps, reset_num_timesteps=(idx == 1))
        env.close()

        elapsed = time.perf_counter() - t0
        ckpt_path = args.out_dir / f"ckpt_{args.algo}_{idx:02d}_{patient.replace('#', '_')}.zip"
        model.save(str(ckpt_path))
        print(f"  Terminé en {elapsed:.1f}s -> checkpoint : {ckpt_path}", flush=True)

    assert model is not None
    save_path = args.out_dir / f"{args.algo}_{args.action_mode}_{'_'.join(args.cohorts)}.zip"
    model.save(str(save_path))
    print("Modèle sauvegardé :", save_path, flush=True)


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env.config import ActionMode, EnvConfig
from src.env.simglucose_wrapper import T1DSimEnv
from src.experiments.splits import assert_no_test_patient, load_train_patients


def _collect_train_patients(cohorts: List[str]) -> List[str]:
    patients: List[str] = []
    for c in cohorts:
        patients.extend(load_train_patients(c))
    assert_no_test_patient(patients)
    return patients


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement RL sur T1DSimEnv.")
    parser.add_argument("--cohorts", nargs="+", choices=["adult", "adolescent", "child"], default=["adult"])
    parser.add_argument("--action-mode", choices=["direct", "residual"], default="residual")
    parser.add_argument("--days", type=float, default=1.0)
    parser.add_argument("--timesteps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rl_smoke"))
    args = parser.parse_args()

    train_patients = _collect_train_patients(args.cohorts)
    action_mode = ActionMode.RESIDUAL if args.action_mode == "residual" else ActionMode.DIRECT

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = None
    total_patients = len(train_patients)

    for idx, patient in enumerate(train_patients, start=1):
        t0 = time.perf_counter()
        print(
            f"[{idx}/{total_patients}] Patient {patient} | {args.timesteps} pas ({args.action_mode})...",
            flush=True,
        )
        env_cfg = EnvConfig(
            patient_name=patient,
            episode_days=args.days,
            action_mode=action_mode,
            seed=args.seed + idx,
        )
        env = Monitor(T1DSimEnv(env_cfg))
        if model is None:
            model = SAC("MlpPolicy", env, seed=args.seed, verbose=0)
        else:
            model.set_env(env)
        model.learn(total_timesteps=args.timesteps, reset_num_timesteps=(idx == 1))
        env.close()

        elapsed = time.perf_counter() - t0
        ckpt_path = args.out_dir / f"ckpt_{idx:02d}_{patient.replace('#', '_')}.zip"
        model.save(str(ckpt_path))
        print(f"  Terminé en {elapsed:.1f}s -> checkpoint : {ckpt_path}", flush=True)

    assert model is not None
    save_path = args.out_dir / f"sac_{args.action_mode}_{'_'.join(args.cohorts)}.zip"
    model.save(str(save_path))
    print("Modèle sauvegardé :", save_path, flush=True)


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from stable_baselines3 import PPO, SAC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env.config import ActionMode, BackendKind, EnvConfig
from src.env.simglucose_wrapper import T1DSimEnv
from src.experiments.splits import cohort_of, load_test_patients
from src.mdp.risk_and_reward import hbgi, lbgi


def _resolve_model_path(
    cohort: str,
    algo: str = "sac",
    action_mode: ActionMode = ActionMode.RESIDUAL,
    runs_dir: Optional[Path] = None,
) -> Path:
    mode_str = action_mode.value if isinstance(action_mode, ActionMode) else str(action_mode)
    search_dirs: List[Path] = []
    if runs_dir is not None:
        search_dirs.append(runs_dir)
    search_dirs.extend([
        ROOT / "runs" / f"{algo}_{mode_str}_{cohort}",
        ROOT / "runs" / f"{algo}_{cohort}",
        ROOT / "runs",
    ])

    for base in search_dirs:
        candidates = [
            base / f"{algo}_{mode_str}_{cohort}.zip",
            base / f"{algo}_{cohort}.zip",
            base / f"sac_{mode_str}_{cohort}.zip" if algo == "sac" else base / f"ppo_{mode_str}_{cohort}.zip",
        ]
        for cand in candidates:
            if cand.exists():
                return cand

        # Repli sur le dernier checkpoint de la cohorte si l'archive finale n'existe pas
        ckpts = sorted(base.glob(f"ckpt_{algo}_*_{cohort}_*.zip"))
        if not ckpts:
            ckpts = sorted(base.glob(f"ckpt_*_{cohort}_*.zip"))
        if ckpts:
            return ckpts[-1]

    raise FileNotFoundError(
        f"Aucun modele {algo.upper()} trouve pour la cohorte '{cohort}' dans {search_dirs[0]}"
    )


def _load_model(path: Path, algo: str):
    if algo == "ppo":
        return PPO.load(str(path))
    if algo == "sac":
        return SAC.load(str(path))
    raise ValueError(f"Algorithme non supporte : {algo!r}")


def _run_episode(
    model: Any,
    algo: str,
    action_mode: ActionMode,
    patient: str,
    days: float = 1.0,
    seed: int = 0,
) -> Dict[str, Any]:
    env_cfg = EnvConfig(
        episode_days=days,
        patient_name=patient,
        action_mode=action_mode,
        backend=BackendKind.SIMGLUCOSE,
    )
    env = T1DSimEnv(env_cfg)
    obs, info = env.reset(seed=seed)
    terminated = False
    truncated = False

    bgs: List[float] = []
    rewards: List[float] = []
    doses: List[float] = []

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        bg_val = float(info.get("cgm_mgdl", info.get("bg_mgdl", obs[0])))
        bgs.append(bg_val)
        rewards.append(float(reward))
        doses.append(float(info.get("dose_u", 0.0)))

    env.close()
    bg_arr = np.asarray(bgs, dtype=np.float64)
    mode_str = action_mode.value if isinstance(action_mode, ActionMode) else str(action_mode)

    return {
        "split": "test_unseen",
        "cohort": cohort_of(patient),
        "patient": patient,
        "controller": f"{algo}_{mode_str}",
        "algo": algo,
        "seed": seed,
        "steps": len(bgs),
        "terminated": terminated,
        "truncated": truncated,
        "reward_sum": float(np.sum(rewards)),
        "cgm_mean": float(np.mean(bg_arr)) if bg_arr.size else 0.0,
        "tir_70_180_pct": float(np.mean((bg_arr >= 70.0) & (bg_arr <= 180.0)) * 100.0) if bg_arr.size else 0.0,
        "tbr_lt70_pct": float(np.mean(bg_arr < 70.0) * 100.0) if bg_arr.size else 0.0,
        "tar_gt180_pct": float(np.mean(bg_arr > 180.0) * 100.0) if bg_arr.size else 0.0,
        "lbgi": float(lbgi(bg_arr)) if bg_arr.size else 0.0,
        "hbgi": float(hbgi(bg_arr)) if bg_arr.size else 0.0,
        "total_insulin_u": float(np.sum(doses)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation des agents RL (SAC / PPO).")
    parser.add_argument(
        "--algo",
        choices=["sac", "ppo"],
        default="sac",
        help="Algorithme RL a evaluer.",
    )
    parser.add_argument(
        "--action-mode",
        choices=["direct", "residual"],
        default="residual",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        choices=["adult", "adolescent", "child"],
        default=["adult", "adolescent", "child"],
    )
    parser.add_argument("--days", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Dossier contenant le modele (ex. runs\\test_ppo).",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    action_mode = ActionMode.RESIDUAL if args.action_mode == "residual" else ActionMode.DIRECT
    models = {
        c: _load_model(
            _resolve_model_path(c, algo=args.algo, action_mode=action_mode, runs_dir=args.runs_dir),
            algo=args.algo,
        )
        for c in args.cohorts
    }

    patients = [p for p in load_test_patients() if cohort_of(p) in args.cohorts]
    rows = [
        _run_episode(
            models[cohort_of(p)],
            algo=args.algo,
            action_mode=action_mode,
            patient=p,
            days=args.days,
            seed=args.seed,
        )
        for p in patients
    ]

    default_out = ROOT / "reports" / "tables" / f"eval_{args.algo}_test_unseen.csv"
    out_path = args.out or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Écrit : {out_path} ({len(rows)} lignes)")


if __name__ == "__main__":
    main()
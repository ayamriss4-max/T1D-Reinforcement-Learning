from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env.config import ActionMode, EnvConfig
from src.env.simglucose_wrapper import T1DSimEnv
from src.experiments.splits import cohort_of, load_test_patients


def _resolve_model_path(cohort: str) -> Path:
    base = ROOT / "runs" / f"sac_residual_{cohort}"
    final_zip = base / f"sac_residual_{cohort}.zip"
    if final_zip.exists():
        return final_zip
    return base / f"ckpt_07_{cohort}_007.zip"


def _run_episode(model: SAC, patient: str, days: float = 1.0, seed: int = 0) -> Dict[str, Any]:
    env_cfg = EnvConfig(
        episode_days=days,
        patient_name=patient,
        action_mode=ActionMode.RESIDUAL,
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
    return {
        "split": "test_unseen",
        "cohort": cohort_of(patient),
        "patient": patient,
        "controller": "sac_residual",
        "seed": seed,
        "steps": len(bgs),
        "terminated": terminated,
        "truncated": truncated,
        "reward_sum": float(np.sum(rewards)),
        "cgm_mean": float(np.mean(bg_arr)) if bg_arr.size else 0.0,
        "tir_70_180_pct": float(np.mean((bg_arr >= 70.0) & (bg_arr <= 180.0)) * 100.0) if bg_arr.size else 0.0,
        "tbr_lt70_pct": float(np.mean(bg_arr < 70.0) * 100.0) if bg_arr.size else 0.0,
        "tar_gt180_pct": float(np.mean(bg_arr > 180.0) * 100.0) if bg_arr.size else 0.0,
        "total_insulin_u": float(np.sum(doses)),
    }


def main() -> None:
    models = {c: SAC.load(str(_resolve_model_path(c))) for c in ("adult", "adolescent", "child")}
    rows = [_run_episode(models[cohort_of(p)], p) for p in load_test_patients()]

    out_path = ROOT / "reports" / "tables" / "eval_rl_test_unseen.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Écrit : {out_path} ({len(rows)} lignes)")


if __name__ == "__main__":
    main()
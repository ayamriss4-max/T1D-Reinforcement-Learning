"""Exécute un épisode complet et affiche un bilan (démonstration du Lot 1).

Usage ::

    python scripts/demo_episode.py                        # backend mock, politique « zéro insuline »
    python scripts/demo_episode.py --policy random        # agent uniforme
    python scripts/demo_episode.py --backend simglucose --patient adult#001 --days 1
    python scripts/demo_episode.py --plot reports/figures/demo_episode.png

Le backend ``mock`` sert à vérifier le câblage sans simulateur ; seuls les
résultats ``--backend simglucose`` sont recevables dans un rapport (et encore :
ils restent *in silico*, sans portée thérapeutique).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.env.simglucose_wrapper import (  # noqa: E402
    BackendKind,
    EnvConfig,
    T1DSimEnv,
)
from src.mdp.risk_and_reward import GLUCOSE_OPTIMAL_MGDL, hbgi, lbgi  # noqa: E402

# TIR/TBR/TAR : définition provisoire pour la démonstration. La version
# officielle, avec tests sur courbes synthétiques, est celle du Lot 7
# (src/metrics/) ; ne pas dupliquer la logique ailleurs après son arrivée.
_RANGE = (70.0, 180.0)


def tir(trend: np.ndarray) -> float:
    return float(np.mean((trend >= _RANGE[0]) & (trend <= _RANGE[1])))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Épisode de démonstration T1D-RL (in silico).")
    parser.add_argument("--backend", choices=["mock", "simglucose"], default="mock")
    parser.add_argument("--patient", default="adult#001", help="nom simglucose (ignoré par le backend mock)")
    parser.add_argument("--days", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1001, help="voir configs/seeds.json")
    parser.add_argument("--policy", choices=["zero", "random"], default="zero",
                        help="zero = jamais d'insuline ; random = agent uniforme")
    parser.add_argument("--action-mode", choices=["direct", "residual"], default="direct")
    parser.add_argument("--plot", default=None, help="chemin PNG optionnel de la courbe de CGM")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = EnvConfig(
        backend=BackendKind(args.backend),
        patient_name=args.patient,
        episode_days=args.days,
        seed=args.seed,
    )
    env = T1DSimEnv(config)
    rng = np.random.default_rng(args.seed)

    obs, info = env.reset(seed=args.seed)
    cgm_trace, reward_trace, dose_trace, iob_trace = [], [], [], []
    terminated = truncated = False
    reason = ""

    while not (terminated or truncated):
        if args.policy == "zero":
            action = np.zeros(1, dtype=np.float32)
        else:
            action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        cgm_trace.append(info["cgm_mgdl"])
        reward_trace.append(reward)
        dose_trace.append(info["dose_u"])
        iob_trace.append(info["iob_u"])
        reason = info.get("terminated_reason", "")
    env.close()

    cgm = np.asarray(cgm_trace, dtype=float)
    doses = np.asarray(dose_trace, dtype=float)
    steps = len(cgm_trace)
    horizon = config.horizon_steps

    print(f"\n=== Épisode {config.patient_name} | backend={args.backend} | politique={args.policy} ===")
    print(f"pas              : {steps} / {horizon} (pas de {config.control_step_min:.0f} min)")
    print(f"arrêt            : {'truncated (limite de durée)' if truncated else f'terminated ({reason})'}")
    print(f"récompense cumulée: {float(np.sum(reward_trace)):>10.3f}  (moyenne {float(np.mean(reward_trace)):.4f}/pas)")
    print(f"CGM              : min {cgm.min():.1f} | moy {cgm.mean():.1f} | max {cgm.max():.1f} mg/dL")
    print(f"LBGI / HBGI      : {lbgi(cgm):.3f} / {hbgi(cgm):.3f}")
    print(f"TIR 70-180       : {100.0 * tir(cgm):.1f} %")
    print(f"insuline totale  : {doses.sum():.2f} U  (IOB finale {iob_trace[-1]:.2f} U)")
    print(f"cible implicite  : {GLUCOSE_OPTIMAL_MGDL:.1f} mg/dL (minimum du risque de Magni)")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out = ROOT / args.plot
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        axes[0].plot(cgm, label="CGM", color="tab:blue")
        axes[0].axhspan(_RANGE[0], _RANGE[1], color="tab:green", alpha=0.15, label="cible 70-180")
        axes[0].axhline(GLUCOSE_OPTIMAL_MGDL, color="gray", ls=":", label="optimum Magni")
        axes[0].set_ylabel("glycémie (mg/dL)")
        axes[0].legend(loc="upper right")
        axes[1].step(np.arange(steps), doses, where="post", color="tab:red", label="dose (U/pas)")
        axes[1].set_ylabel("insuline (U)")
        axes[1].set_xlabel("pas de 5 min")
        fig.suptitle(f"T1D-RL — {config.patient_name} ({args.backend}, politique {args.policy}) — in silico")
        fig.tight_layout()
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f"figure           : {out.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
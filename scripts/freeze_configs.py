"""Figement et contrôle des configurations par défaut (Lot 0).

Pourquoi ce script existe : les valeurs par défaut des dataclasses **sont** la
source de vérité du code. Les dupliquer à la main dans un JSON créerait deux
sources divergentes — exactement le genre d'erreur qui rend deux campagnes
incomparables sans que personne ne le voie. Ce script exporte donc les
dataclasses telles qu'elles sont, et inversement vérifie qu'aucun fichier figé
ne diverge du code.

Usage ::

    python scripts/freeze_configs.py            # écrit configs/env.json et configs/reward.json
    python scripts/freeze_configs.py --check    # échoue (code 1) si les fichiers diffèrent du code

Le mode ``--check`` est prévu pour être appelé dans l'intégration continue et
avant chaque campagne : toute modification silencieuse d'un défaut doit être
visible.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from enum import Enum
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env.config import EnvConfig  # noqa: E402
from src.mdp.risk_and_reward import RewardConfig  # noqa: E402

TARGETS: Dict[str, type] = {
    "configs/env.json": EnvConfig,
    "configs/reward.json": RewardConfig,
}


def _json_default(value: Any) -> Any:
    """Les enums sont sérialisés par leur valeur ; le reste doit déjà être JSON-natif."""
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Type non sérialisable : {type(value)!r}")


def dump(dataclass_obj: Any) -> Dict[str, Any]:
    """Convertit une instance de dataclass en dictionnaire JSON-compatible."""
    raw = json.dumps(dataclasses.asdict(dataclass_obj), default=_json_default)
    return json.loads(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Figement / contrôle des configurations du projet.")
    parser.add_argument("--check", action="store_true", help="ne pas écrire, échouer si un fichier diverge")
    args = parser.parse_args()

    failures = []
    for relative, cls in TARGETS.items():
        path = ROOT / relative
        expected = dump(cls())
        if args.check:
            if not path.exists():
                failures.append(f"{relative} : fichier absent (lancer sans --check)")
                continue
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                failures.append(f"{relative} : JSON invalide ({exc})")
                continue
            if current != expected:
                failures.append(f"{relative} : diverge du code (config modifiée ?)")
            else:
                print(f"OK   {relative} : identique aux défauts du code")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"écrit {relative} ({len(expected)} clés racines, {cls.__name__})")

    if failures:
        print("\nÉCHEC :", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("\nConfigurations conformes au code — campagne utilisable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
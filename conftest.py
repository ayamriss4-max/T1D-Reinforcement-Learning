"""Configuration racine de ``pytest``.

Rend le dépôt importable depuis la racine (``src`` est un paquet du dépôt, il
n'est pas installé dans ``site-packages``). Le même réglage est déclaré dans
``pyproject.toml`` ; ce fichier sert aux environnements qui n'honorent pas
``pythonpath``.
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
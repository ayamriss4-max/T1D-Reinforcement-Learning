"""Paquet ``src`` du projet contrôle glycémique T1D par apprentissage par renforcement (in silico).

Arborescence (Lots 0 -> 10) :

- ``src.env``      : wrapper Gymnasium autour de simglucose et construction de l'observation.
- ``src.mdp``      : spécification formelle du MDP (récompense, risque, IOB, repas).
- ``src.controllers`` : Basal-Bolus et PID de référence (Lot 3).
- ``src.agents``   : PPO, SAC, PPO récurrent (Lot 5).
- ``src.safety``   : shield de sécurité et ablations (Lot 6).
- ``src.metrics``  : TIR/TBR/TAR, LBGI/HBGI, tests statistiques (Lot 7-8).
- ``src.experiments`` : scripts de reproduction et tableaux/figures (Lots 5, 8, 10).

Conventions communes du dépôt
-----------------------------
* unités : glycémies en ``mg/dL``, doses d'insuline en ``U`` (unités),
  temps en ``minutes`` depuis le début de l'épisode ou depuis minuit.
* graines : voir ``configs/seeds.json`` ; toute expérience doit fixer la graine
  avant instanciation du backend et du générateur d'aléa de Gymnasium.
* provenance : aucun résultat de ce dépôt n'a de portée clinique ; tout est
  simulé avec ``simglucose`` (modèle Hovorka).
"""

from __future__ import annotations

__all__ = ["env", "mdp", "controllers", "agents", "safety", "metrics", "experiments"]
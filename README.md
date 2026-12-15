# T1D-RL — Contrôle glycémique du diabète de type 1 par apprentissage par renforcement

Projet académique de 4e année (spécialité Data / Modélisation Informatique et Scientifique),
encadré par un binôme/trinôme sur les lots 0 à 10.

> ⚠️ **Tout est *in silico*.** Les patients sont virtuels (`simglucose`).
> Aucun résultat de ce dépôt n'a de portée thérapeutique. Un contrôleur issu de ce
> travail ne doit jamais piloter une pompe réelle sans validation clinique, gestion
> des risques et conformité réglementaire (Lot 9).

> 🔎 **Modèle physiologique — à trancher sur le paquet installé.** L'énoncé
> reprend la composition du jeu de validation UVA/Padova (10 adultes, 10
> adolescents, 10 enfants), alors que `simglucose` est généralement décrit par
> son auteur comme reposant sur le modèle de Hovorka. C'est une
> **hypothèse** tant que la version épinglée n'est pas installée :
>
> ```bash
> python -c "import simglucose, inspect, pathlib; print(pathlib.Path(inspect.getsourcefile(simglucose)).parent)"
> # puis lire README.md et patient/params.py du paquet pour identifier le modèle cité
> ```
>
> Une fois tranché : harmoniser ce fichier, les docstrings de `src/` et le
> rapport, et consigner le **commit** épinglé. `MockBackend` est un modèle jouet
> à deux compartiments, sans rapport avec l'un ni l'autre : il ne doit jamais
> être cité comme « le modèle » du projet.

---

## 1. Arborescence

```
t1d_rl/
├── configs/
│   ├── split_patients.json      # Lot 0 : 21 patients train / 9 jamais vus, par cohorte
│   ├── seeds.json               # Lot 0 : graines d'entraînement, de tuning et d'évaluation
│   ├── env.json                 # défauts du protocole, exportés par scripts/freeze_configs.py
│   ├── reward.json              # poids de récompense, idem (contrôle de dérive avant campagne)
│   ├── scenarios_train.json     # Lot 2 : familles de perturbations d'entraînement
│   ├── scenarios_test.json      # Lot 2 : 9 scénarios de test FIGÉS
│   └── controllers.json         # Lot 3 : paramètres Basal-Bolus et PID par cohorte
├── src/
│   ├── env/
│   │   ├── config.py            # EnvConfig + enums (importable sans gymnasium)
│   │   ├── observation.py       # Lot 4 : encodage de l'état (NumPy pur, testable hors ligne)
│   │   └── simglucose_wrapper.py# Lot 1 : gymnasium.Env + backends (simglucose / mock)
│   ├── mdp/
│   │   ├── risk_and_reward.py   # Lot 4 : Magni, LBGI/HBGI, récompense
│   │   ├── iob.py               # Lot 4 : insuline active estimée
│   │   ├── meals.py             # Lot 2 : calendrier des repas et annonce
│   │   └── scenarios.py         # Lot 2 : perturbations, scénarios figés, échantillonnage
│   ├── controllers/             # Lot 3 : base.py, basal_bolus.py, pid.py
│   ├── agents/                  # Lot 5 : PPO, SAC, PPO récurrent
│   ├── safety/                  # Lot 6 : shield et ablations
│   ├── metrics/                 # Lot 7 : TIR/TBR/TAR, bootstrap, Wilcoxon
│   └── experiments/splits.py    # Lots 0/8 : listes de patients + garde-fou anti-fuite
├── tests/
│   ├── test_risk_and_reward.py  # 20 tests
│   ├── test_scenarios.py        # 28 tests
│   ├── test_controllers.py      # 22 tests
│   ├── test_iob.py              # 11 tests
│   ├── test_observation.py      # 13 tests
│   ├── test_meals.py            # 12 tests
│   ├── test_wrapper.py          # 21 tests (backend mock)
│   ├── test_split_config.py     # 5 tests
│   ├── test_splits.py           # 7 tests
│   └── integration/             # 30 patients simglucose (marqué "slow")
├── scripts/
│   ├── validate_step0.py        # validation hors ligne, sans pytest
│   ├── freeze_configs.py        # exporte / contrôle configs/env.json et reward.json
│   ├── tune_baselines.py        # Lot 3 : réglage des baselines (patients train uniquement)
│   └── demo_episode.py          # un épisode complet + figure
├── reports/{figures,tables}/    # sorties (non versionnées)
├── requirements.txt
└── pyproject.toml
```

Chaque module a une **frontière de dépendance explicite** : `mdp/` ne connaît ni
Gymnasium ni `simglucose`, `env/observation.py` non plus. C'est ce qui permet aux
trois membres de travailler en parallèle et de tester sans simulateur installé.

## 2. Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .            # optionnel : rend `src` importable partout
```

Si `pip install simglucose` échoue (le paquet n'est pas toujours à jour sur PyPI),
installer la version épinglée depuis le dépôt officiel (licence MIT) et **consigner
le commit** dans le README de reproductibilité (Lot 10).

## 3. Contrat du MDP

### 3.1 Observation — `Box(float32, (21,))`

| Bloc | Dim. | Contenu | Normalisation |
|---|---|---|---|
| `cgm` | 12 | k = 12 dernières mesures CGM (1 h à 5 min) | `(BG − 140)/60`, écrêté ±3 |
| `slope` | 1 | tendance CGM par régression linéaire | mg/dL/min ÷ 2, écrêté ±3 |
| `iob` | 1 | insuline active estimée depuis les doses | ÷ 10 U, écrêtée à 3, ≥ 0 |
| `meal` | 4 | dernier repas (glucides, ancienneté), prochain repas (glucides, délai) | ÷ 100 g, ÷ 240 min et ÷ 180 min |
| `tod` | 2 | heure du jour cyclique | `sin`, `cos` (période 1440 min) |
| `act` | 1 | dernière dose exécutée | ÷ dose max |

L'absence d'information est encodée par `0`, **jamais par `NaN`**.
`MealInfoMode` règle ce que l'agent voit : `NONE` (aucune annonce),
`ANNOUNCED_ONLY` (défaut, réaliste), `ORACLE` (borne supérieure, réservée aux ablations).

### 3.2 Action — `Box(float32, (1,))`

| Mode | Espace | Dose exécutée |
|---|---|---|
| `DIRECT` (défaut) | `[0, 3]` U par pas de 5 min | `clip(a, 0, 3)` |
| `RESIDUAL` | `[-0.5, +0.5]` U | `clip(u_ref + a, 0, 3)` avec `u_ref = basale_U/h × (5/60)` |

La dose est répartie uniformément sur les sous-pas internes du simulateur (1 min) :
c'est une pompe à débit continu arbitrée toutes les 5 minutes.

### 3.3 Récompense

```
r_t = − w_risk · risk(BG_{t+1})                     risk = 10 · f(BG)², f = 1.509·(ln BG^1.084 − 5.381)
      − w_severe_hypo · 1[BG < 54]
      − w_termination · 1[épisode terminé pour raison médicale]
      − w_action · (u_t / u_max)²                    (variante MAGNI_SMOOTH, défaut w_action = 0)
```

* `risk(BG)` vaut ≈ 0 à 112.5 mg/dL, ≈ 7.8 à 70 et 180 mg/dL, ≈ 36 à 40 mg/dL, ≈ 100 à 600 mg/dL.
* La troncature par limite de durée **n'est pas pénalisée** (sinon l'agent apprend
  à provoquer un arrêt pour réduire la somme actualisée).
* `compute_reward_step` renvoie une décomposition (`RewardBreakdown`) journalisée
  dans `info["reward_terms"]` : indispensable pour l'ablation « les pénalités servent-elles ? ».

### 3.4 Terminaison

`terminated` si le signal de contrôle < 40 mg/dL ou > 600 mg/dL, ou si le backend
s'arrête ; `truncated` à l'horizon (`episode_days`, 1 à 3 jours).

## 4. Scénarios de repas (Lot 2)

Cinq familles de perturbations, implémentées dans `src/mdp/scenarios.py` :

| Famille | Effet | Exemple du jeu de test |
|---|---|---|
| `shift_min` | décale le repas cible, écrété sur `[0, 1440[` | `breakfast_minus_60` |
| `carbs_scale` | multiplie glucides réels **et** annoncés | `lunch_carbs_minus_40` (×0.6) |
| `skip_meal` | supprime un repas | `skip_lunch` |
| `add_unannounced_snack` | collation `announced=False` | `unannounced_snack_14h` (35 g à 14:00) |
| `count_error` | change l'annonce, pas la vérité terrain | `breakfast_undercounted_70` (×0.7) |

Deux jeux de données, **jamais mélangés** :

* `configs/scenarios_train.json` — familles à échantillonner à chaque épisode
  (`sample_training_scenario`, déterministe par graine) ;
* `configs/scenarios_test.json` — **9 scénarios figés**, dont `hard_day` qui cumule
  toutes les familles. Ce sont eux qui mesurent la généralisation ; les modifier
  après avoir vu un résultat invalide la mesure.

Le signal que voient contrôleurs et agents s'appelle
`carbs_announced_between(schedule, t, dt)` : seuls les repas **annoncés**, en
quantité **déclarée**, sont visibles. Une collation non annoncée n'y figure jamais.

## 5. Contrôleurs de référence (Lot 3)

Deux baselines, interface commune `dose(cgm_mgdl, *, carbs_g, dt_min, iob_u) -> U/pas` :

**Basal-Bolus** (`src/controllers/basal_bolus.py`)
`basale + bolus(étalé sur 30 min) + correction` avec
`correction = max(0, (BG − cible)/ISF − IOB)`. La soustraction de l'IOB empêche
de redemander la correction déjà délivrée ; un seuil de garde arrête la
correction sous 90 mg/dL.

**PID** (`src/controllers/pid.py`)
`u = clip(ff + Kp·e + Ki·Σe + Kd·Δe, 0, u_max)` avec **anti-emballement
conditionnel** : l'intégrale ne s'accumule pas quand la sortie est déjà saturée
dans le sens de l'erreur, plus un bornage redondant du terme intégral. Le PID
n'utilise ni les repas ni l'IOB — c'est la baseline aveugle aux événements, à
comparer à un agent qui les voit.

Paramètres par cohorte dans `configs/controllers.json`, **valeurs de départ non
réglées**. Le réglage se fait avec :

```bash
python scripts/tune_baselines.py --controller pid --cohort adult --evals 30
```

Ce script n'utilise que `split["train"]` (assertion d'exécution dans
`src/experiments/splits.py`) et le scénario nominal plus des perturbations
d'entraînement. **Il n'a pas été exécuté ici** (pas de `simglucose` dans
l'environnement de rédaction) : il faut le faire courir, recopier le meilleur jeu
dans `configs/controllers.json`, puis geler.

## 6. Exécution — trois commandes

```bash
cd t1d_rl
pip install -r requirements.txt
python scripts/demo_episode.py --plot reports/figures/demo_episode.png
```

Le backend par défaut est `mock` (modèle jouet, sans `simglucose`), mais le
wrapper reste un `gymnasium.Env` : `gymnasium` est donc **toujours** requis, même
pour le mock. Pour le vrai simulateur :
`python scripts/demo_episode.py --backend simglucose --patient adult#001`.

Exemple de sortie **réellement obtenue** sur le mock, politique « zéro
insuline », graine 1001 : 288 pas, CGM moyenne 233.5 mg/dL, TIR 12.5 %,
récompense cumulée −5571.0. Ce n'est **pas** un résultat physiologique : le
backend jouet ne sert qu'à vérifier le câblage.

### Tests

```bash
pytest -q                          # 61 tests sans simulateur, 82 avec gymnasium
pytest -m slow tests/integration    # 30 patients simglucose (long)
python scripts/validate_step0.py    # validation hors ligne sans pytest
python scripts/freeze_configs.py --check   # échoue si un défaut a bougé sans le savoir
```

Avant **chaque** campagne, lancez `freeze_configs.py --check` : il compare
`configs/env.json` et `configs/reward.json` aux valeurs par défaut du code. Une
modification silencieuse d'un défaut invalide les courbes d'apprentissage
existentes — autant la voir échouer en clair.

| Bloc | Tests | Sans `gymnasium` | Avec `gymnasium` |
|---|---|---|---|
| `tests/test_risk_and_reward.py` | 20 | ✅ | ✅ |
| `tests/test_scenarios.py` | 28 | ✅ | ✅ |
| `tests/test_controllers.py` | 22 | ✅ | ✅ |
| `tests/test_observation.py` | 13 | ✅ | ✅ |
| `tests/test_meals.py` | 12 | ✅ | ✅ |
| `tests/test_iob.py` | 11 | ✅ | ✅ |
| `tests/test_splits.py` | 7 | ✅ | ✅ |
| `tests/test_split_config.py` | 5 | ✅ | ✅ |
| `tests/test_wrapper.py` | 21 | ⏭ ignorés | ✅ |
| **Total** | **139** | **118** | **139** |

Les tests `tests/integration/` (30 patients `simglucose`) n'ont **pas** été
exécutés : `simglucose` n'était pas installé dans l'environnement de rédaction.

## 7. Ce qui est vérifié, ce qui est une hypothèse, ce qui reste à vérifier

| Statut | Élément |
|---|---|
| ✅ Vérifié par exécution | risque de Magni, LBGI/HBGI, récompense et pénalités, IOB, encodage des repas, dimensions/bornes de l'observation, reproductibilité du wrapper sur backend `mock`, **5 familles de perturbations** et les 9 scénarios figés, **Basal-Bolus** (étalage de bolus, compensation d'IOB, garde hypoglycémique) et **PID** (anti-emballement conditionnel, bornes), garde-fou anti-fuite des patients |
| 🧪 Hypothèse de modélisation | pas de 5 min, k = 12, cibles de normalisation, poids de récompense, seuils 54/70/40/600 mg/dL, courbe d'IOB (τ = 70 min, DIA = 240 min), scénario de repas nominal, découpage 21/9, **paramètres ICR/ISF/basale et gains PID par cohorte (non réglés)**, plages d'échantillonnage des perturbations |
| ⚠️ À vérifier sur `simglucose` installé | chemins d'import, nom du paramètre patient, passage du scénario de repas, **unité de l'action**, nombre d'étapes internes, arity de `reset`/`step` |
| ❌ Non exécuté | réglage des baselines (`tune_baselines.py`), tests d'intégration sur 30 patients, figure de démonstration sur le vrai simulateur |

Les six points d'intégration sont listés dans la docstring de
`src/env/simglucose_wrapper.py` et les échecs correspondants lèvent une
`BackendCapabilityError` explicite : **aucun repli silencieux**, car un scénario de
repas ignoré changerait les résultats sans que personne ne le voie.

## 8. Prochaines briques

1. **Lot 1 (fin) + Lot 3 (réglage)** — installer `simglucose`, faire tourner
   `pytest -m slow tests/integration`, corriger les six points d'intégration,
   puis régler les baselines sur les patients d'entraînement
   (`tune_baselines.py`) et geler `configs/controllers.json`.
2. **Lot 5** — PPO / SAC / PPO récurrent, 5 graines, `VecNormalize(norm_obs=False,
   norm_reward=True)`, Optuna à budget d'interactions égal.
3. **Lot 6** — shield (bornes de dose, variation max, coupure hypo, plafond d'IOB)
   et ablations : `MealInfoMode` NONE/ANNOUNCED_ONLY/ORACLE, action directe vs
   résiduelle, `MAGNI` vs `MAGNI_SMOOTH`.
4. **Lot 7** — TIR/TBR/TAR + bootstrap + Wilcoxon, tests sur courbes synthétiques,
   script d'évaluation unique produisant les tableaux et figures.

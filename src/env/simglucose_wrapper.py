from __future__ import annotations

from src.safety.shield import SafetyShield, ShieldConfig

"""Wrapper Gymnasium autour de ``simglucose`` (Lot 1) et spécification du MDP (Lot 4).

Ce module est le **contrat d'interface** du projet : tous les autres lots le
consomment. Il garantit que l'agent, les contrôleurs de référence et le shield
voient exactement le même environnement.

Interface stable
----------------
- observation : ``Box(float32, (21,))`` — cf. :class:`src.env.observation.ObservationSpec` ;
- action : ``Box(float32, (1,))`` ;
  - mode ``DIRECT`` : dose injectée sur le pas, dans ``[0, max_dose_per_step_u]`` ;
  - mode ``RESIDUEL`` : correction autour d'une dose de référence ``u_ref``,
    dans ``[-residual_scale_u, +residual_scale_u]``, exécutée
    ``clip(u_ref + a, 0, max_dose_per_step_u)`` ;
- récompense : :func:`src.mdp.risk_and_reward.compute_reward_step` (Magni) ;
- ``reset(seed=...)`` : reproductible ; ``step`` renvoie le quintuple Gymnasium
  ``(obs, reward, terminated, truncated, info)``.

Choix de modélisation à défendre en soutenance
----------------------------------------------
- **pas de contrôle de 5 min** contre un pas interne de 1 min du simulateur :
  la dose du pas est répartie équitablement sur les sous-pas, ce qui décrit
  bien une pompe (débit continu) que le contrôleur arbitre toutes les 5 min ;
- **l'IOB est recalculée à partir des doses délivrées**, jamais lue dans l'état
  interne du simulateur : l'agent n'a pas accès à l'état vérité (Lot 4) ;
- **la récompense porte sur un signal unique** (``reward_basis`` : CGM par
  défaut), pour rester cohérent avec ce qu'un dispositif réel mesure ; la
  glycémie vérité reste dans ``info`` pour les métriques (Lot 7) ;
- **la terminaison critique utilise le même signal** : un agent ne doit pas
  pouvoir gagner à cacher l'hypoglycémie ;
- **la terminaison tronquée n'est pas pénalisée** : un horizon fini n'est pas
  une faute du contrôle.

⚠ Points d'intégration ``simglucose`` à vérifier à l'exécution
--------------------------------------------------------------
1. chemin d'import de l'environnement Gym de simglucose (`T1DSimGymnaisumEnv` /
   `SimglucoseGymEnv`) ;
2. nom exact du paramètre de patient (`patient_name`) et forme des noms
   (`adult#001`, `adolescent#001`, `child#001`) ;
3. passage du scénario de repas (`custom_scenario` / `scenario`) et signature de
   `simglucose.simulation.scenario.CustomScenario` ;
4. unité de l'action acceptée par simglucose (`backend_action_units`) ;
5. durée de pas interne (`backend_step_min`) ;
6. arity de `reset()` et `step()` gérée par `_gym_reset` / `_gym_step`.

Avertissement
-------------
Résultats strictement **in silico** sur patients virtuels ; aucune portée
thérapeutique. Le produit ne doit jamais être utilisé pour piloter une pompe
réelle sans validation clinique et conformité réglementaire (Lot 9).
"""

import datetime as dt
import inspect
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Protocol, Tuple

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - message orientatif
    raise ImportError(
        "Le wrapper requiert `gymnasium` (>= 1.0). Installez requirements.txt : "
        "`pip install -r requirements.txt`."
    ) from exc

from src.env.config import ActionMode, BackendKind, EnvConfig, RewardBasis
from src.env.observation import ObservationSpec, build_observation
from src.mdp.iob import IOBConfig, IOBTracker
from src.mdp.meals import NOMINAL_DAY, MealInfoMode, MealSchedule, meal_features
from src.mdp.risk_and_reward import RewardBreakdown, RewardConfig, compute_reward_step


# ---------------------------------------------------------------------------
# Erreurs
# ---------------------------------------------------------------------------


class BackendCapabilityError(RuntimeError):
    """La version installée de ``simglucose`` ne supporte pas un paramètre demandé.

    Lève plutôt que de l'ignorer : continuer avec le scénario nominal alors
    qu'on demandait un scénario perturbé invaliderait toute la campagne.
    """


# ---------------------------------------------------------------------------
# Backends : couche d'accès au simulateur
# ---------------------------------------------------------------------------


@dataclass
class BackendStep:
    """Sortie d'un sous-pas de simulateur, normalisée entre les backends."""

    cgm_mgdl: float
    true_bg_mgdl: Optional[float] = None
    terminated: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


class GlucoseBackend(Protocol):
    """Interface minimale qu'un backend doit satisfaire."""

    def reset(
        self,
        *,
        seed: int,
        patient_name: str,
        schedule: MealSchedule,
        start_time_min: float,
    ) -> BackendStep: ...

    def step(self, dose_u: float) -> BackendStep: ...

    def close(self) -> None: ...


class MockBackend:
    """Modèle jouet déterministe (**uniquement** pour tests de l'interface)."""

    @dataclass(frozen=True)
    class Params:
        glucose_basal_mgdl: float = 110.0
        p1_per_min: float = 0.012
        insulin_tau_min: float = 60.0
        insulin_sensitivity_mgdl_per_min: float = 1.2
        carb_tau_min: float = 60.0
        carb_glycemic_factor: float = 3.0
        basal_u_per_h: float = 1.0
        cgm_noise_sd: float = 5.0

    def __init__(self, *, control_step_min: float = 5.0, params: Optional["Params"] = None) -> None:
        self.control_step_min = float(control_step_min)
        self.params = params or MockBackend.Params()
        self._rng = np.random.default_rng(0)
        self._bg = self.params.glucose_basal_mgdl
        self._x = 0.0
        self._gut = 0.0
        self._time_min = 0.0
        self._schedule: MealSchedule = NOMINAL_DAY
        self._start_time_min = 0.0
        self._next_meal_index = 0

    def reset(
        self, *, seed: int, patient_name: str, schedule: MealSchedule, start_time_min: float
    ) -> BackendStep:
        del patient_name
        self._rng = np.random.default_rng(int(seed))
        self._bg = self.params.glucose_basal_mgdl
        self._x = 0.0
        self._gut = 0.0
        self._time_min = float(start_time_min)
        self._schedule = schedule
        self._next_meal_index = 0
        return BackendStep(cgm_mgdl=self._observe(), true_bg_mgdl=self._bg)

    def _observe(self) -> float:
        noise = self._rng.normal(0.0, self.params.cgm_noise_sd)
        return float(np.clip(self._bg + noise, 39.0, 600.0))

    def step(self, dose_u: float) -> BackendStep:
        p = self.params
        sub_min = 1.0
        n_sub = int(round(self.control_step_min / sub_min))
        dose_u = float(np.clip(dose_u, 0.0, 10.0))
        rate = dose_u / (self.control_step_min / 60.0)
        for k in range(n_sub):
            t = self._time_min
            while self._next_meal_index < len(self._schedule.events):
                meal = self._schedule.events[self._next_meal_index]
                if meal.time_min <= t + k * sub_min:
                    self._gut += meal.carbs_g
                    self._next_meal_index += 1
                else:
                    break
            self._x += (rate - p.basal_u_per_h - self._x) * (sub_min / p.insulin_tau_min)
            gut_rate = self._gut / p.carb_tau_min
            self._gut = max(self._gut - gut_rate * sub_min, 0.0)
            d_bg = (
                -p.p1_per_min * (self._bg - p.glucose_basal_mgdl)
                + p.carb_glycemic_factor * gut_rate
                - p.insulin_sensitivity_mgdl_per_min * self._x
            )
            self._bg += d_bg * sub_min
            self._bg = float(np.clip(self._bg, 20.0, 700.0))
            self._time_min += sub_min
        terminated = self._bg <= 40.0 or self._bg >= 600.0
        return BackendStep(
            cgm_mgdl=self._observe(),
            true_bg_mgdl=float(self._bg),
            terminated=terminated,
            info={"delivered_u": dose_u, "time_min": self._time_min},
        )

    def close(self) -> None:
        return None


def _filter_kwargs(func: Any, kwargs: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Ne retient que les paramètres réellement acceptés par ``func``."""
    params = inspect.signature(func).parameters
    accepted = {k: v for k, v in kwargs.items() if k in params}
    ignored = sorted(set(kwargs) - set(accepted))
    return accepted, ignored


def _to_py_datetime(value: Any) -> dt.datetime:
    """Convertit un Timestamp/datetime en ``datetime.datetime`` natif."""
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, dt.datetime):
        return value
    return pd.Timestamp(value).to_pydatetime()


class SimglucoseBackend:
    """Backend réel, adossé à l'environnement Gym de ``simglucose``."""

    def __init__(self, config: "EnvConfig") -> None:
        self.config = config
        self._env: Any = None
        self._cgm = float("nan")

    @staticmethod
    def _import_env():
        try:
            from simglucose.envs.simglucose_gym_env import T1DSimGymnaisumEnv

            return T1DSimGymnaisumEnv
        except ImportError:
            pass
        try:
            from simglucose.envs.simglucose_gym_env import SimglucoseGymEnv

            return SimglucoseGymEnv
        except Exception as exc:  # pragma: no cover
            raise BackendCapabilityError(
                "`simglucose` n'est pas installé ou sa classe Gym est introuvable. "
                "Vérifiez `simglucose.envs.simglucose_gym_env` ou utilisez "
                "`EnvConfig(backend=BackendKind.MOCK)` pour les tests d'interface."
            ) from exc

    def _make_scenario(self, schedule: MealSchedule) -> Any:
        try:
            from simglucose.simulation.scenario import Action, CustomScenario
        except Exception as exc:  # pragma: no cover
            raise BackendCapabilityError(
                "Module `simglucose.simulation.scenario` introuvable : vérifiez "
                "l'emplacement de `CustomScenario` dans la version installée."
            ) from exc
        if not schedule.events:
            raise BackendCapabilityError("Scénario de repas vide : aucun repas à injecter.")
        frame = schedule.to_scenario_frame(start_time_min=self.config.start_time_min)
        start_time = _to_py_datetime(frame["time"].iloc[0])
        scenario_list = [
            (_to_py_datetime(row["time"]), float(row["CHO"]))
            for _, row in frame.iterrows()
        ]
        accepted, ignored = _filter_kwargs(
            CustomScenario, {"start_time": start_time, "scenario": scenario_list}
        )
        if ignored:
            raise BackendCapabilityError(
                f"CustomScenario ne supporte pas {ignored} (version simglucose inattendue). "
                "Vérifiez la signature et adaptez SimglucoseBackend._make_scenario."
            )
        return CustomScenario(**accepted)

    def reset(
        self, *, seed: int, patient_name: str, schedule: MealSchedule, start_time_min: float
    ) -> BackendStep:
        env_cls = self._import_env()
        scenario = self._make_scenario(schedule)
        kwargs: Dict[str, Any] = {
            "patient_name": patient_name,
            "seed": int(seed),
            "custom_scenario": scenario,
            "scenario": scenario,
        }
        accepted, ignored = _filter_kwargs(env_cls.__init__, kwargs)
        if "custom_scenario" not in accepted and "scenario" not in accepted:
            raise BackendCapabilityError(
                "La version de `simglucose` installée n'accepte ni `custom_scenario` ni "
                "`scenario` : impossible de figer un scénario de repas."
            )
        self._env = env_cls(**accepted)
        self._cgm = self._as_cgm(_gym_reset(self._env))
        return BackendStep(cgm_mgdl=self._cgm)

    def step(self, dose_u: float) -> BackendStep:
        if self._env is None:
            raise BackendCapabilityError("reset() doit être appelé avant step().")
        dose = float(np.clip(float(dose_u), 0.0, self.config.max_dose_per_step_u))
        total_cgm: List[float] = []
        total_info: Dict[str, Any] = {}
        done = False
        per_substep = dose / self.config.n_substeps
        for _ in range(self.config.n_substeps):
            if self.config.backend_action_units == "units_per_hour":
                action_val = float(per_substep * (60.0 / self.config.backend_step_min))
            elif self.config.backend_action_units == "units_per_min":
                action_val = float(per_substep / self.config.backend_step_min)
            else:
                action_val = float(per_substep)
            obs, _, terminated, truncated, info = _gym_step(self._env, action_val)
            self._cgm = self._as_cgm(obs)
            total_cgm.append(self._cgm)
            total_info.update(dict(info or {}))
            if terminated or truncated:
                done = True
                break
        return BackendStep(
            cgm_mgdl=float(total_cgm[-1]),
            true_bg_mgdl=None,
            terminated=done,
            info=total_info,
        )

    def close(self) -> None:
        if self._env is not None:
            closer = getattr(self._env, "close", None)
            if callable(closer):
                closer()
        self._env = None

    @staticmethod
    def _as_cgm(reset_out: Any) -> float:
        obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        return float(np.asarray(obs, dtype=np.float64).reshape(-1)[0])


def _gym_reset(env: Any) -> Any:
    """Adapte ``reset()`` : ancien Gym renvoie une observation, Gymnasium un tuple."""
    return env.reset()


def _gym_step(env: Any, action: np.ndarray) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
    """Adapte ``step()`` aux deux générations d'API (4-tuple vs 5-tuple)."""
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, float(reward), bool(terminated), bool(truncated), dict(info or {})
    if len(out) == 4:
        obs, reward, done, info = out
        return obs, float(reward), bool(done), False, dict(info or {})
    raise BackendCapabilityError(
        f"Signature de step() inattendue : {len(out)} valeurs (attendu 4 ou 5)."
    )


# ---------------------------------------------------------------------------
# L'environnement
# ---------------------------------------------------------------------------


class T1DSimEnv(gym.Env):
    """Environnement de contrôle glycémique du diabète de type 1 (in silico)."""

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[EnvConfig] = None, *, backend: Optional[GlucoseBackend] = None) -> None:
        super().__init__()
        self.config = config or EnvConfig()
        self.schedule: MealSchedule = NOMINAL_DAY
        self._backend = backend
        low, high = self.config.observation.bounds()
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        if self.config.action_mode is ActionMode.DIRECT:
            self.action_space = spaces.Box(
                low=0.0, high=self.config.max_dose_per_step_u, shape=(1,), dtype=np.float32
            )
        else:
            self.action_space = spaces.Box(
                low=-self.config.residual_scale_u,
                high=self.config.residual_scale_u,
                shape=(1,),
                dtype=np.float32,
            )
        self._iob = IOBTracker(self.config.iob)
        self._cgm_history: Deque[float] = deque(maxlen=self.config.observation.k_cgm)
        self._last_action_norm = 0.0
        self._elapsed_min = 0.0
        self._step_count = 0
        self._terminated_reason = ""
        self._shield = SafetyShield(ShieldConfig())

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        opts = dict(options or {})
        seed_int = int(seed if seed is not None else self.config.seed)
        self.schedule = opts.get("schedule", self.schedule)
        patient_name = opts.get("patient_name", self.config.patient_name)
        self._ensure_backend()
        step = self._backend.reset(
            seed=seed_int,
            patient_name=patient_name,
            schedule=self.schedule,
            start_time_min=self.config.start_time_min,
        )
        self._iob.reset()
        self._cgm_history.clear()
        cgm0 = float(step.cgm_mgdl)
        for _ in range(self.config.observation.k_cgm):
            self._cgm_history.append(cgm0)
        self._last_action_norm = 0.0
        self._elapsed_min = float(self.config.start_time_min)
        self._step_count = 0
        self._terminated_reason = ""
        obs = self._build_obs(cgm0)
        info = self._info(cgm0, step, dose_u=0.0, reward_terms=None)
        return obs, info

    def step(self, action: np.ndarray):
        raw = np.asarray(action, dtype=np.float64).reshape(-1)
        if raw.size != 1:
            raise ValueError(f"Action de dimension {raw.size}, attendu 1.")
        value = float(raw[0])
        clipped = float(np.clip(value, float(self.action_space.low[0]), float(self.action_space.high[0])))
        dose = self._executed_dose(clipped)
        proposed_dose = float(dose)
        cgm_prev = float(self._cgm_history[-1]) if len(self._cgm_history) > 0 else 140.0
        cgm_older = float(self._cgm_history[-2]) if len(self._cgm_history) > 1 else cgm_prev
        dt_step = float(self.config.control_step_min) if float(self.config.control_step_min) > 0 else 1.0
        slope_cgm = (cgm_prev - cgm_older) / dt_step
        iob_now = float(self._iob.iob(self._elapsed_min))
        shield_decision = self._shield.filter_action(
            proposed_dose,
            cgm_mgdl=cgm_prev,
            slope_mgdl_per_min=slope_cgm,
            iob_u=iob_now,
        )
        dose = float(shield_decision.safe_dose)
        was_clipped = not np.isclose(value, clipped, rtol=0.0, atol=1e-6)

        step = self._backend.step(dose)
        self._iob.add_dose(dose, self._elapsed_min)
        self._elapsed_min += self.config.control_step_min
        self._step_count += 1

        cgm = float(step.cgm_mgdl)
        self._cgm_history.append(cgm)

        signal = cgm if self.config.reward_basis is RewardBasis.CGM else float(step.true_bg_mgdl or cgm)
        terminated, reason = bool(step.terminated), "backend"
        if not terminated and signal < self.config.terminate_hypo_mgdl:
            terminated, reason = True, "severe_hypo"
        elif not terminated and signal > self.config.terminate_hyper_mgdl:
            terminated, reason = True, "severe_hyper"
        truncated = (not terminated) and (self._step_count >= self.config.horizon_steps)
        if truncated:
            reason = ""
        self._terminated_reason = reason

        self._last_action_norm = float(np.clip(dose / self.config.max_dose_per_step_u, 0.0, 1.0))
        obs = self._build_obs(cgm)
        reward_terms = compute_reward_step(
            signal,
            self.config.reward,
            action_normalised=self._last_action_norm,
            terminated=terminated,
            truncated=truncated,
        )
        info = self._info(cgm, step, dose_u=dose, reward_terms=reward_terms)
        info.update(
            {
                "signal_mgdl": signal,
                "action_clipped": was_clipped,
                "terminated_reason": reason,
                "time_min": self._elapsed_min,
                "step": self._step_count,
                "terminated": terminated,
                "truncated": truncated,
                "proposed_dose_u": proposed_dose,
                "safe_dose_u": dose,
                "shield_applied": bool(shield_decision.shield_applied),
                "shield_reason": str(shield_decision.reason),
            }
        )
        return obs, reward_terms.total, terminated, truncated, info

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()

    def render(self, mode: Optional[str] = None):  # noqa: D002 - signature Gymnasium
        """Pas de rendu en direct : la visualisation se fait hors ligne (Lot 7)."""
        return None

    def _ensure_backend(self) -> None:
        if self._backend is not None:
            return
        if self.config.backend is BackendKind.MOCK:
            self._backend = MockBackend(control_step_min=self.config.control_step_min)
        else:
            self._backend = SimglucoseBackend(self.config)

    def _executed_dose(self, action_value: float) -> float:
        """Translate l'action de l'espace en dose réellement injectée (U)."""
        if self.config.action_mode is ActionMode.DIRECT:
            dose = action_value
        else:
            ref = self.config.reference_basal_u_per_h * (self.config.control_step_min / 60.0)
            dose = ref + action_value
        return float(np.clip(dose, 0.0, self.config.max_dose_per_step_u))

    def _build_obs(self, cgm: float) -> np.ndarray:
        spec = self.config.observation
        block = meal_features(
            self.schedule,
            self._clock_min(),
            self.config.meal_info,
            carbs_scale_g=spec.carbs_scale_g,
            time_scale_min=spec.time_scale_min,
            horizon_min=spec.meal_horizon_min,
        )
        return build_observation(
            cgm_history=np.asarray(self._cgm_history, dtype=np.float64),
            iob_u=self._iob.iob(self._elapsed_min),
            meal_block=block,
            time_min=self._clock_min(),
            last_action_norm=self._last_action_norm,
            spec=spec,
        )

    def _clock_min(self) -> float:
        """Heure absolue (minutes depuis minuit) au moment de l'observation."""
        return float(self._elapsed_min % 1440.0)

    def _info(
        self, cgm: float, step: BackendStep, *, dose_u: float, reward_terms: Optional[RewardBreakdown]
    ) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "bg_mgdl": step.true_bg_mgdl,
            "cgm_mgdl": cgm,
            "dose_u": dose_u,
            "iob_u": self._iob.iob(self._elapsed_min),
            "time_min": self._clock_min(),
            "step": self._step_count,
            "patient_name": self.config.patient_name,
            "backend": self.config.backend.value,
            "step_backend_info": dict(step.info),
        }
        if reward_terms is not None:
            info["reward_terms"] = reward_terms
        return info
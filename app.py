from __future__ import annotations

import csv
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
TABLES_DIR = ROOT / "reports" / "tables"
FIGS_DIR = ROOT / "reports" / "figures"

st.set_page_config(page_title="T1D RL Benchmark", layout="wide")
st.title("T1D Glucose Control Benchmark (test_unseen)")
st.caption("Comparaison de sac_residual et ppo_residual face a pid et basal_bolus sur patients non vus.")

summary_path = TABLES_DIR / "summary_test_unseen.csv"
agg_path = TABLES_DIR / "summary_test_unseen_by_cohort.csv"
fig_path = FIGS_DIR / "benchmark_test_unseen.png"
zones_path = FIGS_DIR / "benchmark_glycemic_zones.png"

if not summary_path.exists():
    st.error("Fichier manquant : reports/tables/summary_test_unseen.csv")
    st.stop()

with summary_path.open("r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

agg_rows = []
if agg_path.exists():
    with agg_path.open("r", encoding="utf-8", newline="") as f:
        agg_rows = list(csv.DictReader(f))

all_cohorts = sorted({r["cohort"] for r in rows if r.get("cohort")})
all_ctrls = sorted({r["controller"] for r in rows if r.get("controller")})

with st.sidebar:
    st.header("Filtres")
    cohorts_sel = st.multiselect("Cohortes", options=all_cohorts, default=all_cohorts)
    ctrls_sel = st.multiselect("Controleurs", options=all_ctrls, default=all_ctrls)
    only_terminated = st.checkbox("Episodes termines tot uniquement (terminated=True)", value=False)
    only_high_risk = st.checkbox("Risque eleve uniquement (LBGI >= 4.5 ou HBGI >= 10)", value=False)


def _to_float(val: str | None, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except ValueError:
        return default


filtered = [
    r for r in rows
    if r.get("cohort") in cohorts_sel
    and r.get("controller") in ctrls_sel
    and (not only_terminated or str(r.get("terminated", "")).lower() == "true")
    and (
        not only_high_risk
        or _to_float(r.get("lbgi")) >= 4.5
        or _to_float(r.get("hbgi")) >= 10.0
    )
]


def avg_col(items: list[dict[str, str]], col: str) -> str:
    if not items:
        return "N/A"
    return f"{sum(_to_float(x.get(col)) for x in items) / len(items):.2f}"


c1, c2, c3, c4 = st.columns(4)
c1.metric("Episodes affiches", len(filtered))
c2.metric("TIR moyen (%)", avg_col(filtered, "tir_70_180_pct"))
c3.metric("LBGI moyen", avg_col(filtered, "lbgi"))
c4.metric("HBGI moyen", avg_col(filtered, "hbgi"))

st.subheader("Moyennes par cohorte et controleur")
st.dataframe(
    [r for r in agg_rows if r.get("cohort") in cohorts_sel and r.get("controller") in ctrls_sel],
    width="stretch",
    hide_index=True,
)

if fig_path.exists():
    st.subheader("Graphique comparatif (TIR et Reward)")
    st.image(str(fig_path), width="stretch")

if zones_path.exists():
    st.subheader("Zones glycemiques (TBR < 70 et TAR > 180)")
    st.image(str(zones_path), width="stretch")

st.subheader("Detail par patient")
cols = [
    "cohort",
    "patient",
    "controller",
    "steps",
    "terminated",
    "tir_70_180_pct",
    "tbr_lt70_pct",
    "tar_gt180_pct",
    "lbgi",
    "hbgi",
    "reward_sum",
]
st.dataframe([{k: r.get(k, "") for k in cols} for r in filtered], width="stretch", hide_index=True)

st.subheader("Analyse des erreurs : arrets precoces et risques LBGI / HBGI")

rl_rows = [r for r in filtered if r.get("controller") in ("sac_residual", "ppo_residual")]
if rl_rows:
    term_count = sum(1 for r in rl_rows if str(r.get("terminated", "")).lower() == "true")
    steps_vals = [int(_to_float(r.get("steps"))) for r in rl_rows if r.get("steps")]
    tbr_vals = [_to_float(r.get("tbr_lt70_pct")) for r in rl_rows if r.get("tbr_lt70_pct")]
    lbgi_vals = [_to_float(r.get("lbgi")) for r in rl_rows if r.get("lbgi")]
    hbgi_vals = [_to_float(r.get("hbgi")) for r in rl_rows if r.get("hbgi")]

    min_steps = min(steps_vals) if steps_vals else 0
    max_steps = max(steps_vals) if steps_vals else 0
    mean_tbr = (sum(tbr_vals) / len(tbr_vals)) if tbr_vals else 0.0
    mean_lbgi = (sum(lbgi_vals) / len(lbgi_vals)) if lbgi_vals else 0.0
    mean_hbgi = (sum(hbgi_vals) / len(hbgi_vals)) if hbgi_vals else 0.0

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Arrets precoces (SAC/PPO)", f"{term_count} / {len(rl_rows)}")
    s2.metric("Min - Max (steps)", f"{min_steps} - {max_steps}")
    s3.metric("LBGI / TBR moyen", f"{mean_lbgi:.2f} / {mean_tbr:.2f}%")
    s4.metric("HBGI moyen", f"{mean_hbgi:.2f}")

    st.write(
        "Sur les episodes filtres des politiques RL (SAC et PPO), les arrets precoces "
        "(terminated=True) traduisent soit un risque hypoglycemique (TBR < 70 mg/dL, "
        "LBGI eleve), soit une derive hyperglycemique (TAR > 180 mg/dL, HBGI eleve) "
        "lorsque la politique est peu entrainee ou peu adaptee a la cohorte."
    )
else:
    st.write("Aucun episode RL (sac_residual ou ppo_residual) dans la selection actuelle.")

st.write(
    "SafetyShield est actif dans src/env/simglucose_wrapper.py (shield_applied, "
    "shield_reason) et passe les 3 tests de tests/test_shield.py."
)
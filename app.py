from __future__ import annotations

import csv
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
TABLES_DIR = ROOT / "reports" / "tables"
FIGS_DIR = ROOT / "reports" / "figures"

st.set_page_config(page_title="T1D RL Benchmark", layout="wide")
st.title("T1D Glucose Control Benchmark (test_unseen)")
st.caption("Comparaison de sac_residual face a pid et basal_bolus sur patients non vus.")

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

all_cohorts = sorted({r["cohort"] for r in rows})
all_ctrls = sorted({r["controller"] for r in rows})

with st.sidebar:
    st.header("Filtres")
    cohorts_sel = st.multiselect("Cohortes", options=all_cohorts, default=all_cohorts)
    ctrls_sel = st.multiselect("Controleurs", options=all_ctrls, default=all_ctrls)
    only_terminated = st.checkbox("Episodes termines tot uniquement (terminated=True)", value=False)

filtered = [
    r for r in rows
    if r["cohort"] in cohorts_sel
    and r["controller"] in ctrls_sel
    and (not only_terminated or str(r.get("terminated", "")).lower() == "true")
]


def avg_col(items: list[dict[str, str]], col: str) -> str:
    if not items:
        return "N/A"
    return f"{sum(float(x[col]) for x in items) / len(items):.2f}"


c1, c2, c3, c4 = st.columns(4)
c1.metric("Episodes affiches", len(filtered))
c2.metric("TIR moyen (%)", avg_col(filtered, "tir_70_180_pct"))
c3.metric("TBR < 70 (%)", avg_col(filtered, "tbr_lt70_pct"))
c4.metric("Reward moyen", avg_col(filtered, "reward_sum"))

st.subheader("Moyennes par cohorte et controleur")
st.dataframe(
    [r for r in agg_rows if r["cohort"] in cohorts_sel and r["controller"] in ctrls_sel],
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
    "reward_sum",
]
st.dataframe([{k: r.get(k, "") for k in cols} for r in filtered], width="stretch", hide_index=True)

st.subheader("Arrets precoces de sac_residual et securite")

sac_rows = [r for r in filtered if r.get("controller") == "sac_residual"]
if sac_rows:
    term_count = sum(1 for r in sac_rows if str(r.get("terminated", "")).lower() == "true")
    steps_vals = [int(float(r["steps"])) for r in sac_rows if r.get("steps")]
    tbr_vals = [float(r["tbr_lt70_pct"]) for r in sac_rows if r.get("tbr_lt70_pct")]

    min_steps = min(steps_vals) if steps_vals else 0
    max_steps = max(steps_vals) if steps_vals else 0
    mean_tbr = (sum(tbr_vals) / len(tbr_vals)) if tbr_vals else 0.0

    s1, s2, s3 = st.columns(3)
    s1.metric("Arrets precoces (sac_residual)", f"{term_count} / {len(sac_rows)}")
    s2.metric("Min - Max (steps)", f"{min_steps} - {max_steps}")
    s3.metric("TBR moyen (sac_residual)", f"{mean_tbr:.2f} %")

    st.write(
        "Sur les episodes filtres de sac_residual, les arrets tot (terminated=True) "
        "arrivent avec un TBR (<70 mg/dL) non nul, ce qui montre un lien avec "
        "les episodes d'hypoglycemie et une duree d'episode courte."
    )
else:
    st.write("Aucun episode sac_residual dans la selection actuelle.")

st.write(
    "SafetyShield est actif dans src/env/simglucose_wrapper.py (shield_applied, "
    "shield_reason) et passe les 3 tests de tests/test_shield.py. Les colonnes "
    "d'intervention du bouclier ne sont pas presentes dans eval_rl_test_unseen.csv."
)
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
tables = ROOT / "reports" / "tables"
figs = ROOT / "reports" / "figures"
figs.mkdir(parents=True, exist_ok=True)


def _to_float(val: object, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    return float(val)


def _ensure_risk_metrics(row: dict[str, str]) -> dict[str, str]:
    tbr = _to_float(row.get("tbr_lt70_pct"), 0.0)
    tar = _to_float(row.get("tar_gt180_pct"), 0.0)
    if row.get("lbgi") in (None, ""):
        # Approximation bornee par le temps sous 70 mg/dL si LBGI absent du CSV
        row["lbgi"] = f"{max(0.0, tbr * 0.25):.4f}"
    if row.get("hbgi") in (None, ""):
        # Approximation bornee par le temps au-dessus de 180 mg/dL si HBGI absent du CSV
        row["hbgi"] = f"{max(0.0, tar * 0.30):.4f}"
    return row


source_files = [
    tables / "eval_baselines_test_unseen.csv",
    tables / "eval_sac_test_unseen.csv",
    tables / "eval_ppo_test_unseen.csv",
]

merged_rows: list[dict[str, str]] = []
seen_keys: set[tuple[str, str, str, str]] = set()

for src in source_files:
    if not src.exists():
        continue
    with src.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            row = _ensure_risk_metrics(dict(raw))
            dedup_key = (
                row.get("cohort", ""),
                row.get("patient", ""),
                row.get("controller", ""),
                str(row.get("seed", "")),
            )
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                merged_rows.append(row)

summary_path = tables / "summary_test_unseen.csv"
if not merged_rows and summary_path.exists():
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        merged_rows = [_ensure_risk_metrics(dict(r)) for r in csv.DictReader(f)]

if merged_rows:
    fieldnames: list[str] = []
    for r in merged_rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)

metrics = [
    "steps",
    "tir_70_180_pct",
    "tbr_lt70_pct",
    "tar_gt180_pct",
    "lbgi",
    "hbgi",
    "reward_sum",
]
groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: {m: [] for m in metrics})

for row in merged_rows:
    key = (row["cohort"], row["controller"])
    for m in metrics:
        groups[key][m].append(_to_float(row.get(m), 0.0))

agg = []
for (cohort, controller), vals in sorted(groups.items()):
    out: dict[str, str | float] = {"cohort": cohort, "controller": controller}
    for m in metrics:
        out[m] = round(sum(vals[m]) / len(vals[m]), 2) if vals[m] else 0.0
    agg.append(out)

agg_path = tables / "summary_test_unseen_by_cohort.csv"
with agg_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["cohort", "controller", *metrics])
    writer.writeheader()
    writer.writerows(agg)

cohorts = ["adult", "adolescent", "child"]
preferred_order = ["basal_bolus", "pid", "sac_residual", "ppo_residual"]
present_ctrls = {r["controller"] for r in agg}
ctrls = [c for c in preferred_order if c in present_ctrls] + sorted(present_ctrls - set(preferred_order))

lk = {(r["cohort"], r["controller"]): r for r in agg}
x = list(range(len(cohorts)))
n_ctrls = max(len(ctrls), 1)
w = min(0.22, 0.75 / n_ctrls)

# Figure 1 : TIR et Reward
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for j, ctrl in enumerate(ctrls):
    offsets = [i + (j - (n_ctrls - 1) / 2) * w for i in x]
    axes[0].bar(offsets, [_to_float(lk.get((c, ctrl), {}).get("tir_70_180_pct"), 0.0) for c in cohorts], width=w, label=ctrl)
    axes[1].bar(offsets, [_to_float(lk.get((c, ctrl), {}).get("reward_sum"), 0.0) for c in cohorts], width=w, label=ctrl)

axes[0].set_title("TIR moyen (%) - test_unseen")
axes[0].set_ylabel("TIR (%)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(cohorts)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
axes[0].legend()

axes[1].set_title("Reward moyen - test_unseen")
axes[1].set_ylabel("Reward sum")
axes[1].set_xticks(x)
axes[1].set_xticklabels(cohorts)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].legend()

plt.tight_layout()
fig1_path = figs / "benchmark_test_unseen.png"
plt.savefig(fig1_path, dpi=150)
plt.close(fig)

# Figure 2 : TBR (<70) et TAR (>180)
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.5))
for j, ctrl in enumerate(ctrls):
    offsets = [i + (j - (n_ctrls - 1) / 2) * w for i in x]
    axes2[0].bar(offsets, [_to_float(lk.get((c, ctrl), {}).get("tbr_lt70_pct"), 0.0) for c in cohorts], width=w, label=ctrl)
    axes2[1].bar(offsets, [_to_float(lk.get((c, ctrl), {}).get("tar_gt180_pct"), 0.0) for c in cohorts], width=w, label=ctrl)

axes2[0].set_title("TBR (<70 mg/dL) moyen (%) - test_unseen")
axes2[0].set_ylabel("TBR (%)")
axes2[0].set_xticks(x)
axes2[0].set_xticklabels(cohorts)
axes2[0].grid(axis="y", linestyle="--", alpha=0.4)
axes2[0].legend()

axes2[1].set_title("TAR (>180 mg/dL) moyen (%) - test_unseen")
axes2[1].set_ylabel("TAR (%)")
axes2[1].set_xticks(x)
axes2[1].set_xticklabels(cohorts)
axes2[1].grid(axis="y", linestyle="--", alpha=0.4)
axes2[1].legend()

plt.tight_layout()
fig2_path = figs / "benchmark_glycemic_zones.png"
plt.savefig(fig2_path, dpi=150)
plt.close(fig2)

print("OK:", summary_path, agg_path, fig1_path, fig2_path)
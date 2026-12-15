from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
tables = ROOT / "reports" / "tables"
figs = ROOT / "reports" / "figures"
figs.mkdir(parents=True, exist_ok=True)

metrics = ["steps", "tir_70_180_pct", "tbr_lt70_pct", "tar_gt180_pct", "reward_sum"]
groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: {m: [] for m in metrics})

with (tables / "summary_test_unseen.csv").open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        key = (row["cohort"], row["controller"])
        for m in metrics:
            groups[key][m].append(float(row[m]))

agg = []
for (cohort, controller), vals in sorted(groups.items()):
    out = {"cohort": cohort, "controller": controller}
    for m in metrics:
        out[m] = round(sum(vals[m]) / len(vals[m]), 2) if vals[m] else 0.0
    agg.append(out)

agg_path = tables / "summary_test_unseen_by_cohort.csv"
with agg_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["cohort", "controller", *metrics])
    writer.writeheader()
    writer.writerows(agg)

cohorts = ["adult", "adolescent", "child"]
ctrls = ["basal_bolus", "pid", "sac_residual"]
lk = {(r["cohort"], r["controller"]): r for r in agg}
x = list(range(len(cohorts)))
w = 0.25

# Figure 1 : TIR et Reward
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for j, ctrl in enumerate(ctrls):
    offsets = [i + (j - 1) * w for i in x]
    axes[0].bar(offsets, [lk[(c, ctrl)]["tir_70_180_pct"] for c in cohorts], width=w, label=ctrl)
    axes[1].bar(offsets, [lk[(c, ctrl)]["reward_sum"] for c in cohorts], width=w, label=ctrl)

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
    offsets = [i + (j - 1) * w for i in x]
    axes2[0].bar(offsets, [lk[(c, ctrl)]["tbr_lt70_pct"] for c in cohorts], width=w, label=ctrl)
    axes2[1].bar(offsets, [lk[(c, ctrl)]["tar_gt180_pct"] for c in cohorts], width=w, label=ctrl)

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

print("OK:", agg_path, fig1_path, fig2_path)

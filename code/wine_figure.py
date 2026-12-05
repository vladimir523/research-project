"""Build the Wine Quality panel from held-out estimates."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parents[1]
stats = json.loads((root / "results/wine/summary.json").read_text())["wine"]["stats"]
fig, ax = plt.subplots(figsize=(5.0, 1.85))
fig.patch.set_facecolor("#F8FAFC")
ax.set_facecolor("#F8FAFC")
for y, key, color in [(1, "V_G", "#25804E"), (0, "V_C", "#287BC2")]:
    v = stats[key]
    ax.errorbar(v["mean"], y, xerr=[[v["mean"]-v["lo"]], [v["hi"]-v["mean"]]],
                fmt="o", color=color, capsize=4, markersize=6)
ax.set(yticks=[0, 1], yticklabels=["Метка GMM", "Тип вина"], ylim=(-.55, 1.55),
       xlim=(-.002, .092), xlabel="Выигрыш в логарифмической потере, нат/объект")
ax.set_xticks([0, .02, .04, .06, .08])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",")))
ax.grid(axis="x", color="#DFE6ED")
ax.set_axisbelow(True)
ax.tick_params(colors="#34465C")
ax.xaxis.label.set_color("#34465C")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#728095")
fig.tight_layout(pad=.5)
fig.savefig(root / "figures/wine_contribution.pdf")

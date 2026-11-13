"""Rebuild experiment 3: external marker, fixed GMM and known MAP rule."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from experiment1 import ROOT, rows, stats, tex_number, tex_uncertainty

METRICS = ["V_G", "V_C", "V_star"]
DELTAS = [0.0, 2.0, 4.0]
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = 20261117


def reduction(low, high, indices):
    """Reduction of means; resample matching endpoint pairs, not separate rows."""
    low, high = np.asarray(low), np.asarray(high)
    if np.any(low <= 0):
        raise ValueError("Relative reductions require a positive baseline.")
    draws = 100*(1-high[indices].mean(axis=1)/low[indices].mean(axis=1))
    return dict(mean=float(100*(1-high.mean()/low.mean())),
                lo=float(np.quantile(draws, 0.025)),
                hi=float(np.quantile(draws, 0.975)))


def main():
    data = pd.read_csv(ROOT / "results/main.csv")
    selected = rows(data, n=5400)
    selected = selected[selected["rho"] > 0]
    keys = ["anchor", "rho", "delta"]
    if len(selected) != 1080 or selected.duplicated(keys+["seed"]).any():
        raise ValueError("Expected 1080 distinct observations.")
    if not (selected.groupby(keys)["seed"].nunique() == 60).all():
        raise ValueError("Expected 60 repeats per condition.")
    fixed = ["ari", "ari_star", "iterations", "lower_bound",
             "V_C_limit", "V_star_limit"]
    for _, group in selected.groupby(["anchor", "rho", "seed"]):
        if set(group["delta"]) != set(DELTAS):
            raise ValueError("Incomplete marker grid.")
        if not (group[fixed].nunique() == 1).all():
            raise ValueError("A stored clustering diagnostic changed with delta.")

    summary = pd.DataFrame([
        dict(anchor=a, rho=r, delta=d, metric=metric, **stats(group[metric]))
        for (a, r, d), group in selected.groupby(keys)
        for metric in METRICS
    ])
    summary.to_csv(ROOT / "results/experiment3_summary.csv", index=False)
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, 60, size=(BOOTSTRAP_REPEATS, 60))
    comparisons, flat = [], []
    for (a, r), group in selected.groupby(["anchor", "rho"]):
        low, high = rows(group, delta=0), rows(group, delta=4)
        if not np.array_equal(low["seed"], high["seed"]):
            raise ValueError("Unpaired marker comparison.")
        effects = {}
        for metric in METRICS:
            start, end = low[metric].to_numpy(), high[metric].to_numpy()
            relative = reduction(start, end, indices)
            absolute = stats(end-start)
            effects[metric] = dict(start=stats(start), end=stats(end),
                                   absolute_change=absolute,
                                   reduction_percent=relative)
            flat.append(dict(anchor=a, rho=r, metric=metric,
                             start=effects[metric]["start"]["mean"],
                             end=effects[metric]["end"]["mean"],
                             absolute_change=absolute["mean"],
                             absolute_lo=absolute["lo"], absolute_hi=absolute["hi"],
                             reduction_percent=relative["mean"],
                             reduction_lo=relative["lo"], reduction_hi=relative["hi"]))
        comparisons.append(dict(anchor=a, rho=r, effects=effects))
    pd.DataFrame(flat).to_csv(ROOT / "results/experiment3_changes.csv", index=False)
    report = dict(
        source="results/main.csv", n=5400, delta_values=DELTAS,
        repeats_per_condition=60, bootstrap_repeats=BOOTSTRAP_REPEATS,
        bootstrap_seed=BOOTSTRAP_SEED,
        reduction="100*(1 - mean(V(delta=4))/mean(V(delta=0)))",
        absolute_intervals="pointwise 95% Student t intervals for paired changes",
        relative_intervals="paired percentile bootstrap, resampling whole seed pairs",
        references="G and C_star fixed; numerical integration variability only",
        comparisons=comparisons)
    (ROOT / "results/experiment3_findings.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.titlesize": 10, "legend.fontsize": 8,
                         "pdf.fonttype": 42})
    blue, orange, green = "#2563a6", "#cf711f", "#20845a"
    styles = [
        ("V_C", blue, "o", "-", r"$C$: обученный GMM"),
        ("V_star", orange, "s", "--", r"$C^\star$: точные параметры"),
        ("V_G", green, "^", ":", r"$G$: исходная группа"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.55), layout="constrained",
                             gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    for metric, color, marker, linestyle, label in styles:
        group = rows(summary, anchor=2.5, rho=0.4)
        group = group[group["metric"] == metric].sort_values("delta")
        y = group["mean"].to_numpy()
        ax.errorbar(group["delta"], y,
                    yerr=np.vstack([y-group["lo"].to_numpy(),
                                    group["hi"].to_numpy()-y]),
                    color=color, marker=marker, linestyle=linestyle,
                    markerfacecolor="white" if metric == "V_star" else color,
                    linewidth=1.5, capsize=3, markersize=4, label=label)
    ax.set_yscale("log")
    ax.set_ylim(0.00038, 0.22)
    ax.set_xticks(DELTAS)
    ax.set_xlabel("Разность средних Z, δ")
    ax.set_ylabel("Вклад пары, нат/объект")
    ax.set_title("(а) a = 2.5, ρ = 0.4")
    ax.legend(loc="upper right", frameon=False, handlelength=1.7)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1]
    labels = []
    for i, item in enumerate(comparisons):
        effects = item["effects"]
        ax.plot([effects["V_C"]["reduction_percent"]["mean"],
                 effects["V_G"]["reduction_percent"]["mean"]],
                [i-0.1, i], color="#b5bac0", linewidth=1.1, zorder=1)
        for metric, color, marker, _, _ in styles:
            s = effects[metric]["reduction_percent"]
            offset = {"V_C": -0.1, "V_star": 0.1, "V_G": 0}[metric]
            ax.errorbar(s["mean"], i+offset,
                        xerr=np.array([[s["mean"]-s["lo"]], [s["hi"]-s["mean"]]]),
                        fmt=marker, color=color, capsize=2.5, markersize=4.5,
                        markerfacecolor="none" if metric == "V_star" else color)
        labels.append(f"a={item['anchor']:g}, ρ={item['rho']:g}")
    ax.set_yticks(range(len(comparisons)), labels)
    ax.set_ylim(len(comparisons)-0.5, -0.95)
    ax.set_xlim(-2, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Уменьшение вклада, %")
    ax.set_title("(б) Переход от δ = 0 к δ = 4")
    ax.legend(handles=[
        Line2D([0], [0], color=green, marker="^", linestyle="none", label=r"$G$"),
        Line2D([0], [0], color=blue, marker="o", linestyle="none", label=r"$C$"),
        Line2D([0], [0], color=orange, marker="s", markerfacecolor="none",
               linestyle="none", label=r"$C^\star$"),
    ], loc="upper center", ncol=3, frameon=False, handlelength=0.9,
               columnspacing=1.2)
    ax.grid(axis="x", alpha=0.2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "figures/experiment3.pdf")
    fig.savefig(ROOT / "figures/experiment3.png", dpi=190)
    plt.close(fig)

    def cell(s):
        return tex_uncertainty(s, places=2)

    lines = [
        r"\begin{table}[!htbp]",
        r"\caption{Относительное уменьшение вкладов при $n=5400$,",
        r"$100(1-\overline V_T(4)/\overline V_T(0))$, в процентах.",
        r"Вклады определены в~\eqref{eq:contribution}.",
        r"После $\pm$ указана половина 95\%-го интервала парного бутстрэпа",
        r"по 60 повторениям (5000 перевыборок).",
        r"Несимметричные отклонения записаны как $x^{+u}_{-l}$.",
        r"Относительное уменьшение для $G$",
        r"существенно больше, чем для двух видов кластерных меток.}",
        r"\label{tab:exp3-reductions}", r"\centering\small",
        r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{ccccc}", r"\toprule",
        r"$a$ & $\rho$ & Исходная группа $G$ & Обученное $C$ & Точное $C^\star$ \\",
        r"\midrule",
    ]
    for item in comparisons:
        line = ("$"+tex_number(item["anchor"], 1)+"$ & $"+
                tex_number(item["rho"], 1)+"$ & "+
                " & ".join(cell(item["effects"][metric]["reduction_percent"])
                           for metric in ["V_G", "V_C", "V_star"])+r" \\")
        lines.append(line)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper/experiment3_table.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Experiment 3: validated 1080 rows; rebuilt figure, table and statistics.")
    print(pd.DataFrame(flat)[["anchor", "rho", "metric", "reduction_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()

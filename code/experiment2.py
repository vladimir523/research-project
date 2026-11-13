"""Rebuild experiment 2: learned labels, exact MAP labels and latent groups."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np
import pandas as pd

from experiment1 import NS, ROOT, rows, stats, tex_uncertainty

METRICS = ["V_G", "V_star", "V_C", "signed_gap",
           "training_component", "target_component"]


def main():
    data = pd.read_csv(ROOT / "results/main.csv")
    selected = rows(data, delta=0)
    selected = selected[selected["rho"] > 0]
    if selected.duplicated(["anchor", "rho", "n", "seed"]).any():
        raise ValueError("Duplicate observations.")
    sizes = selected.groupby(["anchor", "rho", "n"])["seed"].nunique()
    if len(selected) != 1440 or not (sizes == 60).all():
        raise ValueError("Expected six conditions, four sizes and 60 repeats.")
    if not np.allclose(selected["signed_gap"],
                       selected["training_component"]+selected["target_component"],
                       rtol=0, atol=1e-12):
        raise ValueError("Signed decomposition does not hold.")
    # Exact-rule and group contributions are reused across n, not independently
    # re-estimated at every training size. Do not pool these duplicate values.
    for _, group in selected.groupby(["anchor", "rho", "seed"]):
        if not (group[["V_G", "V_star"]].nunique() == 1).all():
            raise ValueError("An exact reference unexpectedly depends on n.")

    summary = pd.DataFrame([
        dict(anchor=a, rho=r, n=int(n), metric=metric, **stats(group[metric]))
        for (a, r, n), group in selected.groupby(["anchor", "rho", "n"])
        for metric in METRICS
    ])
    summary.to_csv(ROOT / "results/experiment2_summary.csv", index=False)
    focus = rows(selected, anchor=2.5, rho=0.4)
    by_n = {
        int(n): {metric: stats(group[metric]) for metric in METRICS}
        for n, group in focus.groupby("n")
    }
    matrix = focus.pivot(index="seed", columns="n", values="training_component")
    training_change = stats(matrix[NS[-1]]-matrix[NS[0]])
    grid = []
    for (a, r), group in rows(selected, n=NS[-1]).groupby(["anchor", "rho"]):
        grid.append(dict(anchor=a, rho=r,
                         values={metric: stats(group[metric]) for metric in METRICS}))
    report = dict(
        source="results/main.csv", delta=0, repeats_per_condition=60,
        focus=dict(anchor=2.5, rho=0.4, by_n=by_n),
        paired_training_change_5400_minus_200=training_change,
        exact_rule_grid=grid,
        reference_interpretation="G and exact MAP rule are fixed; intervals reflect numerical integration only",
        intervals="pointwise 95% Student t intervals; comparisons use whole seed vectors")
    (ROOT / "results/experiment2_findings.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.titlesize": 10, "legend.fontsize": 8,
                         "pdf.fonttype": 42})
    blue, orange, green = "#2563a6", "#cf711f", "#20845a"
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.55), layout="constrained",
                             gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    vc = rows(summary, anchor=2.5, rho=0.4)
    vc = vc[vc["metric"] == "V_C"].sort_values("n")
    means = vc["mean"].to_numpy()
    ax.errorbar(vc["n"], means,
                yerr=np.vstack([means-vc["lo"].to_numpy(),
                                vc["hi"].to_numpy()-means]),
                color=blue, marker="o", capsize=3, linewidth=1.6,
                label=r"$C$: обученный GMM")
    for metric, color, label, linestyle in [
        ("V_star", orange, r"$C^\star$: точные параметры", "--"),
        ("V_G", green, r"$G$: исходная группа", ":"),
    ]:
        s = by_n[NS[-1]][metric]
        ax.axhspan(s["lo"], s["hi"], color=color, alpha=0.17)
        ax.axhline(s["mean"], color=color, linestyle=linestyle,
                   linewidth=1.7, label=label)
    ax.set_title("(а) a = 2.5, ρ = 0.4")
    ax.set_xscale("log")
    ax.set_xticks(NS)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Объём обучения n")
    ax.set_ylabel("Вклад пары, нат/объект")
    ax.set_ylim(-0.003, 0.135)
    ax.legend(loc="upper right", frameon=False, handlelength=1.8)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1]
    labels = []
    for i, item in enumerate(grid):
        vg, vs = item["values"]["V_G"], item["values"]["V_star"]
        ax.plot([vg["mean"], vs["mean"]], [i, i], color="#a6adb4",
                linewidth=1.4, zorder=1)
        for s, color, marker in [(vg, green, "^"), (vs, orange, "s")]:
            ax.errorbar(s["mean"], i,
                        xerr=np.array([[s["mean"]-s["lo"]], [s["hi"]-s["mean"]]]),
                        fmt=marker, color=color, markersize=4.5, capsize=2.5)
        labels.append(f"a={item['anchor']:g}, ρ={item['rho']:g}")
    ax.set_yticks(range(len(grid)), labels)
    ax.set_ylim(len(grid)-0.5, -0.95)
    ax.set_xscale("log")
    ax.set_xlim(0.0009, 0.32)
    ax.set_xlabel("Вклад пары, нат/объект")
    ax.set_title("(б) Все шесть режимов")
    ax.legend(handles=[
        Line2D([0], [0], color=green, marker="^", linestyle="none", label=r"$G$"),
        Line2D([0], [0], color=orange, marker="s", linestyle="none", label=r"$C^\star$"),
    ], loc="upper center", ncol=2, frameon=False, handlelength=1.0)
    ax.grid(axis="x", alpha=0.2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "figures/experiment2.pdf")
    fig.savefig(ROOT / "figures/experiment2.png", dpi=190)
    plt.close(fig)

    def cell(s):
        return tex_uncertainty(s)

    lines = [
        r"\begin{table}[!htbp]",
        r"\caption{Составляющие расхождения из~\eqref{eq:gap}",
        r"при $a=2{,}5$, $\rho=0{,}4$, $\delta=0$.",
        r"Среднее $\pm$ половина 95\%-го интервала для среднего",
        r"по 60 повторениям, нат на объект.",
        r"Интервалы разностей рассчитаны парно; для $C^\star$ и $G$",
        r"вариация связана только с численным интегрированием.",
        r"При увеличении $n$ составляющая обучения уменьшается,",
        r"а различие целей остаётся неизменным.}",
        r"\label{tab:exp2-decomposition}", r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{cccc}", r"\toprule",
        r"$n$ & $V_C-V_G$ & $V_C-V_{C^\star}$ & $V_{C^\star}-V_G$ \\",
        r"\midrule",
    ]
    for n in NS:
        line = (str(n)+" & "+cell(by_n[n]["signed_gap"])+" & "+
                cell(by_n[n]["training_component"])+" & "+
                cell(by_n[n]["target_component"])+r" \\")
        lines.append(line)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper/experiment2_table.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Experiment 2: validated 1440 rows; rebuilt figure, table and statistics.")
    for n in NS:
        print(n, {key: round(by_n[n][key]["mean"], 7)
                  for key in ["V_G", "V_star", "V_C", "training_component"]})
    gaps = [item["values"]["target_component"]["mean"] for item in grid]
    print("Exact-target difference range:", min(gaps), max(gaps))


if __name__ == "__main__":
    main()

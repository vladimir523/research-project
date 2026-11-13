"""Compare saved null-pair results with c/sqrt(n); no model retraining."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import ndtr, xlogy

from experiment1 import ANCHORS, NS, ROOT, rows, stats, tex_number, tex_uncertainty


def normal_entropy(t):
    p, q = ndtr(t), ndtr(-t)
    return -xlogy(p, p)-xlogy(q, q)


def main():
    data = pd.read_csv(ROOT / "results/main.csv")
    selected = rows(data, rho=0, delta=0)
    k, quadrature_error = quad(normal_entropy, -12, 12,
                               epsabs=1e-11, epsrel=1e-11)
    k_wide, _ = quad(normal_entropy, -16, 16, epsabs=1e-11, epsrel=1e-11)
    if abs(k-k_wide) > 1e-10:
        raise ValueError("Kernel integral is unstable under interval expansion.")
    fits, points = [], []
    for anchor in ANCHORS:
        values = rows(selected, anchor=anchor).pivot(
            index="seed", columns="n", values="V_C").reindex(columns=NS)
        if values.shape != (60, 4) or values.isna().any().any():
            raise ValueError("Expected a complete 60 by 4 paired grid.")
        ns = np.asarray(NS, float)
        inverse_root = 1/np.sqrt(ns)
        means = values.mean(axis=0).to_numpy()
        # The mean of these per-seed fits equals least squares on all four means.
        # Computing uncertainty across whole seed vectors preserves dependence in n.
        c_per_seed = values.to_numpy() @ inverse_root / (inverse_root @ inverse_root)
        c_stats = stats(c_per_seed)
        c = c_stats["mean"]
        fitted = c*inverse_root
        residual = means-fitted
        fits.append(dict(anchor=anchor, c=c, c_lo=c_stats["lo"], c_hi=c_stats["hi"],
                         rmse=float(np.sqrt(np.mean(residual**2))),
                         max_relative_deviation_percent=float(
                             100*np.max(np.abs(residual)/means))))
        for i, n in enumerate(NS):
            s = stats(values[n].to_numpy())
            points.append(dict(anchor=anchor, n=n, **s, fitted=float(fitted[i]),
                               residual=float(residual[i]),
                               scaled_mean=float(means[i]*np.sqrt(n))))
    frame = pd.DataFrame(points)
    frame.to_csv(ROOT / "results/rate_points.csv", index=False)
    pd.DataFrame(fits).to_csv(ROOT / "results/rate_fit.csv", index=False)
    report = dict(
        source="results/main.csv", rho=0, delta=0, repeats=60, n_values=NS,
        fit="unweighted least squares on all four means; no intercept",
        c_interval="pointwise 95% t interval across whole seed vectors; df=59",
        kernel_integral=k, kernel_quadrature_error=quadrature_error,
        kernel_interval_expansion_difference=abs(k-k_wide), fits=fits,
        interpretation="descriptive approximation, not a proved rate for fitted GMM")
    (ROOT / "results/rate_fit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "legend.fontsize": 9,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
    colors = ["#2563a6", "#cf711f", "#20845a"]
    grid = np.geomspace(min(NS), max(NS), 300)
    for item, color, marker in zip(fits, colors, ["o", "s", "^"]):
        group = rows(frame, anchor=item["anchor"]).sort_values("n")
        y = group["mean"].to_numpy()
        err = np.vstack([y-group["lo"].to_numpy(), group["hi"].to_numpy()-y])
        ax.errorbar(group["n"], y, yerr=err, fmt=marker, color=color,
                    markersize=5, capsize=3, label=f"a = {item['anchor']:g}")
        ax.plot(grid, item["c"]/np.sqrt(grid), color=color, linewidth=1.7,
                linestyle="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(NS)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Объём обучения n")
    ax.set_ylabel(r"$V_C$, нат/объект")
    ax.set_title("Неинформативная пара: точки и приближение c/√n", pad=30)
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([0], [0], color="#555555", linestyle="--")]
    labels += ["Кривая c/√n"]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.14),
              ncol=4, columnspacing=1.1, handlelength=1.7, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "figures/rate_approximation.pdf")
    fig.savefig(ROOT / "figures/rate_approximation.png", dpi=190)
    plt.close(fig)

    lines = [
        r"\begin{table}[!htbp]",
        r"\caption{Приближение $V_C(n)\approx\hat c/\sqrt n$ при $\rho=\delta=0$.",
        r"МНК использует все четыре средних, без свободного слагаемого.",
        r"Для $\hat c$ указана оценка $\pm$ половина 95\%-го интервала,",
        r"учитывающего зависимость объёмов внутри повторения.",
        r"RMSE --- корень среднего квадрата отклонений четырёх средних от кривой,",
        r"в натах на объект; $d_{\max}$ --- максимальное отклонение",
        r"относительно экспериментального среднего.",
        r"Отклонения показывают ограниченную точность приближения.}",
        r"\label{tab:rate-fit}", r"\centering\small",
        r"\begin{tabular}{cccc}", r"\toprule",
        r"$a$ & $\hat c$ & RMSE & $d_{\max}$, \% \\",
        r"\midrule",
    ]
    for item in fits:
        c_cell = tex_uncertainty(
            dict(mean=item["c"], lo=item["c_lo"], hi=item["c_hi"]), places=3)
        line = ("$"+tex_number(item["anchor"], 1)+"$ & "+c_cell+
                " & $"+tex_number(item["rmse"])+
                "$ & $"+tex_number(item["max_relative_deviation_percent"], 1)+r"$ \\")
        lines.append(line)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper/rate_table.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"Kernel integral K = {k:.12f}")
    print(pd.DataFrame(fits).to_string(index=False))


if __name__ == "__main__":
    main()

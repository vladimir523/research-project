"""Rebuild experiment 1 from saved individual runs, without model training."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
NS = [200, 600, 1800, 5400]
ANCHORS = [1.0, 2.5, 4.0]
RHOS = [0.0, 0.4, 0.6]


def stats(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half = float(t.ppf(0.975, len(values)-1)*sd/np.sqrt(len(values)))
    return dict(mean=mean, sd=sd, lo=mean-half, hi=mean+half, repeats=len(values))


def rows(frame, **conditions):
    keep = np.ones(len(frame), dtype=bool)
    for name, value in conditions.items():
        keep &= np.isclose(frame[name], value)
    return frame.loc[keep].sort_values("seed") if "seed" in frame else frame.loc[keep]


def tex_number(value, places=4):
    return f"{value:.{places}f}".replace(".", "{,}")


def tex_uncertainty(summary, places=4):
    """Display an existing interval as symmetric or asymmetric error lengths."""
    minus = summary["mean"]-summary["lo"]
    plus = summary["hi"]-summary["mean"]
    if minus < 0 or plus < 0:
        raise ValueError("Interval must contain its point estimate.")
    while places < 8 and any(
            error > 0 and round(error, places) == 0 for error in [minus, plus]):
        places += 1
    center = tex_number(summary["mean"], places)
    lower, upper = tex_number(minus, places), tex_number(plus, places)
    if lower == upper:
        return "$"+center+r"\pm"+upper+"$"
    return "$"+center+"^{+"+upper+"}_{-"+lower+"}$"


def main():
    data = pd.read_csv(ROOT / "results/main.csv")
    keys = ["anchor", "rho", "n", "delta"]
    if len(data) != 6480 or data.duplicated(keys+["seed"]).any():
        raise ValueError("Expected exactly 6480 unique observations.")
    sizes = data.groupby(keys)["seed"].agg(["size", "nunique"])
    if not ((sizes["size"] == 60) & (sizes["nunique"] == 60)).all():
        raise ValueError("Expected 60 independent repeats per condition.")
    if not np.isfinite(data[["V_G", "V_C", "V_star"]]).all().all():
        raise ValueError("Non-finite contribution.")
    if not np.allclose(rows(data, rho=0)[["V_G", "V_star"]], 0, atol=1e-12):
        raise ValueError("Theoretical null control failed.")
    selected = rows(data, delta=0)
    summary = pd.DataFrame([
        dict(anchor=a, rho=r, n=int(n), **stats(group["V_C"]))
        for (a, r, n), group in selected.groupby(["anchor", "rho", "n"])
    ])
    summary.to_csv(ROOT / "results/experiment1_summary.csv", index=False)
    changes = []
    for a in ANCHORS:
        low = rows(selected, anchor=a, rho=0, n=NS[0])
        high = rows(selected, anchor=a, rho=0, n=NS[-1])
        if not np.array_equal(low["seed"], high["seed"]):
            raise ValueError("Unpaired training-size comparison.")
        first, last = stats(low["V_C"]), stats(high["V_C"])
        changes.append(dict(
            anchor=a, first=first, last=last,
            paired_change=stats(high["V_C"].to_numpy()-low["V_C"].to_numpy()),
            reduction_percent=100*(1-last["mean"]/first["mean"])))
    contrasts = []
    for n in NS:
        zero = rows(selected, anchor=2.5, rho=0, n=n)
        informative = rows(selected, anchor=2.5, rho=0.4, n=n)
        if not np.array_equal(zero["seed"], informative["seed"]):
            raise ValueError("Unpaired correlation comparison.")
        contrasts.append(dict(
            n=n, **stats(informative["V_C"].to_numpy()-zero["V_C"].to_numpy())))
    findings = dict(source="results/main.csv", delta=0,
                    interval="pointwise 95% Student t CI for the mean; df=59",
                    training_size_changes=changes,
                    informative_minus_null_at_anchor_2_5=contrasts)
    (ROOT / "results/experiment1_findings.json").write_text(
        json.dumps(findings, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 10, "axes.labelsize": 10,
                         "legend.fontsize": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.35), layout="constrained")
    colors = ["#2563a6", "#cf711f", "#20845a"]

    def curve(ax, anchor, rho, color, marker="o", label=None):
        group = rows(summary, anchor=anchor, rho=rho).sort_values("n")
        means = group["mean"].to_numpy()
        error = np.vstack([means-group["lo"].to_numpy(),
                           group["hi"].to_numpy()-means])
        ax.errorbar(group["n"], means, yerr=error, color=color, marker=marker,
                    markersize=4, linewidth=1.5, capsize=3, label=label)
        return group

    ax = axes[0]
    for a, color, marker in zip(ANCHORS, colors, ["o", "s", "^"]):
        curve(ax, a, 0, color, marker, label=f"a = {a:g}")
    ax.set_title("(а) Нулевая пара (ρ = 0)")
    ax.set_yscale("log")
    ax.legend(loc="upper right", frameon=False, handlelength=1.6)
    ax.set_ylim(0.0016, 0.40)
    ax = axes[1]
    for rho, color, marker in zip(RHOS, colors, ["o", "s", "^"]):
        curve(ax, 2.5, rho, color, marker, label=f"ρ = {rho:g}")
    ax.set_title("(б) Сравнение пар, a = 2.5")
    ax.legend(loc="upper right", frameon=False, handlelength=1.6)
    ax.set_ylim(-0.004, 0.135)
    ax.axhline(0, color="#808080", linewidth=0.8, linestyle="--")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Объём обучения n")
        ax.set_ylabel(r"$V_C$, нат/объект")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/experiment1.pdf")
    fig.savefig(ROOT / "figures/experiment1.png", dpi=190)
    plt.close(fig)

    lines = [
        r"\begin{table}[!htbp]",
        r"\caption{Вклад неинформативной пары в метки GMM при $\rho=\delta=0$.",
        r"Значения $V_C$ из~\eqref{eq:contribution} приведены в натах на объект:",
        r"среднее $\pm$ стандартное отклонение по 60 повторениям.",
        r"Уменьшение равно $100(1-\overline V_C(5400)/\overline V_C(200))$.}",
        r"\label{tab:null-sample-size}", r"\centering\small",
        r"\begin{tabular}{cccc}", r"\toprule",
        r"$a$ & $n=200$ & $n=5400$ & Уменьшение, \% \\", r"\midrule",
    ]
    for item in changes:
        low, high = item["first"], item["last"]
        line = ("$"+tex_number(item["anchor"], 1)+"$ & $"+
                tex_number(low["mean"])+r"\pm"+tex_number(low["sd"])+"$ & $"+
                tex_number(high["mean"])+r"\pm"+tex_number(high["sd"])+"$ & $"+
                tex_number(item["reduction_percent"], 1)+r"$ \\")
        lines.append(line)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper/experiment1_table.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Validated 6480 observations; rebuilt experiment 1 statistics, table and figure.")
    for item in changes:
        print(f"a={item['anchor']:g}: {item['first']['mean']:.6f} -> "
              f"{item['last']['mean']:.6f}; reduction={item['reduction_percent']:.1f}%")


if __name__ == "__main__":
    main()

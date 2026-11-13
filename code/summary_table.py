"""Build the final model/data/criterion table from saved individual runs."""
import json
import numpy as np
import pandas as pd

from experiment1 import ROOT, rows, stats, tex_uncertainty


def main():
    data = pd.read_csv(ROOT / "results/main.csv")
    conditions = [
        dict(anchor=2.5, rho=0.0, n=200, delta=0),
        dict(anchor=2.5, rho=0.0, n=5400, delta=0),
        dict(anchor=2.5, rho=0.4, n=5400, delta=0),
        dict(anchor=2.5, rho=0.4, n=5400, delta=4),
    ]
    result = []
    lines = [
        r"\begin{table}[!htbp]",
        r"\caption{Итоговое сопоставление трёх целей на двух вариантах данных",
        r"при $a=2{,}5$. В ячейках --- вклад $V_T$ из~\eqref{eq:contribution},",
        r"нат на объект: среднее $\pm$ половина 95\%-го интервала",
        r"по 60 повторениям. Нулевые значения для $G$ и $C^\star$",
        r"при $\rho=0$ точны.",
        r"Таблица объединяет влияние объёма обучения, различие целей",
        r"и эффект внешнего признака; остальные режимы рассмотрены выше.}",
        r"\label{tab:overall}", r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcccc}", r"\toprule",
        r" & \multicolumn{2}{c}{$\rho=0,\ \delta=0$}",
        r" & \multicolumn{2}{c}{$\rho=0{,}4,\ n=5400$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Цель & $n=200$ & $n=5400$ & $\delta=0$ & $\delta=4$ \\",
        r"\midrule",
    ]
    for metric, label in [("V_G", r"$G$"), ("V_star", r"$C^\star$"), ("V_C", r"$C$")]:
        cells = []
        values = []
        for condition in conditions:
            group = rows(data, **condition)
            if len(group) != 60 or group["seed"].nunique() != 60:
                raise ValueError("Incomplete or duplicated condition.")
            s = stats(group[metric])
            exact_zero = metric != "V_C" and condition["rho"] == 0
            if exact_zero and not np.all(group[metric].to_numpy() == 0):
                raise ValueError("Theoretical null control is not zero.")
            cells.append("$0$" if exact_zero else tex_uncertainty(s))
            values.append(dict(condition=condition, **s, exact_zero=exact_zero))
        lines.append(label+" & "+" & ".join(cells)+r" \\")
        result.append(dict(metric=metric, cells=values))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (ROOT / "paper/summary_table.tex").write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "results/summary_table.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Built final table: 3 targets, 4 conditions, 60 repeats per cell.")


if __name__ == "__main__":
    main()

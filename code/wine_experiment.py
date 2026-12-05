"""Reproduce the held-out wine experiment and its matched synthetic check."""
import json
from pathlib import Path

import study
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SEED = 523
OUT = ROOT / "results/wine"


def losses(train, labels, test, truth):
    pipeline = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                             StandardScaler(), LogisticRegression(max_iter=3000))
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipeline, {"logisticregression__C": [.01, .1, 1, 10]},
                          scoring="neg_log_loss", cv=folds, error_score="raise")
    search.fit(train, labels)
    score = search.decision_function(test)
    return np.logaddexp(0, (1 - 2*truth)*score), search.best_params_["logisticregression__C"]


def evaluate(name, x, g, c, train, test, keep):
    rows = pd.DataFrame(dict(row=test, G=g[test], C=c[test]))
    tuning = {}
    for label, y in (("G", g), ("C", c)):
        for size, cols in (("reduced", keep), ("full", np.arange(x.shape[1]))):
            key = label + "_" + size
            rows[key], tuning[key] = losses(x[train][:, cols], y[train], x[test][:, cols], y[test])
    # Full-feature hard assignments are known. A fourth, learned predictor
    # measures sensitivity to using estimated probabilities on both sides.
    rows["V_G"] = rows.G_reduced - rows.G_full
    rows["V_C"] = rows.C_reduced
    rows["gap"] = rows.V_C - rows.V_G
    rows["surrogate_gap"] = rows.gap - rows.C_full
    rows.to_csv(OUT / (name + "_test.csv"), index=False)
    names = ["V_G", "V_C", "gap", "surrogate_gap"]
    values = rows[names].to_numpy()
    rng = np.random.default_rng(SEED)
    boot = np.vstack([values[rng.integers(len(test), size=(100, len(test)))].mean(axis=1)
                      for _ in range(50)])
    stats = {k: dict(mean=float(values[:, i].mean()), lo=float(np.quantile(boot[:, i], .025)),
                     hi=float(np.quantile(boot[:, i], .975))) for i, k in enumerate(names)}
    return dict(stats=stats, regularization=tuning, ari=adjusted_rand_score(g[test], c[test]),
                losses=rows[list(tuning)].mean().to_dict(), test_size=len(test))


def wine():
    parts = []
    for label, color in enumerate(("red", "white")):
        frame = pd.read_csv(ROOT / f"data/wine/winequality-{color}.csv", sep=";").drop(columns="quality")
        parts.append(frame.assign(G=label))
    frame = pd.concat(parts, ignore_index=True).drop_duplicates()
    cols = list(parts[0].columns[:-1])
    frame = frame.loc[~frame.duplicated(cols, keep=False)].reset_index(drop=True)
    x, g = frame[cols].to_numpy(), frame.G.to_numpy()
    fit, rest = train_test_split(np.arange(len(g)), train_size=.4, random_state=SEED, stratify=g)
    train, test = train_test_split(rest, test_size=.5, random_state=SEED+1, stratify=g[rest])
    scaler = StandardScaler().fit(x[fit])
    model = GaussianMixture(2, n_init=5, reg_covar=1e-5, max_iter=500, tol=1e-4,
                            random_state=SEED).fit(scaler.transform(x[fit]))
    assert model.converged_
    c = model.predict(scaler.transform(x))
    keep = [i for i, col in enumerate(cols) if col not in ("residual sugar", "density")]
    assert len(keep) == 9 and len(frame) == 5316
    split = np.full(len(g), "test", dtype=object)
    split[fit], split[train] = "gmm", "predictors"
    frame.assign(split=split, C=c).to_csv(OUT / "wine_split.csv", index=False)
    result = evaluate("wine", x, g, c, train, test, keep)
    result.update(counts=[len(fit), len(train), len(test)], class_counts=np.bincount(g).tolist(),
                  test_crosstab=pd.crosstab(g[test], c[test]).values.tolist())
    return result


def synthetic():
    # Same fitted model as the paper's seed 0, not the mean of 60 GMMs.
    z, g = study.normal_samples(0, 100, 5400)
    xfit = study.transform(z, g, .4, 2.5)[:, :7]
    model, _ = study.fit_model(xfit, 0)
    z, g = study.normal_samples(0, 950, 3190)
    x = study.transform(z, g, .4, 2.5)[:, :7]
    train, test = np.split(np.arange(len(x)), [1595])
    res = evaluate("synthetic", x, g, model.predict(x), train, test, study.UI)
    # Recompute references for this fitted model using the paper's integration points.
    ref = study.precise_reference(model, study.outer_points(0, .4, 2.5), .4, 2.5)[0][0]
    vg = study.latent_reference(0, .4, 2.5)[0]
    res["reference"] = dict(V_G=vg, V_C=ref, gap=ref-vg)
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        results = dict(synthetic=synthetic(), wine=wine())
    (OUT / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

"""Step 8: CAPE-V severity prediction on clean recordings.

Protocols : speaker-disjoint stratified 5x5 cross-validation (site x severity quartile) and leave-one-site-out.
Methods   : site-only baseline, AVQI-3 / CPPS (linear calibration), eGeMAPS + ridge,
            four foundation models x three inputs + ridge with the layer chosen inside each training fold
            (generalised cross-validation score of RidgeCV).
Outputs   : results/pred_<config>.csv (resumable), results/summary_clean.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from common import OUT, EMB, FEAT, RES, MODELS, INPUTS, ALPHAS, metrics, fixed_splits

warnings.filterwarnings("ignore")
lab = pd.read_csv(f"{OUT}/master_clean.csv").set_index("id")
cm = pd.read_csv(f"{OUT}/clinical_measures.csv").drop_duplicates("id").set_index("id")
ege = {v: pd.read_csv(f"{FEAT}/egemaps_{v}.csv").drop_duplicates("id").set_index("id") for v in INPUTS}

ids = set(cm.index[cm["avqi3"].notna() & cm["cpps_cs"].notna()])
for v in INPUTS:
    ids &= set(ege[v].index)
    for m in MODELS:
        ids &= {f[:-4] for f in os.listdir(f"{EMB}/{m}/{v}")}
ids = sorted(ids)
y = lab.loc[ids, "capev_severity"].to_numpy(float)
site = lab.loc[ids, "site"].to_numpy()
print(f"Common evaluation set: n = {len(ids)} | {pd.Series(site).value_counts().to_dict()}")
splits = fixed_splits(ids, y, site)


def fit_tab(Xtr, ytr, Xte):
    p = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(Xtr, ytr)
    return p.predict(Xte), -1


def fit_layers(X3tr, ytr, X3te):
    best, best_l, best_sc, best_r = -np.inf, 0, None, None
    for l in range(X3tr.shape[1]):
        sc = StandardScaler().fit(X3tr[:, l])
        r = RidgeCV(alphas=ALPHAS).fit(sc.transform(X3tr[:, l]), ytr)
        if r.best_score_ > best:
            best, best_l, best_sc, best_r = r.best_score_, l, sc, r
    return best_r.predict(best_sc.transform(X3te[:, best_l])), best_l


def fit_index(xtr, ytr, xte):
    lr = make_pipeline(StandardScaler(), LinearRegression()).fit(xtr.reshape(-1, 1), ytr)
    return lr.predict(xte.reshape(-1, 1)), -1


def run_config(name, X, kind):
    path = f"{RES}/pred_{name}.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    rows = []
    for proto, rep, tr, te in splits:
        if kind == "site":
            means = pd.Series(y[tr]).groupby(site[tr]).mean()
            pred, layer = np.array([means.get(s_, y[tr].mean()) for s_ in site[te]]), -1
        elif kind == "index":
            pred, layer = fit_index(X[tr], y[tr], X[te])
        elif kind == "tab":
            pred, layer = fit_tab(X[tr], y[tr], X[te])
        else:
            pred, layer = fit_layers(X[tr], y[tr], X[te])
        for i, p_ in zip(te, np.clip(pred, 0, 100)):
            rows.append({"id": ids[i], "protocol": proto, "rep": rep, "pred": p_, "y": y[i], "site": site[i], "layer": layer})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


configs = [("site_only", None, "site"),
           ("avqi3", cm.loc[ids, "avqi3"].to_numpy(float), "index"),
           ("cpps_cs", cm.loc[ids, "cpps_cs"].to_numpy(float), "index"),
           ("cpps_a", cm.loc[ids, "cpps_a"].to_numpy(float), "index")]
configs += [(f"egemaps_{v}", ege[v].loc[ids].to_numpy(float), "tab") for v in INPUTS]
configs += [(f"{m}_{v}", (m, v), "layers") for m in MODELS for v in INPUTS]

rng = np.random.default_rng(0)
summary = []
for name, X, kind in configs:
    if kind == "layers":
        m, v = X
        X = np.stack([np.load(f"{EMB}/{m}/{v}/{i}.npy").astype(np.float32) for i in ids])
    df = run_config(name, X, kind)
    cv = df[df.protocol == "cv"]
    cvm = cv.groupby("id").agg(pred=("pred", "mean"), y=("y", "first"))
    lo = df[df.protocol == "loso"]
    mc, ml = metrics(cvm.y, cvm.pred), metrics(lo.y, lo.pred)
    t, p = cvm.y.to_numpy(), cvm.pred.to_numpy()
    boots = [stats.pearsonr(t[i], p[i])[0] for i in (rng.integers(0, len(t), len(t)) for _ in range(1000))]
    row = {"config": name, **{f"cv_{k}": v_ for k, v_ in mc.items()},
           "cv_pearson_CI_lo": np.percentile(boots, 2.5), "cv_pearson_CI_hi": np.percentile(boots, 97.5),
           **{f"loso_{k}": v_ for k, v_ in ml.items()}}
    for st, g in lo.groupby("site"):
        row[f"loso_rho_{st}"] = stats.spearmanr(g.y, g.pred)[0]
    if kind == "layers":
        row["layer_mode_cv"] = int(cv["layer"].mode()[0])
    summary.append(row)
    print(f"{name:28s} CV r={mc['pearson']:.3f} MAE={mc['MAE']:.1f} | LOSO r={ml['pearson']:.3f} MAE={ml['MAE']:.1f}")
pd.DataFrame(summary).to_csv(f"{RES}/summary_clean.csv", index=False)

"""Step 11: fair human comparison, split-conformal intervals under degradation, paired tests, Bland-Altman.

A. Each expert (time-1 rating) and each model are scored against the mean of the OTHER two experts.
B. 90 % split-conformal intervals: 25 % of each training split calibrates the absolute-residual quantile
   on clean audio; coverage is then measured on every degraded condition (CV repeat 0 and leave-one-site-out).
C. Paired bootstrap (2000 resamples) of the leave-one-site-out MAE difference against AVQI-3.
D. Bland-Altman bias, 95 % limits of agreement and proportional-bias slope (leave-one-site-out).
"""
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import OUT, RES, EMBD, CONDS, ALPHAS, evaluation_ids, sheets_dir, pid

warnings.filterwarnings("ignore")
lab = pd.read_csv(f"{OUT}/master_clean.csv").set_index("id")
ids = evaluation_ids()
y = lab.loc[ids, "capev_severity"].to_numpy(float)
site = lab.loc[ids, "site"].to_numpy()
rng = np.random.default_rng(0)
B = 2000

# ---------- A ----------
r = pd.read_excel(f"{sheets_dir()}/cape_v_severity_only.xlsx")
r.columns = [str(c).strip() for c in r.columns]
r["id"] = r["File"].map(pid)
t1 = [c for c in r.columns if re.fullmatch(r"(?i)rater\s*[123]\s*time\s*1", c)]
R = r.drop_duplicates("id").set_index("id").loc[ids, t1].apply(pd.to_numeric, errors="coerce").to_numpy(float)


def cvpred(name):
    d = pd.read_csv(f"{RES}/pred_{name}.csv")
    return d[d.protocol == "cv"].groupby("id")["pred"].mean().loc[ids].to_numpy()


preds = {m: cvpred(m) for m in ["avqi3", "wavlm_large_sentences", "whisper_small_sentences",
                                 "hubert_large_whole", "wavlm_large_whole"]}
rowsA = []
for k in range(3):
    tgt = R[:, [j for j in range(3) if j != k]].mean(1)
    hum = R[:, k]
    eh = np.abs(hum - tgt)
    for name, p in [("human (single expert)", hum)] + list(preds.items()):
        e = np.abs(p - tgt)
        boots = [(e[i].mean() - eh[i].mean()) for i in (rng.integers(0, len(e), len(e)) for _ in range(B))]
        rowsA.append({"held_out_rater": k + 1, "method": name, "r": stats.pearsonr(p, tgt)[0], "MAE": e.mean(),
                      "w10": (e <= 10).mean() * 100, "MAE_minus_human": e.mean() - eh.mean(),
                      "CI_lo": np.percentile(boots, 2.5), "CI_hi": np.percentile(boots, 97.5)})
A = pd.DataFrame(rowsA)
A.to_csv(f"{RES}/fair_human_comparison.csv", index=False)
print(A.groupby("method")[["r", "MAE", "w10", "MAE_minus_human"]].mean().round(2).sort_values("MAE").to_string())

# ---------- B ----------
deg = {c: pd.read_csv(f"{RES}/deg_measures_{c}.csv").drop_duplicates("id").set_index("id").loc[ids] for c in CONDS}
FE = {"avqi3": ("index", {c: deg[c]["avqi3"].to_numpy(float) for c in CONDS})}
for m in ["wavlm_large", "whisper_small"]:
    FE[m] = ("layers", {c: np.stack([np.load(f"{EMBD}/{m}/{c}/{i}.npy").astype(np.float32) for i in ids]) for c in CONDS})


def fit(kind, Xtr, ytr):
    if kind == "index":
        ok = np.isfinite(Xtr)
        lr = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr[ok].reshape(-1, 1), ytr[ok])

        def pr(X):
            o, mm = np.full(len(X), np.nan), np.isfinite(X)
            if mm.any():
                o[mm] = lr.predict(X[mm].reshape(-1, 1))
            return o
        return pr
    best = (-np.inf, None)
    for l in range(Xtr.shape[1]):
        sc = StandardScaler().fit(Xtr[:, l])
        rr = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr[:, l]), ytr)
        if rr.best_score_ > best[0]:
            best = (rr.best_score_, (l, sc, rr))
    l, sc, rr = best[1]
    return lambda X: rr.predict(sc.transform(X[:, l]))


strat = pd.Series(site) + "_" + pd.qcut(y, 4, labels=False).astype(str)
splitsB = [("cv", 0, tr, te) for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(ids, strat)]
splitsB += [("loso", st, np.where(site != st)[0], np.where(site == st)[0]) for st in sorted(set(site))]
rowsB = []
for meth, (kind, X) in FE.items():
    for proto, rep, tr, te in splitsB:
        tf, tc = train_test_split(tr, test_size=0.25, random_state=0)
        f = fit(kind, X["clean"][tf], y[tf])
        res = np.abs(y[tc] - f(X["clean"][tc]))
        res = res[np.isfinite(res)]
        n = len(res)
        q = np.quantile(res, min(1.0, np.ceil((n + 1) * 0.9) / n))
        for c in CONDS:
            p = np.clip(f(X[c][te]), 0, 100)
            rowsB += [{"method": meth, "protocol": proto, "cond": c, "covered": float(abs(y[i] - pv) <= q),
                       "width": 2 * q} for i, pv in zip(te, p) if np.isfinite(pv)]
CB = pd.DataFrame(rowsB).groupby(["protocol", "method", "cond"]).agg(coverage=("covered", "mean"),
                                                                     width=("width", "mean")).reset_index()
CB.to_csv(f"{RES}/conformal_coverage.csv", index=False)
print(CB[CB.protocol == "loso"].pivot(index="method", columns="cond", values="coverage")[CONDS].round(2).to_string())

# ---------- C ----------
L = pd.read_csv(f"{RES}/deg_predictions.csv")
L = L[L.protocol == "loso"]
rowsC = []
for c in CONDS:
    W = L[L.cond == c].pivot(index="id", columns="method", values="pred").loc[ids]
    for m in ["wavlm_large", "whisper_small", "hubert_large", "egemaps"]:
        d = W[[m, "avqi3"]].dropna()
        t = lab.loc[d.index, "capev_severity"].to_numpy()
        e1, e2 = np.abs(d[m].to_numpy() - t), np.abs(d["avqi3"].to_numpy() - t)
        bs = np.array([(e1[i] - e2[i]).mean() for i in (rng.integers(0, len(t), len(t)) for _ in range(B))])
        rowsC.append({"cond": c, "method": m, "MAE_diff_vs_avqi3": (e1 - e2).mean(),
                      "CI_lo": np.percentile(bs, 2.5), "CI_hi": np.percentile(bs, 97.5),
                      "p_boot": min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()))})
pd.DataFrame(rowsC).to_csv(f"{RES}/paired_tests_vs_avqi3.csv", index=False)

# ---------- D ----------
rowsD = []
for c in ["clean", "pink20", "reverb05", "mic", "telehealth_combo"]:
    for m in ["avqi3", "wavlm_large", "whisper_small"]:
        g = L[(L.cond == c) & (L.method == m)].dropna(subset=["pred"])
        diff, mean = g.pred - g.y, (g.pred + g.y) / 2
        sl = stats.linregress(mean, diff)
        rowsD.append({"cond": c, "method": m, "bias": diff.mean(), "LoA_lo": diff.mean() - 1.96 * diff.std(),
                      "LoA_hi": diff.mean() + 1.96 * diff.std(), "prop_bias_slope": sl.slope, "prop_bias_p": sl.pvalue})
pd.DataFrame(rowsD).to_csv(f"{RES}/bland_altman_loso.csv", index=False)
print("Saved fair_human_comparison, conformal_coverage, paired_tests_vs_avqi3 and bland_altman_loso tables.")

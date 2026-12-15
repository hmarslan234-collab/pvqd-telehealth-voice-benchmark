"""Step 10b (GPU for embeddings): train on clean sentences, test on each degraded condition.

All methods are fitted on the 'clean' condition of the degradation pipeline inside each training split
(same splits as Step 8) and applied to the degraded test recordings. A measure that Praat could not compute
is kept as missing and scored only where present.
Outputs: embeddings_deg/, results/deg_predictions.csv, results/deg_summary.csv
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel, WhisperFeatureExtractor, WhisperModel
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from common import OUT, RES, DEG, EMBD, MODELS, CONDS, ALPHAS, SR16, evaluation_ids, fixed_splits, metrics

warnings.filterwarnings("ignore")
dev = "cuda" if torch.cuda.is_available() else "cpu"
lab = pd.read_csv(f"{OUT}/master_clean.csv").set_index("id")
ids = evaluation_ids()
y = lab.loc[ids, "capev_severity"].to_numpy(float)
site = lab.loc[ids, "site"].to_numpy()


def pool(H):
    return torch.cat([H.mean(1), H.std(1)], -1).float().cpu().numpy().astype(np.float16)


@torch.no_grad()
def embed_ssl(model, fe, x):
    parts = []
    for s in range(0, len(x), 20 * SR16):
        c = x[s:s + 20 * SR16]
        if len(c) < SR16 * 0.5 and parts:
            break
        iv = fe(c, sampling_rate=SR16, return_tensors="pt").input_values.to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            hs = model(iv, output_hidden_states=True).hidden_states
        parts.append(torch.stack(hs, 0)[:, 0])
    return pool(torch.cat(parts, 1))


@torch.no_grad()
def embed_whisper(enc, fe, x):
    parts = []
    for s in range(0, len(x), 30 * SR16):
        c = x[s:s + 30 * SR16]
        if len(c) < SR16 * 0.5 and parts:
            break
        f = fe(c, sampling_rate=SR16, return_tensors="pt").input_features.to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            hs = enc(f, output_hidden_states=True).hidden_states
        parts.append(torch.stack(hs, 0)[:, 0, :max(1, int(len(c) / SR16 * 50))])
    return pool(torch.cat(parts, 1))


# 1) embeddings of degraded sentences
for m, hf in MODELS.items():
    todo = [(c, i) for c in CONDS for i in ids if not os.path.exists(f"{EMBD}/{m}/{c}/{i}.npy")]
    if not todo:
        print(f"{m}: complete")
        continue
    t0 = time.time()
    if m.startswith("whisper"):
        fe = WhisperFeatureExtractor.from_pretrained(hf)
        model, fn = WhisperModel.from_pretrained(hf).encoder.to(dev).eval(), embed_whisper
    else:
        fe = AutoFeatureExtractor.from_pretrained(hf)
        model, fn = AutoModel.from_pretrained(hf).to(dev).eval(), embed_ssl
    for c in CONDS:
        os.makedirs(f"{EMBD}/{m}/{c}", exist_ok=True)
    for k, (c, i) in enumerate(todo, 1):
        x, _ = sf.read(f"{DEG}/{c}/{i}.wav")
        np.save(f"{EMBD}/{m}/{c}/{i}.npy", fn(model, fe, x.astype(np.float32)))
        if k % 500 == 0:
            print(f"  {m}: {k}/{len(todo)} ({time.time() - t0:.0f} s)")
    print(f"{m}: done in {time.time() - t0:.0f} s")
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()

# 2) features per method x condition
deg = {c: pd.read_csv(f"{RES}/deg_measures_{c}.csv").drop_duplicates("id").set_index("id").loc[ids] for c in CONDS}
eg_cols = [c for c in deg["clean"].columns if c.startswith("eg_")]
FEATS = {"avqi3": ("index", {c: deg[c]["avqi3"].to_numpy(float) for c in CONDS}),
         "cpps_cs": ("index", {c: deg[c]["cpps_cs"].to_numpy(float) for c in CONDS}),
         "egemaps": ("tab", {c: deg[c][eg_cols].to_numpy(float) for c in CONDS})}
for m in MODELS:
    FEATS[m] = ("layers", {c: np.stack([np.load(f"{EMBD}/{m}/{c}/{i}.npy").astype(np.float32) for i in ids]) for c in CONDS})
print("Missing measurements per method x condition:")
print(pd.DataFrame({m: {c: int(np.isnan(X).reshape(len(X), -1).any(axis=1).sum()) for c, X in Xd.items()}
                    for m, (k, Xd) in FEATS.items()}).T[CONDS].to_string())


def fit(kind, Xtr, ytr):
    if kind == "index":
        ok = np.isfinite(Xtr)
        lr = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr[ok].reshape(-1, 1), ytr[ok])

        def pred(X):
            out, mm = np.full(len(X), np.nan), np.isfinite(X)
            if mm.any():
                out[mm] = lr.predict(X[mm].reshape(-1, 1))
            return out
        return pred
    if kind == "tab":
        p = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(Xtr, ytr)
        return p.predict
    best = (-np.inf, None)
    for l in range(Xtr.shape[1]):
        sc = StandardScaler().fit(Xtr[:, l])
        r = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr[:, l]), ytr)
        if r.best_score_ > best[0]:
            best = (r.best_score_, (l, sc, r))
    l, sc, r = best[1]
    return lambda X: r.predict(sc.transform(X[:, l]))


rows = []
for meth, (kind, Xd) in FEATS.items():
    for proto, rep, tr, te in fixed_splits(ids, y, site):
        f = fit(kind, Xd["clean"][tr], y[tr])
        for c in CONDS:
            p = np.clip(f(Xd[c][te]), 0, 100)
            rows += [{"method": meth, "cond": c, "protocol": proto, "rep": rep, "id": ids[i], "y": y[i],
                      "site": site[i], "pred": pv} for i, pv in zip(te, p)]
    print(f"{meth}: evaluated")
P = pd.DataFrame(rows)
P.to_csv(f"{RES}/deg_predictions.csv", index=False)

cv = P[P.protocol == "cv"].groupby(["method", "cond", "id"], as_index=False).agg(y=("y", "first"), pred=("pred", "mean"))
lo = P[P.protocol == "loso"]
out = []
for proto, D in (("cv", cv), ("loso", lo)):
    for (m, c), g in D.groupby(["method", "cond"]):
        out.append({"protocol": proto, "method": m, "cond": c, **metrics(g["y"], g["pred"])})
SUM = pd.DataFrame(out)
SUM.to_csv(f"{RES}/deg_summary.csv", index=False)
order = ["avqi3", "cpps_cs", "egemaps"] + list(MODELS)
for proto in ("cv", "loso"):
    for k in ("pearson", "MAE", "bias"):
        print(f"\n[{proto.upper()}] {k}:")
        print(SUM[SUM.protocol == proto].pivot(index="method", columns="cond", values=k).loc[order, CONDS].round(2).to_string())

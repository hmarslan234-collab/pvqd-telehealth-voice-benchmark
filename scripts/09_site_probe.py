"""Step 9: how easily each representation identifies the recording site, plus rater agreement per site.

Probe: L2 logistic regression (C = 0.1, balanced classes), stratified 5-fold CV, 3 repeats; balanced accuracy,
chance = 0.20. Embeddings use the layer chosen most often in Step 8. Severity alone is the control.
Output: results/site_probe.csv
"""
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score

from common import OUT, EMB, FEAT, RES, MODELS, INPUTS, evaluation_ids, sheets_dir, pid, icc2

warnings.filterwarnings("ignore")
S = pd.read_csv(f"{RES}/summary_clean.csv").set_index("config")
lab = pd.read_csv(f"{OUT}/master_clean.csv").set_index("id")
cm = pd.read_csv(f"{OUT}/clinical_measures.csv").drop_duplicates("id").set_index("id")
ids = evaluation_ids()
site = lab.loc[ids, "site"].to_numpy()


def probe(X, reps=3):
    accs = []
    for r in range(reps):
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
        pred = cross_val_predict(clf, X, site, cv=StratifiedKFold(5, shuffle=True, random_state=r))
        accs.append(balanced_accuracy_score(site, pred))
    return np.mean(accs), np.std(accs)


rows = [("severity only (control)", "-", *probe(lab.loc[ids, ["capev_severity"]].to_numpy(float))),
        ("AVQI-3 index", "-", *probe(cm.loc[ids, ["avqi3"]].to_numpy(float))),
        ("AVQI 6 components", "-", *probe(cm.loc[ids, ["avqi_cpps", "avqi_hnr", "avqi_shim", "avqi_shdb",
                                                       "avqi_slope", "avqi_tilt"]].to_numpy(float)))]
for v in INPUTS:
    e = pd.read_csv(f"{FEAT}/egemaps_{v}.csv").drop_duplicates("id").set_index("id").loc[ids]
    rows.append(("eGeMAPS", v, *probe(e.to_numpy(float))))
for m in MODELS:
    for v in INPUTS:
        layer = int(S.loc[f"{m}_{v}", "layer_mode_cv"])
        X = np.stack([np.load(f"{EMB}/{m}/{v}/{i}.npy")[layer].astype(np.float32) for i in ids])
        rows.append((f"{m} (layer {layer})", v, *probe(X)))
P = pd.DataFrame(rows, columns=["features", "input", "site_bal_acc", "sd"])
P.to_csv(f"{RES}/site_probe.csv", index=False)
print(P.round(3).to_string(index=False))

r = pd.read_excel(f"{sheets_dir()}/cape_v_severity_only.xlsx")
r.columns = [str(c).strip() for c in r.columns]
r["id"] = r["File"].map(pid)
t1 = [c for c in r.columns if re.fullmatch(r"(?i)rater\s*[123]\s*time\s*1", c)]
r[t1] = r[t1].apply(pd.to_numeric, errors="coerce")
r = r.dropna(subset=t1).drop_duplicates("id").set_index("id").join(lab["site"])
print("\nRater agreement per site, ICC(2,1), raters 1-3 at time 1 (all files | CAPE-V <= 48):")
band = r[r[t1].mean(1) <= 48]
for s_, g in r.groupby("site"):
    b = band[band.site == s_]
    print(f"  {s_:4s} {icc2(g[t1].to_numpy(float))[0]:.3f} (n = {len(g)}) | {icc2(b[t1].to_numpy(float))[0]:.3f} (n = {len(b)})")

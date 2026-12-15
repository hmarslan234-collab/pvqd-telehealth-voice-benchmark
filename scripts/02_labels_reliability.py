"""Step 2: expert labels, rater reliability (human benchmark), audio-label matching, site confound check.

Label  : CAPE-V overall severity = mean of raters 1-3 over both rating sessions (rater 4 rated 49 files only).
Outputs: outputs/rater_reliability.json, outputs/master_clean.csv
"""
import re
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import OUT, sheets_dir, load_scale, icc2, pid

rng = np.random.default_rng(42)


def icc2_with_ci(Y, B=2000):
    s, a = icc2(Y)
    boots = np.array([icc2(Y[rng.integers(0, len(Y), len(Y))]) for _ in range(B)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return s, a, (lo[0], hi[0]), (lo[1], hi[1])


def reliability(df, rc, name, tol):
    res = {"scale": name, "n_files": int(len(df)),
           "ratings_per_column": {k: int(v) for k, v in df[rc].notna().sum().items()}}
    t1 = [c for c in rc if re.search(r"(?i)time\s*1$", c)]
    main = [c for c in t1 if df[c].notna().mean() > 0.8]
    Y = df[main].dropna().to_numpy(float)
    s, a, ci_s, ci_a = icc2_with_ci(Y)
    res.update({"inter_rater_raters_used": main, "inter_rater_files": int(len(Y)),
                "ICC2_single": round(s, 3), "ICC2_single_CI95": [round(ci_s[0], 3), round(ci_s[1], 3)],
                "ICC2k_average": round(a, 3), "ICC2k_average_CI95": [round(ci_a[0], 3), round(ci_a[1], 3)]})
    intra = {}
    for r in range(1, 5):
        a1 = [c for c in rc if re.fullmatch(fr"(?i)rater\s*{r}\s*time\s*1", c)]
        b1 = [c for c in rc if re.fullmatch(fr"(?i)rater\s*{r}\s*time\s*2", c)]
        if a1 and b1:
            m = df[[a1[0], b1[0]]].dropna()
            if len(m) > 10:
                intra[f"rater{r}"] = {"n": int(len(m)), "ICC2_1": round(icc2(m.to_numpy(float))[0], 3),
                                      "pearson": round(float(m.corr().iloc[0, 1]), 3),
                                      "MAE": round(float((m[a1[0]] - m[b1[0]]).abs().mean()), 2)}
    res["intra_rater"] = intra
    ceil = {}
    for c in main:
        others = [o for o in main if o != c]
        m = df[[c] + others].dropna()
        ref = m[others].mean(axis=1)
        err = (m[c] - ref).abs()
        ceil[c] = {"n": int(len(m)), "pearson": round(float(stats.pearsonr(m[c], ref)[0]), 3),
                   "MAE": round(float(err.mean()), 2), "RMSE": round(float(np.sqrt(((m[c] - ref) ** 2).mean())), 2),
                   f"pct_within_{tol}": round(float((err <= tol).mean() * 100), 1)}
    res["human_vs_other_raters"] = ceil
    return res


sev, rc_s = load_scale("cape_v_severity_only.xlsx")
grd, rc_g = load_scale("grbas_grade_only.xlsx")
rel = {"capev_severity": reliability(sev, rc_s, "CAPE-V overall severity (0-100)", 10),
       "grbas_grade": reliability(grd, rc_g, "GRBAS grade (0-3)", 1)}
json.dump(rel, open(f"{OUT}/rater_reliability.json", "w"), indent=2)
print(json.dumps({k: {kk: v[kk] for kk in ("ICC2_single", "ICC2k_average")} for k, v in rel.items()}, indent=1))

# Labels from raters 1-3, both sessions
r123_s = [c for c in rc_s if not re.match(r"(?i)rater\s*4", c)]
r123_g = [c for c in rc_g if not re.match(r"(?i)rater\s*4", c)]
sev["capev_severity"] = sev[r123_s].mean(axis=1)
sev["capev_sd"] = sev[r123_s].std(axis=1)
grd["grbas_grade"] = grd[r123_g].mean(axis=1)
labels = sev[["id", "capev_severity", "capev_sd"]].merge(grd[["id", "grbas_grade"]], on="id", how="outer")

inv = pd.read_csv(f"{OUT}/audio_inventory.csv")
inv["id"] = inv["file"].map(pid)
m = inv.merge(labels, on="id", how="inner")
dem = pd.read_excel(f"{sheets_dir()}/Demographics.xlsx")
dem.columns = [str(c).strip() for c in dem.columns]
dem["id"] = dem["Participant ID"].map(pid)
m = m.merge(dem[["id", "Gender", "Age", "Diagnosis"]].drop_duplicates("id"), on="id", how="left")
m["Gender"] = m["Gender"].astype(str).str.strip().str[0].str.upper().replace({"N": np.nan})
m["site"] = m["id"].str.extract(r"^([A-Z]+)")[0]
print(f"\nMatched recordings: {len(m)} | unmatched audio: {len(inv) - len(m)}")
m.to_csv(f"{OUT}/master_clean.csv", index=False)

print("\nCAPE-V severity by site:\n", m.groupby("site")["capev_severity"].describe().round(1).to_string())
print("\nSite x sample rate:\n", pd.crosstab(m["site"], m["sr"]).to_string())
g = [x["capev_severity"].dropna() for _, x in m.groupby("sr") if len(x) > 5]
if len(g) == 2:
    print(f"Severity, 25 kHz vs 44.1 kHz recordings: Mann-Whitney p = {stats.mannwhitneyu(*g).pvalue:.3g}")

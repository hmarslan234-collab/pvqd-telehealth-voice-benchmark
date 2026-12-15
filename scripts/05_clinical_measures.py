"""Step 5: clinical acoustic measures with Parselmouth (Praat).

AVQI v03.01: voiced parts of the connected speech + middle <= 3 s of the longest /a/ are concatenated; six
measures are taken on that signal and combined:
  AVQI = (4.152 - 0.177*CPPS - 0.006*HNR - 0.037*Shim + 0.941*ShdB + 0.01*Slope + 0.093*Tilt) * 2.8902
Also CPPS of the connected speech and of /a/, and HNR, jitter and shimmer of /a/.
Output: outputs/clinical_measures.csv (resumable)
"""
import os
import json

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import stats

from common import OUT, A22, SR22
from praat_measures import S, voiced_only, cpps, hnr, perturb, ltas_slope_tilt, avqi_from_parts

tm = pd.read_csv(f"{OUT}/task_map_v3.csv").set_index("id")
lab = pd.read_csv(f"{OUT}/master_clean.csv").set_index("id")
CACHE = f"{OUT}/clinical_measures.csv"
done = set(pd.read_csv(CACHE)["id"]) if os.path.exists(CACHE) else set()


def measure(fid):
    r = tm.loc[fid]
    x, sr = sf.read(f"{A22}/{fid}.wav")
    out = {"id": fid, "a_used_s": float(r["avqi_a_used_s"])}
    cs = np.concatenate([x[int(a * sr):int(b * sr)] for a, b in json.loads(r["cs_segments"])] or [np.zeros(1)])
    if len(cs) > sr * 0.5:
        out["cpps_cs"] = cpps(S(cs))
    if r["a_dur"] >= 1.0:
        mid, half = (r["a_start"] + r["a_end"]) / 2, min(r["a_dur"], 3.0) / 2
        a = x[int((mid - half) * sr):int((mid + half) * sr)]
        sa = S(a)
        out["cpps_a"], out["hnr_a"] = cpps(sa), hnr(sa)
        out.update({k + "_a": v for k, v in perturb(sa).items()})
        sc = S(np.concatenate([voiced_only(cs), a]))
        p = perturb(sc)
        sl, ti = ltas_slope_tilt(sc)
        parts = {"avqi_cpps": cpps(sc), "avqi_hnr": hnr(sc), "avqi_shim": p["shimmer_pct"],
                 "avqi_shdb": p["shimmer_db"], "avqi_slope": sl, "avqi_tilt": ti}
        out.update(parts)
        out["avqi3"] = avqi_from_parts(parts)
    return out


todo = [i for i in tm.index if i not in done]
buf = []
for k, fid in enumerate(todo, 1):
    try:
        buf.append(measure(fid))
    except Exception as e:
        buf.append({"id": fid, "error": str(e)[:200]})
    if k % 20 == 0 or k == len(todo):
        pd.DataFrame(buf).to_csv(CACHE, mode="a", header=not os.path.exists(CACHE), index=False)
        buf = []
        print(f"{k}/{len(todo)}")

cm = pd.read_csv(CACHE).drop_duplicates("id").set_index("id").join(lab[["capev_severity", "site"]])
for c in ["avqi3", "cpps_cs", "cpps_a", "hnr_a", "jitter_pct_a", "shimmer_pct_a"]:
    d = cm[[c, "capev_severity"]].dropna()
    print(f"{c:14s} Spearman rho with CAPE-V = {stats.spearmanr(d[c], d['capev_severity'])[0]:+.3f} (n = {len(d)})")

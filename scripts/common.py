"""Shared paths, constants and helpers for the PVQD telehealth benchmark pipeline.

Set the environment variable PVQD_ROOT to the working folder that holds raw/ (the PVQD zip)
and receives every output. Default: ./pvqd_benchmark in the current directory.
"""
import os
import re
import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("PVQD_ROOT", os.path.join(os.getcwd(), "pvqd_benchmark"))
RAW = f"{ROOT}/raw"            # put the PVQD zip from Mendeley Data here
DATA = f"{ROOT}/data"          # extracted dataset
OUT = f"{ROOT}/outputs"        # tables built from the dataset
A16 = f"{ROOT}/audio_16k"      # mono 16 kHz audio (neural models, eGeMAPS)
A22 = f"{ROOT}/audio_22k"      # mono 22.05 kHz audio (Praat measures)
EMB = f"{ROOT}/embeddings"     # clean embeddings: <model>/<input>/<id>.npy
EMBD = f"{ROOT}/embeddings_deg"  # degraded-sentence embeddings: <model>/<condition>/<id>.npy
FEAT = f"{ROOT}/features"      # eGeMAPS tables
RES = f"{ROOT}/results"        # predictions, summaries, statistics
DEG = f"{ROOT}/degraded"       # degraded 16 kHz sentence audio: <condition>/<id>.wav
FIG = f"{ROOT}/figures"
for _d in (RAW, DATA, OUT, A16, A22, EMB, EMBD, FEAT, RES, DEG, FIG):
    os.makedirs(_d, exist_ok=True)

SR16, SR22 = 16000, 22050
INPUTS = ["whole", "sentences", "vowel_a"]
MODELS = {
    "wavlm_base_plus": "microsoft/wavlm-base-plus",
    "wavlm_large": "microsoft/wavlm-large",
    "hubert_large": "facebook/hubert-large-ll60k",
    "whisper_small": "openai/whisper-small",
}
CONDS = ["clean", "pink20", "pink10", "reverb05", "mic", "phone_nb", "opus12", "telehealth_combo"]
ALPHAS = np.logspace(-2, 5, 15)

# Two rating-sheet IDs (ST1001, ST2004) do not match their audio files (SJ1001, SJ2004);
# all other SJ recordings use the SJ prefix, so the sheet entries are treated as typos.
ID_FIX = {"ST1001": "SJ1001", "ST2004": "SJ2004"}


def pid(x):
    """Canonical participant ID: letter prefix + 3-digit number, e.g. 'BL01 ENSS.wav' -> 'BL001'."""
    m = re.match(r"\s*([A-Za-z]+)[\s_-]*(\d+)", str(x))
    if not m:
        return None
    out = f"{m.group(1).upper()}{int(m.group(2)):03d}"
    return ID_FIX.get(out, out)


def sheets_dir():
    hits = glob.glob(f"{DATA}/**/Ratings Spreadsheets", recursive=True)
    if not hits:
        raise FileNotFoundError("Ratings Spreadsheets folder not found; run 01_inventory.py first.")
    return hits[0]


def rater_columns(df, raters=(1, 2, 3, 4)):
    pat = "|".join(str(r) for r in raters)
    return [c for c in df.columns if re.fullmatch(rf"(?i)rater\s*({pat})\s*time\s*\d", str(c).strip())]


def load_scale(fname):
    """Read one PVQD rating sheet; returns (DataFrame with 'id', list of rater columns)."""
    df = pd.read_excel(f"{sheets_dir()}/{fname}")
    df.columns = [str(c).strip() for c in df.columns]
    rc = rater_columns(df)
    df[rc] = df[rc].apply(pd.to_numeric, errors="coerce")
    df = df[df["File"].notna() & df[rc].notna().any(axis=1)].copy()
    df["id"] = df["File"].map(pid)
    return df, rc


def icc2(Y):
    """Shrout & Fleiss ICC(2,1) and ICC(2,k) for an n_targets x k_raters array without NaN."""
    n, k = Y.shape
    gm = Y.mean()
    rm, cm = Y.mean(axis=1), Y.mean(axis=0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1)
    msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    mse = ((Y - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((n - 1) * (k - 1))
    single = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    average = (msr - mse) / (msr + (msc - mse) / n)
    return single, average


def ccc(a, b):
    """Lin's concordance correlation coefficient."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return 2 * np.cov(a, b)[0, 1] / (a.var(ddof=1) + b.var(ddof=1) + (a.mean() - b.mean()) ** 2)


def metrics(t, p):
    t, p = np.asarray(t, float), np.asarray(p, float)
    ok = np.isfinite(t) & np.isfinite(p)
    t, p = t[ok], p[ok]
    return {"n": int(len(t)), "pearson": stats.pearsonr(t, p)[0], "spearman": stats.spearmanr(t, p)[0],
            "MAE": float(np.mean(np.abs(t - p))), "RMSE": float(np.sqrt(np.mean((t - p) ** 2))),
            "CCC": float(ccc(t, p)), "bias": float(np.mean(p - t)),
            "within10": float(np.mean(np.abs(t - p) <= 10) * 100)}


def inputs_for(fid, tm, audio_dir=A16, sr=SR16):
    """Return the three model inputs (whole, sentences, vowel_a) for one recording."""
    import soundfile as sf
    y, _ = sf.read(f"{audio_dir}/{fid}.wav")
    y = y.astype(np.float32)
    r = tm.loc[fid]
    out = {"whole": y}
    cs = [y[int(a * sr):int(b * sr)] for a, b in json.loads(r["cs_segments"])]
    if cs and sum(len(c) for c in cs) > sr:
        out["sentences"] = np.concatenate(cs)
    if r["a_dur"] >= 1.0:
        mid, half = (r["a_start"] + r["a_end"]) / 2, min(r["a_dur"], 3.0) / 2
        out["vowel_a"] = y[int((mid - half) * sr):int((mid + half) * sr)]
    return out


def evaluation_ids():
    """Common evaluation set: recordings with AVQI-3, CPPS, all eGeMAPS inputs and all embeddings."""
    return sorted(pd.read_csv(f"{RES}/pred_avqi3.csv")["id"].unique())


def fixed_splits(ids, y, site):
    """Speaker-disjoint 5x5 stratified CV splits plus leave-one-site-out splits (identical across scripts)."""
    from sklearn.model_selection import StratifiedKFold
    strat = pd.Series(site) + "_" + pd.qcut(y, 4, labels=False).astype(str)
    splits = []
    for rep in range(5):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(ids, strat):
            splits.append(("cv", rep, tr, te))
    for st in sorted(set(site)):
        splits.append(("loso", st, np.where(site != st)[0], np.where(site == st)[0]))
    return splits

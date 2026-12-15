"""Step 4: locate the sustained /a/, sustained /i/ and connected-speech (CAPE-V sentences) parts of each file.

Task order differs between sites, so tasks are found by acoustics, not position:
  * vowel   = stretch of >= 1.0 s whose 0.5 s median MFCC flux stays below 4.0 (stationary) and is active
  * /i/     = vowel with median F2 > 1900 Hz and F1 < 450 Hz; every other vowel is labelled /a/
  * merged  = vowel runs > 5.5 s are split where median F2 jumps by > 600 Hz (an /a/ followed by an /i/)
  * speech  = active frames outside vowel runs (with 0.1 s padding)
Thresholds were set from six files checked by listening (one or more per site).
Output: outputs/task_map_v3.csv (resumable through outputs/task_map_v2.csv)
"""
import os
import json

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import parselmouth
from scipy.ndimage import median_filter

from common import OUT, A16, A22, SR16, SR22

m = pd.read_csv(f"{OUT}/master_clean.csv")
site = m.set_index("id")["site"]
HOP = 256
FPS = SR16 / HOP
T_FLUX, MIN_VOW, ACT_DB = 4.0, 1.0, -35
CACHE = f"{OUT}/task_map_v2.csv"


def runs(mask, min_len, max_gap):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    segs, s, p = [], idx[0], idx[0]
    for k in idx[1:]:
        if k - p > max_gap + 1:
            segs.append((s, p + 1))
            s = k
        p = k
    segs.append((s, p + 1))
    return [(a, b) for a, b in segs if b - a >= min_len]


def formant_track(y22, t0, t1):
    snd = parselmouth.Sound(y22[int(t0 * SR22):int(t1 * SR22)].astype(np.float64), sampling_frequency=SR22)
    fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
    ts = np.arange(0.02, max(snd.duration - 0.02, 0.03), 0.01)
    F1 = pd.Series([fm.get_value_at_time(1, t) for t in ts]).interpolate(limit_direction="both").to_numpy()
    F2 = pd.Series([fm.get_value_at_time(2, t) for t in ts]).interpolate(limit_direction="both").to_numpy()
    return ts + t0, median_filter(F1, 15), median_filter(F2, 25)


def vowel_label(F1, F2):
    return "i" if (F2 > 1900 and F1 < 450) else "a"


def describe(y22, t0, t1):
    """Median F1/F2 over the middle 80 % of a vowel run (Burg, 5 formants, 5500 Hz ceiling)."""
    snd = parselmouth.Sound(y22[int(t0 * SR22):int(t1 * SR22)].astype(np.float64), sampling_frequency=SR22)
    fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
    ts = np.arange(0.1 * snd.duration, 0.9 * snd.duration, 0.01)
    f1 = float(np.nanmedian([fm.get_value_at_time(1, t) for t in ts]))
    f2 = float(np.nanmedian([fm.get_value_at_time(2, t) for t in ts]))
    return {"start": round(t0, 2), "end": round(t1, 2), "dur": round(t1 - t0, 2),
            "F1": round(f1), "F2": round(f2), "label": vowel_label(f1, f2)}


def split_run(y22, v, depth=0):
    """Split a long vowel run where F2 changes by more than 600 Hz (both parts >= 1 s)."""
    t, F1, F2 = formant_track(y22, v["start"], v["end"])
    n, min_k = len(F2), int(1.0 / 0.01)
    best_k, best_d = None, 0
    for k in range(min_k, n - min_k):
        d = abs(np.median(F2[:k]) - np.median(F2[k:]))
        if d > best_d:
            best_k, best_d = k, d
    if best_k is None or best_d < 600 or depth >= 2:
        return [dict(v, F1=round(float(np.median(F1))), F2=round(float(np.median(F2))),
                     label=vowel_label(np.median(F1), np.median(F2)))]
    cut = round(float(t[best_k]), 2)
    left = dict(v, end=cut, dur=round(cut - v["start"], 2))
    right = dict(v, start=cut, dur=round(v["end"] - cut, 2))
    return split_run(y22, left, depth + 1) + split_run(y22, right, depth + 1)


def analyze(fid):
    y, _ = sf.read(f"{A16}/{fid}.wav")
    y = y.astype(np.float32)
    mf = librosa.feature.mfcc(y=y, sr=SR16, n_mfcc=13, n_fft=1024, hop_length=HOP)[1:]
    flux = np.abs(np.diff(mf, axis=1)).mean(axis=0)
    flux = np.r_[flux, flux[-1]]
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    n = min(len(flux), len(rms))
    flux, rms = flux[:n], rms[:n]
    active = 20 * np.log10(rms / rms.max() + 1e-10) > ACT_DB
    sflux = median_filter(flux, size=int(0.5 * FPS))
    vr = runs((sflux < T_FLUX) & active, int(MIN_VOW * FPS), int(0.2 * FPS))
    y22, _ = sf.read(f"{A22}/{fid}.wav")
    vowels = []
    for a, b in vr:
        v = describe(y22, a / FPS, b / FPS)
        vowels += split_run(y22, v) if v["dur"] > 5.5 else [v]
    cs_mask = active.copy()
    for a, b in vr:
        cs_mask[max(0, a - 6):b + 6] = False
    cs = [(round(a / FPS, 2), round(b / FPS, 2)) for a, b in runs(cs_mask, int(0.2 * FPS), int(0.3 * FPS))]
    A = [v for v in vowels if v["label"] == "a"]
    I = [v for v in vowels if v["label"] == "i"]
    ba = max(A, key=lambda v: v["dur"]) if A else None
    bi = max(I, key=lambda v: v["dur"]) if I else None
    row = {"id": fid, "site": site[fid], "sequence": ",".join(v["label"] for v in vowels),
           "n_vowels": len(vowels), "vowels": json.dumps(vowels),
           "cs_segments": json.dumps(cs), "cs_total_s": round(sum(e - s for s, e in cs), 2)}
    for p, best in (("a", ba), ("i", bi)):
        row.update({f"{p}_start": best["start"] if best else np.nan, f"{p}_end": best["end"] if best else np.nan,
                    f"{p}_dur": best["dur"] if best else 0.0, f"{p}_F1": best["F1"] if best else np.nan,
                    f"{p}_F2": best["F2"] if best else np.nan})
    return row


done = set(pd.read_csv(CACHE)["id"]) if os.path.exists(CACHE) else set()
todo = [i for i in m["id"] if i not in done]
buf = []
for k, fid in enumerate(todo, 1):
    buf.append(analyze(fid))
    if k % 20 == 0 or k == len(todo):
        pd.DataFrame(buf).to_csv(CACHE, mode="a", header=not os.path.exists(CACHE), index=False)
        buf = []
        print(f"{k}/{len(todo)}")

tm = pd.read_csv(CACHE).drop_duplicates("id")
tm["avqi_a_used_s"] = np.minimum(tm["a_dur"], 3.0).where(tm["a_dur"] >= 1.0, 0.0)
tm.to_csv(f"{OUT}/task_map_v3.csv", index=False)
tm["has_a"], tm["has_i"] = tm["a_dur"] >= 1.0, tm["i_dur"] >= 1.0
print("\n/a/ found (%):", (tm.groupby("site")["has_a"].mean() * 100).round(0).to_dict())
print("/i/ found (%):", (tm.groupby("site")["has_i"].mean() * 100).round(0).to_dict())
print("Median /a/ formants (Hz):\n", tm.groupby("site")[["a_F1", "a_F2"]].median().round(0).to_string())
print("Files without a usable /a/ (>= 1 s):", int((~tm["has_a"]).sum()))

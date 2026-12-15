"""Step 10a: simulated smartphone and telehealth conditions -> AVQI-3, CPPS, eGeMAPS and degraded sentence audio.

Conditions (applied to the full 22.05 kHz recording; task boundaries from the clean task map):
  clean            reference (reproduces Step 5 exactly)
  pink20, pink10   pink noise at 20 / 10 dB SNR relative to active-speech power
  reverb05         synthetic exponential-decay room response, RT60 = 0.5 s, direct-to-reverberant ~10 dB
  mic              parametric smartphone response: high-pass 150 Hz, +4 dB peak at 3 kHz (Q = 1), low-pass 7 kHz
  phone_nb         narrowband telephone: 300-3400 Hz band-pass, 8 kHz, 8-bit mu-law
  opus12           Opus VoIP codec at 12 kbit/s (ffmpeg + libopus)
  telehealth_combo mic -> reverb (RT60 0.3 s) -> pink noise 20 dB -> Opus 16 kbit/s
Seeds are fixed per file and condition (CRC32 of "id|condition"), so every run gives identical audio.
Outputs: results/deg_measures_<condition>.csv, degraded/<condition>/<id>.wav (16 kHz sentences)
"""
import os
import json
import zlib
import subprocess
import tempfile
import multiprocessing as mp

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import opensmile
from scipy import signal, stats

from common import OUT, RES, A22, DEG, CONDS, SR22, evaluation_ids
from praat_measures import S, voiced_only, cpps, hnr, perturb, ltas_slope_tilt, avqi_from_parts

SR = SR22
tm = pd.read_csv(f"{OUT}/task_map_v3.csv").set_index("id")
ids = evaluation_ids()
NJ = os.cpu_count()
HAS_OPUS = "libopus" in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
print(f"CPU cores: {NJ} | libopus: {HAS_OPUS} | files: {len(ids)}")


def seed(fid, cond):
    return zlib.crc32(f"{fid}|{cond}".encode())


def active_power(x):
    fr = librosa.util.frame(np.pad(x, (0, 441)), frame_length=441, hop_length=441)
    p = (fr ** 2).mean(0)
    return p[p > p.max() * 1e-3].mean()


def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X)).astype(float)
    f[0] = 1
    p = np.fft.irfft(X / np.sqrt(f), n)
    return p / np.std(p)


def add_noise(x, snr, rng):
    return x + pink(len(x), rng) * np.sqrt(active_power(x) / 10 ** (snr / 10))


def peak_eq(f0, g_db, Q):
    A = 10 ** (g_db / 40)
    w = 2 * np.pi * f0 / SR
    al = np.sin(w) / (2 * Q)
    b = np.array([1 + al * A, -2 * np.cos(w), 1 - al * A])
    a = np.array([1 + al / A, -2 * np.cos(w), 1 - al / A])
    return b / a[0], a / a[0]


def mic(x):
    y = signal.sosfiltfilt(signal.butter(2, 150, "hp", fs=SR, output="sos"), x)
    b, a = peak_eq(3000, 4, 1.0)
    y = signal.filtfilt(b, a, y)
    return signal.sosfiltfilt(signal.butter(4, 7000, "lp", fs=SR, output="sos"), y)


def reverb(x, rt60, rng):
    L = int(rt60 * SR)
    t = np.arange(L) / SR
    h = rng.standard_normal(L) * np.exp(-6.91 * t / rt60)
    h *= 0.3 / np.sqrt(np.sum(h ** 2))
    h[0] = 1.0
    y = signal.fftconvolve(x, h)[:len(x)]
    return y * np.sqrt(np.mean(x ** 2) / np.mean(y ** 2))


def fit_len(y, n):
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def phone_nb(x):
    y = signal.sosfiltfilt(signal.butter(4, [300, 3400], "bandpass", fs=SR, output="sos"), x)
    y8 = librosa.resample(y, orig_sr=SR, target_sr=8000, res_type="soxr_hq")
    sc, mu = np.abs(y8).max() + 1e-9, 255
    z = np.clip(y8 / sc, -1, 1)
    q = np.round((np.sign(z) * np.log1p(mu * np.abs(z)) / np.log1p(mu) + 1) / 2 * 255)
    d = q / 255 * 2 - 1
    y8 = np.sign(d) * np.expm1(np.abs(d) * np.log1p(mu)) / mu * sc
    return fit_len(librosa.resample(y8, orig_sr=8000, target_sr=SR, res_type="soxr_hq"), len(x))


def opus(x, kbps):
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/i.wav", x / (np.abs(x).max() + 1e-9) * 0.9, SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{d}/i.wav", "-ar", "16000", "-c:a", "libopus",
                        "-b:a", f"{kbps}k", "-application", "voip", f"{d}/o.opus"], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{d}/o.opus", "-ar", str(SR), f"{d}/o.wav"], check=True)
        y, _ = sf.read(f"{d}/o.wav")
    return fit_len(y, len(x))


def degrade(x, cond, rng):
    if cond == "clean":
        return x
    if cond == "pink20":
        return add_noise(x, 20, rng)
    if cond == "pink10":
        return add_noise(x, 10, rng)
    if cond == "reverb05":
        return reverb(x, 0.5, rng)
    if cond == "mic":
        return mic(x)
    if cond == "phone_nb":
        return phone_nb(x)
    if cond == "opus12":
        return opus(x, 12)
    if cond == "telehealth_combo":
        return opus(add_noise(reverb(mic(x), 0.3, rng), 20, rng), 16)
    raise ValueError(cond)


def process(fid, cond):
    try:
        r = tm.loc[fid]
        x, _ = sf.read(f"{A22}/{fid}.wav")
        xd = degrade(x.astype(np.float64), cond, np.random.default_rng(seed(fid, cond)))
        pk = np.abs(xd).max()
        if pk > 0.999:
            xd = xd / pk * 0.999
        cs = np.concatenate([xd[int(a * SR):int(b * SR)] for a, b in json.loads(r["cs_segments"])])
        mid, half = (r["a_start"] + r["a_end"]) / 2, min(r["a_dur"], 3.0) / 2
        a = xd[int((mid - half) * SR):int((mid + half) * SR)]
        row = {"id": fid, "cond": cond, "cpps_cs": cpps(S(cs)), "cpps_a": cpps(S(a))}
        sc = S(np.concatenate([voiced_only(cs), a]))
        p = perturb(sc)
        sl, ti = ltas_slope_tilt(sc)
        row["avqi3"] = avqi_from_parts({"avqi_cpps": cpps(sc), "avqi_hnr": hnr(sc), "avqi_shim": p["shimmer_pct"],
                                        "avqi_shdb": p["shimmer_db"], "avqi_slope": sl, "avqi_tilt": ti})
        cs16 = librosa.resample(cs.astype(np.float32), orig_sr=SR, target_sr=16000, res_type="soxr_hq")
        sf.write(f"{DEG}/{cond}/{fid}.wav", cs16, 16000, subtype="PCM_16")
        smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                feature_level=opensmile.FeatureLevel.Functionals)
        row.update(smile.process_signal(cs16, 16000).iloc[0].add_prefix("eg_").to_dict())
        return row
    except Exception as e:  # kept as a row so failed measurements are counted, not hidden
        return {"id": fid, "cond": cond, "error": str(e)[:150]}


if __name__ == "__main__":
    conds = [c for c in CONDS if HAS_OPUS or c not in ("opus12", "telehealth_combo")]
    ctx = mp.get_context("fork")
    for cond in conds:
        os.makedirs(f"{DEG}/{cond}", exist_ok=True)
        path = f"{RES}/deg_measures_{cond}.csv"
        done = set(pd.read_csv(path)["id"]) if os.path.exists(path) else set()
        todo = [f for f in ids if f not in done]
        if todo:
            with ctx.Pool(NJ) as pool:
                for s in range(0, len(todo), 20):
                    rows = pool.starmap(process, [(f, cond) for f in todo[s:s + 20]])
                    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        d = pd.read_csv(path)
        print(f"{cond}: done ({len(d)} files, errors: {int(d['error'].notna().sum()) if 'error' in d else 0})")

    lab = pd.read_csv(f"{OUT}/master_clean.csv").set_index("id")
    ref = pd.read_csv(f"{OUT}/clinical_measures.csv").drop_duplicates("id").set_index("id")
    clean = pd.read_csv(f"{RES}/deg_measures_clean.csv").drop_duplicates("id").set_index("id")
    print("\nPipeline check - max |clean AVQI - Step 5 AVQI|:",
          round(float((clean["avqi3"] - ref.loc[clean.index, "avqi3"]).abs().max()), 4))
    rows = []
    for cond in conds:
        d = pd.read_csv(f"{RES}/deg_measures_{cond}.csv").drop_duplicates("id").set_index("id")
        d = d[d["avqi3"].notna()]
        rows.append({"condition": cond, "avqi_shift": (d.avqi3 - clean.loc[d.index, "avqi3"]).mean(),
                     "avqi_spearman_capev": stats.spearmanr(d["avqi3"], lab.loc[d.index, "capev_severity"])[0],
                     "cpps_cs_shift": (d.cpps_cs - clean.loc[d.index, "cpps_cs"]).mean()})
    T = pd.DataFrame(rows)
    T.to_csv(f"{RES}/avqi_shift_by_condition.csv", index=False)
    print(T.round(3).to_string(index=False))

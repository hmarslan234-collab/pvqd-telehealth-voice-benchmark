"""Praat measures used by AVQI v03.01 (via Parselmouth), shared by steps 5 and 10a."""
import numpy as np
import parselmouth
from parselmouth.praat import call

SR22 = 22050


def S(x, sr=SR22):
    return parselmouth.Sound(np.ascontiguousarray(x, dtype=np.float64), sampling_frequency=sr)


def voiced_only(x, sr=SR22):
    """Keep 10-ms frames around every voiced pitch frame (autocorrelation pitch, 75-600 Hz)."""
    p = S(x, sr).to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
    mask = np.zeros(len(x), bool)
    for t, f in zip(p.xs(), p.selected_array["frequency"]):
        if f > 0:
            mask[max(int((t - 0.005) * sr), 0):int((t + 0.005) * sr)] = True
    return x[mask]


def cpps(s):
    pc = call(s, "To PowerCepstrogram", 60, 0.002, 5000, 50)
    return call(pc, "Get CPPS", "yes", 0.01, 0.001, 60, 330, 0.05, "Parabolic", 0.001, 0, "Straight", "Robust")


def hnr(s):
    return call(call(s, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0), "Get mean", 0, 0)


def perturb(s):
    pp = call(s, "To PointProcess (periodic, cc)", 50, 400)
    return {"jitter_pct": call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100,
            "shimmer_pct": call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100,
            "shimmer_db": call([s, pp], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)}


def ltas_slope_tilt(s):
    lt = call(s, "To Ltas", 1)
    slope = call(lt, "Get slope", 0, 1000, 1000, 10000, "energy")
    tilt = call(call(lt, "Compute trend line", 1, 10000), "Get slope", 0, 1000, 1000, 10000, "energy")
    return slope, tilt


def avqi_from_parts(p):
    """AVQI v03.01 weighting of the six measures."""
    return (4.152 - 0.177 * p["avqi_cpps"] - 0.006 * p["avqi_hnr"] - 0.037 * p["avqi_shim"]
            + 0.941 * p["avqi_shdb"] + 0.01 * p["avqi_slope"] + 0.093 * p["avqi_tilt"]) * 2.8902

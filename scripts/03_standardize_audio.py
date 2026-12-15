"""Step 3: convert every recording to mono 16 kHz (models, eGeMAPS) and mono 22.05 kHz (Praat measures).

Both target rates are applied to every site, so the native sample rate (25 kHz at one site, 44.1 kHz
elsewhere) cannot identify the site. Resumable: files already converted are skipped.
"""
import os

import numpy as np
import pandas as pd
import soundfile as sf
import librosa

from common import OUT, A16, A22, SR16, SR22

m = pd.read_csv(f"{OUT}/master_clean.csv")
for i, r in enumerate(m.itertuples(), 1):
    f16, f22 = f"{A16}/{r.id}.wav", f"{A22}/{r.id}.wav"
    if os.path.exists(f16) and os.path.exists(f22):
        continue
    y, sr = sf.read(r.path, always_2d=True)
    y = y.mean(axis=1).astype(np.float32)
    for target, fout in ((SR16, f16), (SR22, f22)):
        z = librosa.resample(y, orig_sr=sr, target_sr=target, res_type="soxr_hq")
        peak = np.abs(z).max()
        if peak > 0.999:
            z = z / peak * 0.999
        sf.write(fout, z, target, subtype="PCM_16")
    if i % 25 == 0:
        print(f"{i}/{len(m)} converted")
print("Done:", len(os.listdir(A16)), "files at 16 kHz,", len(os.listdir(A22)), "at 22.05 kHz")

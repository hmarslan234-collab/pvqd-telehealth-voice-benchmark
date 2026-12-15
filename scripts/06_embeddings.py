"""Step 6 (GPU): layer-wise embeddings of four speech foundation models for three inputs.

For every hidden layer the mean and standard deviation over time are stored (float16), so the best
layer can be chosen later inside each training fold. Resumable: one .npy per model/input/file.
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, AutoModel, WhisperFeatureExtractor, WhisperModel

from common import OUT, EMB, MODELS, INPUTS, SR16, inputs_for

tm = pd.read_csv(f"{OUT}/task_map_v3.csv").set_index("id")
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)
CHUNK_S = 20


def pool(frames):
    return torch.cat([frames.mean(1), frames.std(1)], -1).float().cpu().numpy().astype(np.float16)


@torch.no_grad()
def embed_ssl(model, fe, x):
    parts = []
    for s in range(0, len(x), CHUNK_S * SR16):
        c = x[s:s + CHUNK_S * SR16]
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
        feats = fe(c, sampling_rate=SR16, return_tensors="pt").input_features.to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            hs = enc(feats, output_hidden_states=True).hidden_states
        n = max(1, int(len(c) / SR16 * 50))  # 50 encoder frames per second of real audio
        parts.append(torch.stack(hs, 0)[:, 0, :n])
    return pool(torch.cat(parts, 1))


ids = list(tm.index)
for mname, hf in MODELS.items():
    todo = [(f, v) for f in ids for v in INPUTS if not os.path.exists(f"{EMB}/{mname}/{v}/{f}.npy")]
    if not todo:
        print(f"{mname}: complete")
        continue
    t0 = time.time()
    if mname.startswith("whisper"):
        fe = WhisperFeatureExtractor.from_pretrained(hf)
        model, fn = WhisperModel.from_pretrained(hf).encoder.to(dev).eval(), embed_whisper
    else:
        fe = AutoFeatureExtractor.from_pretrained(hf)
        model, fn = AutoModel.from_pretrained(hf).to(dev).eval(), embed_ssl
    for v in INPUTS:
        os.makedirs(f"{EMB}/{mname}/{v}", exist_ok=True)
    for k, fid in enumerate(ids, 1):
        need = [v for v in INPUTS if not os.path.exists(f"{EMB}/{mname}/{v}/{fid}.npy")]
        if not need:
            continue
        ins = inputs_for(fid, tm)
        for v in need:
            if v in ins:
                np.save(f"{EMB}/{mname}/{v}/{fid}.npy", fn(model, fe, ins[v]))
        if k % 50 == 0:
            print(f"  {mname}: {k}/{len(ids)} ({time.time() - t0:.0f} s)")
    print(f"{mname}: done in {time.time() - t0:.0f} s")
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
for mname in MODELS:
    print(mname, {v: len(os.listdir(f"{EMB}/{mname}/{v}")) for v in INPUTS})

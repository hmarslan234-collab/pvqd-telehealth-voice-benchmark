"""Step 1: extract the PVQD archive and list its audio files and rating sheets.

Input : raw/*.zip (PVQD v4 from Mendeley Data, doi:10.17632/9dz247gnyb.4)
Output: outputs/audio_inventory.csv, outputs/spreadsheet_structure.json
"""
import os
import glob
import json
import zipfile

import pandas as pd
import soundfile as sf

from common import RAW, DATA, OUT

done_flag = f"{DATA}/.extracted"
if not os.path.exists(done_flag):
    queue = glob.glob(f"{RAW}/*.zip")
    if not queue:
        raise SystemExit(f"No zip file in {RAW}. Download PVQD v4 from Mendeley Data and place the zip there.")
    while queue:
        z = queue.pop()
        target = os.path.join(DATA, os.path.splitext(os.path.basename(z))[0])
        with zipfile.ZipFile(z) as zf:
            zf.extractall(target)
        queue += glob.glob(f"{target}/**/*.zip", recursive=True)
    open(done_flag, "w").write("ok")
    print("Extraction finished.")
else:
    print("Already extracted, skipping.")

wavs = sorted(glob.glob(f"{DATA}/**/*.wav", recursive=True) + glob.glob(f"{DATA}/**/*.WAV", recursive=True))
rows = []
for w in wavs:
    try:
        info = sf.info(w)
        rows.append({"path": w, "file": os.path.basename(w), "sr": info.samplerate,
                     "channels": info.channels, "duration_s": round(info.duration, 2)})
    except Exception as e:  # unreadable file: keep a row so it is visible
        rows.append({"path": w, "file": os.path.basename(w), "error": str(e)})
inv = pd.DataFrame(rows)
inv.to_csv(f"{OUT}/audio_inventory.csv", index=False)
print(f"Audio files: {len(inv)}")
print(inv[["sr", "channels"]].value_counts().to_string())
print(inv["duration_s"].describe().round(2).to_string())

meta = {}
for x in glob.glob(f"{DATA}/**/*.xls*", recursive=True):
    sheets = pd.read_excel(x, sheet_name=None, nrows=3)
    meta[os.path.relpath(x, DATA)] = {s: [str(c) for c in df.columns] for s, df in sheets.items()}
json.dump(meta, open(f"{OUT}/spreadsheet_structure.json", "w"), indent=2)
print(f"Spreadsheets: {len(meta)} (structure saved)")

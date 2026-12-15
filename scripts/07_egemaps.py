"""Step 7: eGeMAPSv02 functionals (88 features) for the whole / sentences / vowel_a inputs (resumable)."""
import os

import pandas as pd
import opensmile

from common import OUT, FEAT, INPUTS, SR16, inputs_for

tm = pd.read_csv(f"{OUT}/task_map_v3.csv").set_index("id")
smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                        feature_level=opensmile.FeatureLevel.Functionals)
for v in INPUTS:
    path = f"{FEAT}/egemaps_{v}.csv"
    done = set(pd.read_csv(path)["id"]) if os.path.exists(path) else set()
    todo = [f for f in tm.index if f not in done]
    buf = []
    for k, fid in enumerate(todo, 1):
        ins = inputs_for(fid, tm)
        if v in ins:
            row = smile.process_signal(ins[v], SR16).iloc[0].to_dict()
            row["id"] = fid
            buf.append(row)
        if (k % 50 == 0 or k == len(todo)) and buf:
            pd.DataFrame(buf).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            buf = []
    df = pd.read_csv(path).drop_duplicates("id")
    print(f"{v:10s}: {len(df)} files x {df.shape[1] - 1} features | empty cells: {int(df.isna().sum().sum())}")
